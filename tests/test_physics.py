"""2단계: 2D 물리 엔진 검증 (DESIGN §12).

기준값은 tests/hand_calcs.py (솔버 코드를 쓰지 않는 독립 손계산).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import hand_calcs as hc
from core.biomechanics.muscle_solver import MuscleModel, Table1D, solve_static_optimization
from core.pipeline import AnalysisOptions, analyze
from core.synthetic.generator import (BodyDims, balanced_squat_angles, bench_pose, deadlift_pose, ohp_pose, squat_pose,
                                      to_motion)

H, BM = 1.75, 80.0
DIMS = BodyDims(H)
MID = 30  # 정지 시계열 가운데 프레임


def rel_err(a: float, b: float) -> float:
    return abs(a - b) / max(abs(b), 1e-9)


# --------------------------------------------------------------------------- 공통 자세
SQ = dict(ts=30.0, tt=70.0, lam=40.0)
DL = dict(ts=20.0, tt=50.0, lam=55.0)


@pytest.fixture(scope="module")
def squat_static():
    lm, bar = squat_pose(DIMS, SQ["ts"], SQ["tt"], SQ["lam"], "high_bar")
    res = analyze(to_motion((lm, bar), "squat", H, BM, 100.0, bar_position="high_bar"))
    return lm, bar, res


@pytest.fixture(scope="module")
def deadlift_static():
    lm, bar = deadlift_pose(DIMS, DL["ts"], DL["tt"], DL["lam"], arm_angle_deg=0.0)
    res = analyze(to_motion((lm, bar), "deadlift", H, BM, 140.0))
    return lm, bar, res


# --------------------------------------------------------------------------- 1. 정지 자세 관절 모멘트
@pytest.mark.parametrize("joint", ["ankle", "knee", "hip", "l5s1"])
def test_static_squat_joint_moment_matches_hand_calc(squat_static, joint):
    lm, bar, res = squat_static
    hand = hc.static_moments(lm, bar, BM, 100.0, {joint: hc.SQUAT_ABOVE[joint]})[joint]
    got = res.joint(joint).net_moment_nm[MID]
    assert rel_err(got, hand) < 0.01, (joint, got, hand)


@pytest.mark.parametrize("joint", ["elbow", "shoulder", "l5s1", "hip", "knee", "ankle"])
def test_static_deadlift_joint_moment_matches_hand_calc(deadlift_static, joint):
    lm, bar, res = deadlift_static
    hand = hc.static_moments(lm, bar, BM, 140.0, {joint: hc.DL_DISTAL[joint]})[joint]
    got = res.joint(joint).net_moment_nm[MID]
    if abs(hand) < 1.0:          # 팔이 수직이면 어깨·팔꿈치 모멘트 ≈ 0 → 절대오차로
        assert abs(got - hand) < 0.05
    else:
        assert rel_err(got, hand) < 0.01, (joint, got, hand)


# --------------------------------------------------------------------------- 2. 순수 압축·전단
def test_static_squat_net_forces_match_trig(squat_static):
    lm, bar, res = squat_static
    kc, ks, lc, ls = hc.static_net_forces_squat(BM, 100.0, lm, bar, SQ["ts"], SQ["lam"])
    k, l = res.joint("knee"), res.joint("l5s1")
    assert rel_err(k.net_axial_n[MID], kc) < 0.01
    assert rel_err(k.net_shear_n[MID], ks) < 0.01
    assert rel_err(l.net_axial_n[MID], lc) < 0.01
    assert rel_err(l.net_shear_n[MID], ls) < 0.01


def test_static_deadlift_l5s1_forces(deadlift_static):
    lm, bar, res = deadlift_static
    ms = hc.point_masses(lm, bar, BM, 140.0)
    w = hc.total_weight(ms, hc.DL_DISTAL["l5s1"])
    lam = math.radians(DL["lam"])
    l = res.joint("l5s1")
    assert rel_err(l.net_axial_n[MID], w * math.cos(lam)) < 0.01
    assert rel_err(l.net_shear_n[MID], w * math.sin(lam)) < 0.01


# --------------------------------------------------------------------------- 3. 정적 최적화
def test_static_optimization_closed_form_1dof_two_muscles():
    t = np.zeros(5)
    m1 = MuscleModel("a", "g1", False, 30.0, 60.0, {"knee": Table1D(np.array([0.0]), np.array([0.04]))}, {})
    m2 = MuscleModel("b", "g2", False, 20.0, 60.0, {"knee": Table1D(np.array([0.0]), np.array([0.03]))}, {})
    tau = 50.0      # 해석해가 상한(Fmax)에 닿지 않는 범위 (닫힌형 공식의 전제)
    sol = solve_static_optimization({"knee": t + tau}, {"knee": t}, [m1, m2], ["knee"], use_reserves=False)
    hand = hc.closed_form_1dof(tau, np.array([0.04, 0.03]), np.array([1800.0, 1200.0]))
    assert np.all(hand < np.array([1800.0, 1200.0]))
    assert np.allclose(sol.forces[2], hand, rtol=0.01)
    # 응력 = F / PCSA  (N/cm² → kPa ×10)
    assert np.allclose(sol.stress_kpa[2], hand / np.array([30.0, 20.0]) * 10.0, rtol=0.01)


def _squat_angles(ts, tt, lam):
    return {"ankle": ts, "knee": ts + tt, "hip": tt + lam, "l5s1": 0.0}


def test_static_squat_muscle_forces_match_active_set(squat_static):
    lm, bar, res = squat_static
    dofs = ["ankle", "knee", "hip", "l5s1"]
    tau = hc.static_moments(lm, bar, BM, 100.0, {d: hc.SQUAT_ABOVE[d] for d in dofs})
    names, groups, R, fmax = hc.muscle_matrix(dofs, _squat_angles(SQ["ts"], SQ["tt"], SQ["lam"]))
    F = hc.active_set_qp(R, fmax, np.array([tau[d] for d in dofs]))
    for name, f in zip(names, F):
        got = res.muscle(name).force_n[MID]
        if f > 20.0:
            assert rel_err(got, f) < 0.01, (name, got, f)
        else:
            assert abs(got - f) < 5.0, (name, got, f)


def test_static_squat_distribution_matches_hand(squat_static):
    lm, bar, res = squat_static
    dofs = ["ankle", "knee", "hip", "l5s1"]
    tau = hc.static_moments(lm, bar, BM, 100.0, {d: hc.SQUAT_ABOVE[d] for d in dofs})
    names, groups, R, fmax = hc.muscle_matrix(dofs, _squat_angles(SQ["ts"], SQ["tt"], SQ["lam"]))
    F = hc.active_set_qp(R, fmax, np.array([tau[d] for d in dofs]))
    hand = hc.torque_shares_by_group(R, F, groups, names)
    got = res.distribution("torque_impulse", "set").by_group_pct
    for g, v in hand.items():
        assert abs(got.get(g, 0.0) - v) < 1.0, (g, got.get(g), v)


def test_distribution_sums_to_100_and_work_undefined_when_static(squat_static):
    _, _, res = squat_static
    d = res.distribution("torque_impulse", "set")
    assert abs(sum(d.by_group_pct.values()) - 100.0) < 1e-9
    assert abs(sum(d.by_role_pct.values()) - 100.0) < 1e-9
    w = res.distribution("mechanical_work", "set")
    assert w.defined is False and w.by_group_pct == {}


# --------------------------------------------------------------------------- 4. 중량 2배
def test_doubling_load_is_linear_and_increases_lumbar_loads():
    lm, bar = squat_pose(DIMS, SQ["ts"], SQ["tt"], SQ["lam"], "high_bar")
    r1 = analyze(to_motion((lm, bar), "squat", H, BM, 100.0))
    r2 = analyze(to_motion((lm, bar), "squat", H, BM, 200.0))
    l5 = hc.l5s1_point(lm["hip"], lm["shoulder"])
    for j in ["ankle", "knee", "hip", "l5s1"]:
        xj = (l5 if j == "l5s1" else lm[j])[0]
        s = 1.0 if hc.TOWARD[j] == "front" else -1.0
        expected = hc.PER_LIMB[j] * 100.0 * hc.G * s * (bar[0] - xj)
        dm = r2.joint(j).net_moment_nm[MID] - r1.joint(j).net_moment_nm[MID]
        assert rel_err(dm, expected) < 0.01, (j, dm, expected)
    for key in ("contact_compression_n", "contact_shear_n"):
        a = getattr(r1.joint("l5s1"), key)[MID]
        b = getattr(r2.joint("l5s1"), key)[MID]
        assert b > a, key
    assert r2.muscle("erector_spinae").peak_force_n > r1.muscle("erector_spinae").peak_force_n


# --------------------------------------------------------------------------- 5. 상체 전경각 증가
def test_more_trunk_lean_shifts_load_to_lumbar_and_away_from_quads():
    out = []
    for lam in (30.0, 45.0):
        ts, tt = balanced_squat_angles(DIMS, 100.0, lam)
        lm, bar = squat_pose(DIMS, ts, tt, lam, "high_bar")
        out.append(analyze(to_motion((lm, bar), "squat", H, BM, 100.0)))
    a, b = out
    assert b.joint("l5s1").net_moment_nm[MID] > a.joint("l5s1").net_moment_nm[MID]
    # 전경각이 커지면 순수 전방 전단(W·sinλ)과 접촉 압축력이 증가한다.
    # (접촉 전단은 LFB 0° 척추기립근의 후방 경사 작용선 β = -8.3° 가 전방 전단을 상쇄하므로 부호가 반전될 수 있음)
    assert b.joint("l5s1").net_shear_n[MID] > a.joint("l5s1").net_shear_n[MID]
    assert b.joint("l5s1").contact_compression_n[MID] > a.joint("l5s1").contact_compression_n[MID]
    assert b.joint("knee").net_moment_nm[MID] < a.joint("knee").net_moment_nm[MID]
    da = a.distribution("torque_impulse", "set").by_group_pct
    db = b.distribution("torque_impulse", "set").by_group_pct
    assert db["erectors"] > da["erectors"]
    assert db["quadriceps"] < da["quadriceps"]


# --------------------------------------------------------------------------- 6. 부호 규약
def test_sign_conventions():
    ts, tt = balanced_squat_angles(DIMS, 100.0, 40.0)
    r = analyze(to_motion(squat_pose(DIMS, ts, tt, 40.0), "squat", H, BM, 100.0))
    assert r.joint("knee").net_moment_nm[MID] > 0        # 무릎 신전
    assert r.joint("hip").net_moment_nm[MID] > 0         # 고관절 신전
    assert r.joint("l5s1").net_moment_nm[MID] > 0        # L5/S1 신전
    assert r.joint("ankle").net_moment_nm[MID] > 0       # 족저굴곡 (COM 이 발목 앞)
    r = analyze(to_motion(deadlift_pose(DIMS, 20, 50, 55, arm_angle_deg=10.0), "deadlift", H, BM, 100.0))
    assert r.joint("shoulder").net_moment_nm[MID] > 0    # 바가 어깨 앞 → 굴곡 모멘트
    r = analyze(to_motion(ohp_pose(DIMS, 0.0, 90.0), "ohp", H, BM, 20.0))
    assert r.joint("elbow").net_moment_nm[MID] < 0       # 전완 수평·하중 앞 → 굴곡 모멘트(신전 −)
    r = analyze(to_motion(bench_pose(DIMS, 80.0, 0.0), "bench", H, BM, 60.0))
    assert r.joint("shoulder").net_moment_nm[MID] > 0    # 바가 어깨보다 발 쪽 → 굴곡 모멘트
    assert r.estimated_grf_n is None                      # 벤치는 지면반력 추정 없음


# --------------------------------------------------------------------------- 7. 동적: 등가속 이동
def test_constant_vertical_acceleration_gives_m_g_plus_a():
    a_up = 2.0
    fps, n = 100.0, 200
    t = np.arange(n) / fps
    lm, bar = squat_pose(DIMS, 0.0, 0.0, 0.0, "high_bar")     # 직립, 몸통 수직
    dy = 0.5 * a_up * t ** 2
    lm_t = {k: np.stack([np.full(n, v[0]), v[1] + dy], axis=1) for k, v in lm.items()}
    bar_t = np.stack([np.full(n, bar[0]), bar[1] + dy], axis=1)
    res = analyze(to_motion(None, "squat", H, BM, 100.0, fps=fps, landmarks_t=lm_t, bar_t=bar_t))
    ms = hc.point_masses(lm, bar, BM, 100.0)
    m_up = sum(ms[k][0] for k in hc.SQUAT_ABOVE["l5s1"])
    expected = m_up * (hc.G + a_up)
    got = res.joint("l5s1").net_axial_n[40:-40]
    assert np.max(np.abs(got - expected)) / expected < 0.01


# --------------------------------------------------------------------------- 8. 동적: 팔 진자 (각가속도·관성 항)
def test_arm_pendulum_inertial_terms():
    fps, n = 200.0, 800
    t = np.arange(n) / fps
    A, w = math.radians(30.0), 2 * math.pi * 0.5
    theta = A * np.sin(w * t)
    theta_dd = -A * w ** 2 * np.sin(w * t)
    lm0, _ = deadlift_pose(DIMS, 0.0, 0.0, 0.0, 0.0)          # 직립, 팔 수직
    s = lm0["shoulder"]
    d = np.stack([np.sin(theta), -np.cos(theta)], axis=1)
    elbow = s + DIMS.upper_arm * d
    wrist = elbow + DIMS.forearm * d
    lm_t = {k: np.repeat(v[None, :], n, axis=0) for k, v in lm0.items()}
    lm_t.update(elbow=elbow, wrist=wrist, knuckle=wrist + 0.5 * DIMS.hand * d)
    bar_t = wrist + 0.35 * DIMS.hand * d
    load = 20.0
    res = analyze(to_motion(None, "deadlift", H, BM, load, fps=fps, landmarks_t=lm_t, bar_t=bar_t))
    hand = hc.pendulum_shoulder_moment(theta, theta_dd, DIMS.upper_arm, DIMS.forearm, DIMS.hand, BM, load)
    got = res.joint("shoulder").net_moment_nm
    sl = slice(100, -100)
    assert np.max(np.abs(got[sl] - hand[sl])) / np.max(np.abs(hand[sl])) < 0.01


# --------------------------------------------------------------------------- 9. 잔여 액추에이터
def test_reserves_flag_unrealistic_load():
    lm, bar = squat_pose(DIMS, SQ["ts"], SQ["tt"], SQ["lam"], "high_bar")
    res = analyze(to_motion((lm, bar), "squat", H, BM, 590.0))
    assert res.reserve_usage["l5s1"] > 0.05
    ok = analyze(to_motion((lm, bar), "squat", H, BM, 60.0))
    assert max(ok.reserve_usage.values()) < 1e-3


# --------------------------------------------------------------------------- 10. 디스크 경사 민감도
def test_disc_angle_rotation_consistency(squat_static):
    lm, bar, res0 = squat_static
    res5 = analyze(to_motion((lm, bar), "squat", H, BM, 100.0), AnalysisOptions(disc_angle_deg=5.0))
    c0, s0 = res0.joint("l5s1").net_axial_n[MID], res0.joint("l5s1").net_shear_n[MID]
    c5, s5 = res5.joint("l5s1").net_axial_n[MID], res5.joint("l5s1").net_shear_n[MID]
    assert abs(math.hypot(c0, s0) - math.hypot(c5, s5)) < 1e-6 * math.hypot(c0, s0)   # 크기 보존
    d = math.radians(5.0)
    assert rel_err(s5, math.sin(d) * c0 + math.cos(d) * s0) < 1e-6                       # 정확한 회전식
    slope = res0.report.sensitivity["l5s1_shear_per_disc_deg_n"][MID]                    # ∂S/∂β (1° 당)
    res_small = analyze(to_motion((lm, bar), "squat", H, BM, 100.0), AnalysisOptions(disc_angle_deg=0.5))
    s_small = res_small.joint("l5s1").net_shear_n[MID]
    assert rel_err((s_small - s0) / 0.5, slope) < 0.01
