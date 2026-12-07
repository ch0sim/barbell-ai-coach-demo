"""4단계: OpenCap / OpenSim 3D 어댑터 (DESIGN §12)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from core.adapters.opencap_opensim import (analyze_opensim_files, find_markers, harrington_hjc, load_motion_3d,
                                           make_demo_bundle, map_kinematics, skeleton_figure, synthetic_markers)
from core.adapters.opensim_io import classify_sto, read_sto, read_trc, write_sto, write_trc
from core.pipeline import analyze
from core.pipeline_3d import analyze_3d
from core.synthetic.generator import EXERCISE_DEFAULTS, synthetic_series, to_motion

H, BM, FPS = 1.75, 80.0, 60.0
ROOT = Path(__file__).resolve().parents[1]


def rel(a, b):
    return np.max(np.abs(np.asarray(a) - np.asarray(b))) / max(np.max(np.abs(b)), 1e-9)


# --------------------------------------------------------------------------- 파서
@pytest.mark.parametrize("units,blank", [("m", True), ("mm", False)])
def test_trc_roundtrip(tmp_path, units, blank):
    t = np.arange(10) / 50.0
    mk = {"r.ASIS_study": np.random.default_rng(0).normal(size=(10, 3)), "L_knee_study": np.ones((10, 3)) * 0.5}
    p = tmp_path / "a.trc"
    write_trc(p, t, mk, units=units, blank_line=blank)
    d = read_trc(p)
    assert np.allclose(d.time, t)
    assert d.units_original == units and abs(d.data_rate - 50.0) < 1e-6
    for k in mk:
        assert np.allclose(d.markers[k], mk[k], atol=1e-6)          # mm 는 m 로 변환되어야 함


def test_sto_roundtrip_and_header_variants(tmp_path):
    t = np.arange(5) / 100.0
    cols = {"knee_angle_r": np.linspace(0, 1.5, 5), "hip_flexion_r": np.zeros(5)}
    p = tmp_path / "k.mot"
    write_sto(p, t, cols, in_degrees=False)
    s = read_sto(p)
    assert s.in_degrees is False and np.allclose(s.time, t) and np.allclose(s.columns["knee_angle_r"], cols["knee_angle_r"])
    assert classify_sto(s, p.name) == "kinematics"
    ang = map_kinematics(s, t)
    assert np.allclose(ang["knee_r"], np.degrees(cols["knee_angle_r"]))   # inDegrees=no → rad→deg
    # SIMM 형식 헤더 + inDegrees 키 없음 (.sto 는 rad 간주)
    q = tmp_path / "old.sto"
    q.write_text("name test\ndatacolumns 2\ndatarows 2\nrange 0 0.01\nendheader\ntime\tknee_angle_r_moment\n0\t1\n0.01\t2\n")
    s2 = read_sto(q)
    assert s2.in_degrees is None and classify_sto(s2, q.name) == "inverse_dynamics"


def test_marker_aliases_and_unmapped():
    mk = {"r.ASIS_study": 1, "L.PSIS_study": 2, "r_mknee_study": 3, "RShoulder": 4, "Neck": 5, "weird_marker": 6}
    found, unmapped = find_markers({k: np.full((2, 3), v, float) for k, v in mk.items()})
    assert {"asis_r", "psis_l", "knee_med_r", "shoulder_r", "neck"} <= set(found)
    assert unmapped == ["weird_marker"]


def test_harrington_recovers_synthetic_hip_centers():
    lm2, bar2, t = synthetic_series("squat", fps=30)
    mk = synthetic_markers(lm2, bar2, H)
    f, _ = find_markers(mk)
    h = harrington_hjc(f["asis_r"], f["asis_l"], f["psis_r"], f["psis_l"])
    assert np.allclose(h["r"][:, :2], lm2["hip"], atol=1e-9) and np.allclose(h["l"][:, :2], lm2["hip"], atol=1e-9)
    assert np.all(h["r"][:, 2] > 0) and np.all(h["l"][:, 2] < 0)


# --------------------------------------------------------------------------- 3D ↔ 2D 교차검증
@pytest.fixture(scope="module")
def bundles(tmp_path_factory):
    d = tmp_path_factory.mktemp("opencap")
    return {ex: make_demo_bundle(ex, d / ex, H, fps=FPS) for ex in ("squat", "deadlift", "bench")} | \
        {"squat_asym": make_demo_bundle("squat", d / "asym", H, fps=FPS, asym_shift_m=0.04)}


def _truth2d(ex):
    lm2, bar2, t = synthetic_series(ex, fps=FPS)
    return analyze(to_motion(None, ex, H, BM, EXERCISE_DEFAULTS[ex]["load"], fps=FPS, landmarks_t=lm2, bar_t=bar2))


@pytest.mark.parametrize("ex", ["squat", "deadlift", "bench"])
def test_3d_solver_matches_2d_on_planar_symmetric_motion(bundles, ex):
    trc_only = [p for p in bundles[ex] if p.suffix == ".trc"]           # .mot 없이: 각도도 3D 에서 계산
    m3 = load_motion_3d(trc_only, ex, H, BM, EXERCISE_DEFAULTS[ex]["load"])
    r3, r2 = analyze_3d(m3), _truth2d(ex)
    for j2 in r2.joints:
        for side in (("bilateral",) if j2.joint == "l5s1" else ("R", "L")):
            j3 = r3.joint(j2.joint, side)
            for attr in ("net_moment_nm", "net_axial_n", "net_shear_n", "contact_compression_n", "contact_shear_n"):
                assert rel(getattr(j3, attr), getattr(j2, attr)) < 0.01, (ex, j2.joint, side, attr)
    d2, d3 = r2.distribution().by_group_pct, r3.distribution().by_group_pct
    for g, v in d2.items():
        assert abs(d3.get(g, 0.0) - v) < 1.0, (g, d3.get(g), v)
    assert len(r3.reps) == len(r2.reps) == 3


def test_asymmetric_load_shifts_to_right_leg(bundles):
    trc = [p for p in bundles["squat_asym"] if p.suffix == ".trc"]
    r = analyze_3d(load_motion_3d(trc, "squat", H, BM, 100.0))
    for j in ("knee", "hip", "ankle"):
        R = r.joint(j, "R").contact_compression_n
        L = r.joint(j, "L").contact_compression_n
        assert np.mean(R) > np.mean(L), j
    assert r.estimated_grf_n is not None


def test_mot_angles_are_used(bundles):
    m = load_motion_3d(bundles["squat"], "squat", H, BM, 100.0)
    lm2, bar2, t = synthetic_series("squat", fps=FPS)
    r2 = _truth2d("squat")
    assert m.joint_angles_deg and "knee_r" in m.joint_angles_deg
    # .mot 는 필터 전 각도, 2D 결과는 필터 후 각도 → 1° 이내
    assert np.max(np.abs(m.joint_angles_deg["knee_r"] - r2.joint("knee").angle_deg)) < 1.0


# --------------------------------------------------------------------------- OpenSim 결과 매핑
def _write_opensim_results(tmp: Path, r3, t):
    """내장 3D 결과를 OpenSim 이름·부호로 기록 (ID moment, JR, SO force)."""
    sign = {"hip": -1, "knee": -1, "ankle": -1, "l5s1": 1}
    coord = {"hip": "hip_flexion_{s}", "knee": "knee_angle_{s}", "ankle": "ankle_angle_{s}"}
    id_cols, jr_cols = {}, {}
    for j in r3.joints:
        if j.joint == "l5s1":
            id_cols["lumbar_extension_moment"] = j.net_moment_nm * sign["l5s1"]
            continue
        s = j.side.lower()
        id_cols[coord[j.joint].format(s=s) + "_moment"] = j.net_moment_nm / sign[j.joint]
        if j.joint == "knee":
            base = f"walker_knee_{s}_on_tibia_{s}_in_tibia_{s}"
            jr_cols[base + "_fx"] = -j.contact_shear_n
            jr_cols[base + "_fy"] = -j.contact_compression_n
            jr_cols[base + "_fz"] = np.zeros_like(j.contact_shear_n)
    so = {}
    for m in r3.muscles:
        if m.muscle == "vasti_r":
            for f in ("vaslat_r", "vasmed_r", "vasint_r"):
                so[f] = m.force_n / 3.0 * 1.1          # 10% 다른 값 → 대체 여부 확인용
    write_sto(tmp / "id.sto", t, id_cols, in_degrees=False, name="Inverse Dynamics Generalized Forces", version=True)
    write_sto(tmp / "jr.sto", t, jr_cols, in_degrees=False, name="JointReaction", version=True)
    write_sto(tmp / "so_force.sto", t, so, in_degrees=False, name="StaticOptimization_force", version=True)
    return [tmp / "id.sto", tmp / "jr.sto", tmp / "so_force.sto"]


def test_opensim_results_are_mapped_when_bar_load_included(bundles, tmp_path):
    trc = [p for p in bundles["squat"] if p.suffix == ".trc"]
    r3 = analyze_3d(load_motion_3d(trc, "squat", H, BM, 100.0))
    extra = _write_opensim_results(tmp_path, r3, r3.time_s)
    for p in extra:
        assert classify_sto(read_sto(p), p.name) in ("inverse_dynamics", "joint_reaction", "muscle_force")
    mA = load_motion_3d(trc + extra, "squat", H, BM, 100.0, sto_includes_bar_load=True)
    rA = analyze_3d(mA)
    assert rA.quality.accuracy_tier == "A"
    for j in r3.joints:
        jA = rA.joint(j.joint, j.side)
        # 부호 왕복 (허용오차: .sto 숫자 자릿수·시간 보간)
        assert rel(jA.net_moment_nm, j.net_moment_nm) < 1e-4, (j.joint, j.side)
        if j.joint == "knee":
            assert rel(jA.contact_compression_n, j.contact_compression_n) < 1e-4
            assert "[OpenSim ID]" in jA.moment_label
    vA = rA.muscle("vasti_r")
    assert vA.source == "opensim" and rel(vA.force_n, r3.muscle("vasti_r").force_n * 1.1) < 1e-4
    # 바벨 하중 미포함 → 참고만, 내장 계산 + 경고, 등급 B
    mB = load_motion_3d(trc + extra, "squat", H, BM, 100.0, sto_includes_bar_load=False)
    rB = analyze_3d(mB)
    assert rB.quality.accuracy_tier == "B" and any("참고로만" in w for w in mB.quality.warnings)
    assert rB.muscle("vasti_r").source == "solver"


# --------------------------------------------------------------------------- 전체 흐름·선택 의존성
def test_end_to_end_report_and_viewer(bundles):
    motion, result = analyze_opensim_files(bundles["deadlift"], "deadlift", H, BM, 140.0)
    assert result.quality.accuracy_tier == "B" and len(result.reps) == 3
    assert any(f.startswith("[부하 분배") for f in result.report.findings)
    assert {j.side for j in result.joints} >= {"R", "L", "bilateral"}
    fig = skeleton_figure(motion, 10)
    assert len(fig.data) >= 4


def test_works_without_opensim_package(bundles):
    """opensim 이 import 불가능한 환경을 흉내 내고 전체 3D 분석을 실행."""
    code = (
        "import sys; sys.modules['opensim'] = None\n"
        f"sys.path.insert(0, r'{ROOT}')\n"
        "from core.adapters.opencap_opensim import analyze_opensim_files\n"
        f"m, r = analyze_opensim_files([r'{bundles['squat'][0]}', r'{bundles['squat'][1]}'], 'squat', 1.75, 80, 100, with_what_if=False)\n"
        "print('OK', len(r.reps))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    assert "OK 3" in out.stdout
