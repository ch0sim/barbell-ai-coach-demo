"""공통 실행기: MotionSequence → BiomechanicsResult (DESIGN §0).

모든 숫자는 core/biomechanics 의 결정론적 계산에서 나온다.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from core.biomechanics.body_model import build_bodies_2d
from core.biomechanics.calibration import Anthropometry, estimate_l5s1
from core.biomechanics.chains import JOINTS
from core.biomechanics.distribution import distribution, integrate_window
from core.biomechanics.filters import smooth_and_differentiate
from core.biomechanics.inverse_dynamics import joint_power, solve_chain_2d
from core.biomechanics.joint_contact import contact_loads, rotate_decomposition
from core.biomechanics.kinematics import anatomical_angles_deg, angle_rate_deg, segment_angles_rad
from core.biomechanics.muscle_solver import load_muscles, select_muscles, solve_static_optimization
from core.biomechanics.segmentation import segment_reps
from core.exercises import get_exercise
from core.schemas import (BiomechanicsResult, JointKinetics, MotionSequence, MuscleLoad, PeakValue, RepSegment,
                          TargetDistribution)


@dataclass
class AnalysisOptions:
    filter_method: str = "butterworth"     # butterworth | savgol | none
    cutoff_hz: float = 4.0                 # filters.DEFAULT_CUTOFF_HZ 근거 참고
    sg_window_s: float = 0.25
    shoulder_flare_deg: float | None = None  # None → 운동 기본값
    disc_angle_deg: float = 0.0             # L5/S1 디스크 축 보정각 β_disc (전방 +)
    use_reserves: bool = True
    lumped_bilateral: bool = True
    l5s1_fraction: float | None = None      # None → data/segment_lengths.json
    l5s1_posterior_offset_m: float | None = None
    extra: dict = field(default_factory=dict)


ASSUMPTIONS_2D = [
    "분절은 강체, 관절은 핀 조인트(시상면 2D)로 가정합니다.",
    "좌우 대칭 가정: 좌우 사지를 합산해 풀고 사지 관절 값은 한쪽 기준(÷2)으로 보고합니다. L5/S1 은 전체 값입니다.",
    "분절 질량·COM·회전반경은 Winter(2009) Table 4.1, 분절 길이비는 Drillis & Contini 입니다. 흉부+복부·골반은 회전반경이 표에 없어 질점으로 근사합니다.",
    "L5/S1 위치는 고관절-어깨 선 위의 고정 비율로 근사합니다(문헌 회귀식 미확인).",
    "Winter 표의 복부/골반 경계(L4-L5)를 L5/S1 대용으로 씁니다.",
    "외부 하중은 바벨 질점의 운동방정식에서 F = m(g − a_bar) 로 계산합니다.",
    "지면반력은 측정하지 않고 top-down 으로 계산을 피합니다. 계산된 압력중심(COP)은 타당성 검사용 추정치입니다.",
    "근력 분배는 정적 최적화(활성도 제곱합 최소)이며 공동수축을 과소평가할 수 있습니다.",
    "근육 힘-길이-속도 관계는 반영하지 않습니다(Fmax 상수).",
]

LIMITATIONS_2D = [
    "단일 카메라 2D 투영: 시상면 밖 회전이 있으면 모멘트 암이 과소평가됩니다(측면 점수 참고).",
    "요추 곡률(골반 대비 몸통 굴곡)을 관측할 수 없어 L5/S1 전단력은 디스크 경사 가정에 민감합니다.",
    "2D 에서 척추기립근은 등척성으로 계산되어 기계적 일 기준 비율에 포함되지 않습니다(토크 충격량 기준 비율 참고).",
    "근육 PCSA·모멘트 암은 OpenSim 일반 성인 평균 모델(50백분위)이며 개인차가 ±20% 이상일 수 있습니다.",
    "발목처럼 순수 모멘트가 작은 관절은 큰 항끼리의 차이라서 키포인트 노이즈에 민감합니다(합성 검증: 2 px 노이즈에서 10~25%).",
    "이 결과는 공학적 추정치이며 의학적 판단 근거가 아닙니다.",
]


def _peak(series: np.ndarray, t: np.ndarray, reps: list[RepSegment], mode: str = "max") -> PeakValue:
    s = np.asarray(series, float)
    if not np.any(np.isfinite(s)):
        return PeakValue(value=float("nan"), time_s=float("nan"))
    idx = int(np.nanargmax(s) if mode == "max" else (np.nanargmin(s) if mode == "min" else np.nanargmax(np.abs(s))))
    rep_idx = next((r.index for r in reps if r.start_idx <= idx <= r.end_idx), None)
    return PeakValue(value=float(s[idx]), time_s=float(t[idx]), rep_index=rep_idx)


def prepare_landmarks_2d(motion: MotionSequence, opts: AnalysisOptions, anthro: Anthropometry) -> tuple[dict, np.ndarray]:
    lm = {k: np.asarray(v, float)[:, :2] for k, v in motion.landmarks_m.items()}
    bar = np.asarray(motion.bar_position_m, float)[:, :2]
    if "l5s1" not in lm and "hip" in lm and "shoulder" in lm:
        p = anthro.l5s1_params
        frac = p["fraction_hip_to_shoulder"] if opts.l5s1_fraction is None else opts.l5s1_fraction
        off = p["posterior_offset_m"] if opts.l5s1_posterior_offset_m is None else opts.l5s1_posterior_offset_m
        lm["l5s1"] = estimate_l5s1(lm["hip"], lm["shoulder"], frac, off)
    return lm, bar


def filter_landmarks(lm: dict, bar: np.ndarray, dt: float, opts: AnalysisOptions) -> tuple[dict, np.ndarray]:
    f = lambda x: smooth_and_differentiate(x, dt, opts.filter_method, opts.cutoff_hz, opts.sg_window_s)[0]
    return {k: f(v) for k, v in lm.items()}, f(bar)


G = 9.80665


def bench_horizontal_adduction(bodies: dict, anthro: Anthropometry, flare_deg: float,
                               shoulder_angle_deg: np.ndarray, dt: float, limb_scale: float = 0.5,
                               bar_scale: float = 0.5, names: dict[str, str] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """벤치프레스 어깨 수평내전 모멘트(한쪽 팔, + = 수평내전 필요) [Nm] 와 수평내전 각속도 [rad/s].

    측면 영상은 그립 폭 방향(좌우)을 못 보므로 어깨 모멘트 중 수평내전 성분이 2D 역동역학에서 빠진다.
    팔꿈치 벌림 f 와 '전완은 세계 수직'(벤치 표준 자세) 가정으로 손·전완·바의 좌우 위치를 정한다:
        팔꿈치·손의 좌우 거리 = L_상완 sin f,  상완 COM = c_상완 L_상완 sin f
    몸통이 수평(누운 자세)이라 세계 수직 하중 m(g + a_y) 가 몸의 전후 방향 → 모멘트는 상하축(y) 성분.
        M_hadd = Σ 좌우거리_i · m_i (g + a_y,i)
    2D 좌우 합산 모델: 사지 몸체 질량은 좌우 합이라 limb_scale = 0.5, 바도 bar_scale = 0.5 (한 팔 몫).
    3D 양측 모델: 사지는 한쪽 몸체(limb_scale = 1), 바는 0.5. names 로 몸체 이름(예: 'hand' → 'hand_r')을 바꾼다.
    상완 방향 u = cos f (sin φ, −cos φ, 0) + sin f ẑ 의 각속도 y 성분 = sin f cos f cos φ · φ̇.
    """
    f = np.radians(flare_deg)
    l1 = anthro.expected_length("upper_arm")
    cf = anthro.segments["upper_arm"].com_frac
    lat_elbow = l1 * np.sin(f)
    names = names or {}
    m_hadd = np.zeros_like(shoulder_angle_deg, dtype=float)
    for name, lat in (("bar", lat_elbow), ("hand", lat_elbow), ("forearm", lat_elbow), ("upper_arm", cf * lat_elbow)):
        b = bodies.get(names.get(name, name))
        if b is None:
            continue
        scale = bar_scale if name == "bar" else limb_scale
        m_hadd += scale * lat * b.mass * (G + b.acc[:, 1])
    phi = np.radians(shoulder_angle_deg)
    rate = np.sin(f) * np.cos(f) * np.cos(phi) * np.gradient(np.unwrap(phi), dt)
    return m_hadd, rate


def analyze(motion: MotionSequence, opts: AnalysisOptions | None = None) -> BiomechanicsResult:
    opts = opts or AnalysisOptions()
    ex = get_exercise(motion.exercise)
    anthro = Anthropometry(motion.subject.height_m, motion.subject.body_mass_kg)
    dt, t = motion.dt, np.asarray(motion.time_s, float)
    n = motion.n_frames

    lm_raw, bar_raw = prepare_landmarks_2d(motion, opts, anthro)
    lm, bar = filter_landmarks(lm_raw, bar_raw, dt, opts)

    # 기구학
    phi = segment_angles_rad(lm)
    angles = anatomical_angles_deg(phi)
    if motion.joint_angles_deg:          # 3D .mot 에서 온 각도가 있으면 우선
        angles.update({k: np.asarray(v, float) for k, v in motion.joint_angles_deg.items()})

    # 역동역학
    bodies = build_bodies_2d(lm, bar, anthro, motion.load.external_mass_kg, dt, opts.lumped_bilateral)
    idr = solve_chain_2d(bodies, lm, ex.chain, opts.lumped_bilateral)

    # 정적 최적화
    dofs = [d for d in ex.dofs if d in idr.joints]
    torques = {d: idr.joints[d].moment_anat for d in dofs}
    flare = ex.default_shoulder_flare_deg if opts.shoulder_flare_deg is None else opts.shoulder_flare_deg
    so_dofs = list(dofs)
    so_angles = dict(angles)
    hadd_rate = None
    if str(motion.exercise) == "bench" and flare and flare > 0 and "shoulder" in torques:
        torques["shoulder_hadd"], hadd_rate = bench_horizontal_adduction(bodies, anthro, flare, angles["shoulder"], dt)
        so_angles["shoulder_hadd"] = angles["shoulder"]
        so_dofs.append("shoulder_hadd")
    muscles = select_muscles(load_muscles(), so_dofs)
    sol = solve_static_optimization(torques, so_angles, muscles, so_dofs, flare, use_reserves=opts.use_reserves)

    # 반복 분할
    sig = bar[:, 1] if ex.rep_signal == "bar_y" else lm.get("hip", bar)[:, 1]
    reps = segment_reps(sig, dt, ex.first_phase)

    # 관절 결과
    rates = {d: angle_rate_deg(angles[d], dt) for d in dofs if d in angles}
    if hadd_rate is not None:
        rates["shoulder_hadd"] = hadd_rate
    omega = {k: np.gradient(v, dt) for k, v in phi.items()}
    joints_out: list[JointKinetics] = []
    sensitivity: dict = {}
    for d in dofs:
        jl, spec = idr.joints[d], JOINTS[d]
        net_c, net_s = jl.net_axial, jl.net_shear
        if d == "l5s1" and opts.disc_angle_deg:
            net_c, net_s = rotate_decomposition(net_c, net_s, opts.disc_angle_deg)
        cl = contact_loads(d, net_c, net_s, sol, angles)
        prox_seg = "trunk_line" if (d == "hip") else spec.proximal_segment
        w_d = omega.get(spec.distal_segment, np.zeros(n))
        w_p = omega.get(prox_seg, np.zeros(n))
        power = joint_power(jl.moment_on_distal, w_d, w_p, jl.limb_factor)
        if d == "l5s1":
            sensitivity["l5s1_shear_per_disc_deg_n"] = (net_c * np.pi / 180.0)
        jk = JointKinetics(
            joint=d, side="per_limb" if jl.limb_factor < 1 else "bilateral",
            angle_deg=angles.get(d, np.full(n, np.nan)),
            net_moment_nm=jl.moment_anat, net_axial_n=net_c, net_shear_n=net_s,
            contact_compression_n=cl.compression, contact_shear_n=cl.shear, joint_power_w=power,
            moment_label=spec.moment_label, shear_label=spec.shear_label,
        )
        jk.peaks = {
            "moment_nm": _peak(jl.moment_anat, t, reps, "absmax"),
            "contact_compression_n": _peak(cl.compression, t, reps, "max"),
            "contact_shear_n": _peak(cl.shear, t, reps, "absmax"),
            "net_axial_n": _peak(net_c, t, reps, "max"),
            "net_shear_n": _peak(net_s, t, reps, "absmax"),
        }
        joints_out.append(jk)

    # 근육 결과
    whole = integrate_window(sol, rates, dt)
    per_rep_int = [(r, integrate_window(sol, rates, dt, r.start_idx, r.end_idx + 1)) for r in reps]
    stress = sol.stress_kpa
    muscles_out: list[MuscleLoad] = []
    for i, m in enumerate(sol.muscles):
        per_rep = [{"rep": r.index,
                    "peak_force_n": float(np.max(sol.forces[r.start_idx:r.end_idx + 1, i])),
                    "torque_impulse_nms": float(ri.torque_impulse[i]),
                    "work_positive_j": float(ri.work_pos[i]), "work_negative_j": float(ri.work_neg[i])}
                   for r, ri in per_rep_int]
        muscles_out.append(MuscleLoad(
            muscle=m.name, group=m.group, role=ex.group_roles.get(m.group, "other"),
            force_n=sol.forces[:, i], activation=sol.activations[:, i], stress_kpa=stress[:, i],
            pcsa_cm2=m.pcsa_cm2, f_max_n=m.f_max,
            peak_force_n=float(np.max(sol.forces[:, i])), peak_stress_kpa=float(np.max(stress[:, i])),
            work_positive_j=float(whole.work_pos[i]), work_negative_j=float(whole.work_neg[i]),
            torque_impulse_nms=float(whole.torque_impulse[i]), per_rep=per_rep,
        ))

    # 부하 비율
    dists: list[TargetDistribution] = []
    for method in ("torque_impulse", "mechanical_work"):
        ok, g, r = distribution(whole, sol, ex.group_roles, method, opts.lumped_bilateral)
        dists.append(TargetDistribution(method=method, scope="set", defined=ok, by_group_pct=g, by_role_pct=r))
        for rep, ri in per_rep_int:
            ok, g, r = distribution(ri, sol, ex.group_roles, method, opts.lumped_bilateral)
            dists.append(TargetDistribution(method=method, scope="rep", rep_index=rep.index, defined=ok,
                                            by_group_pct=g, by_role_pct=r))

    result = BiomechanicsResult(
        inputs={"exercise": str(motion.exercise), "mode": str(motion.mode), "external_mass_kg": motion.load.external_mass_kg,
                "height_m": motion.subject.height_m, "body_mass_kg": motion.subject.body_mass_kg,
                "shoulder_flare_deg": flare, "disc_angle_deg": opts.disc_angle_deg,
                "filter": {"method": opts.filter_method, "cutoff_hz": opts.cutoff_hz}},
        quality=motion.quality, time_s=t, reps=reps, joints=joints_out, muscles=muscles_out, distributions=dists,
        reserve_usage=sol.reserve_fraction(),
        estimated_grf_n=idr.grf, estimated_cop_x_m=idr.cop_x,
        assumptions=list(ASSUMPTIONS_2D), limitations=list(LIMITATIONS_2D),
    )
    # L5/S1 유효 하중 모멘트 암 = M_z / F_y (상체 하중 합력의 L5/S1 기준 수평거리, 동적 등가)
    series: dict = {"kinematics": ex.metrics(lm, angles, bar)}
    if "l5s1" in idr.joints:
        jl = idr.joints["l5s1"]
        with np.errstate(divide="ignore", invalid="ignore"):
            series["l5s1_lever_m"] = np.where(np.abs(jl.force_on_distal[:, 1]) > 1.0,
                                              jl.moment_on_distal / jl.force_on_distal[:, 1], np.nan)
    series["reserve_overall"] = sol.reserve_overall()
    series["landmarks_filtered"] = lm
    series["bar_filtered"] = bar
    result.report.sensitivity = {k: v for k, v in sensitivity.items()}
    result.report.metrics = series
    return result
