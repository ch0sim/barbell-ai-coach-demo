"""Mode B 3D 역동역학 + 양측 정적 최적화 (DESIGN §7.3).

입력 MotionSequence (mode=opensim_3d) 의 landmarks_m 키: '<이름>_r' / '<이름>_l' (hip, knee, ankle, heel, toe,
shoulder, elbow, wrist, knuckle) + 'l5s1', 'ear'. 좌표: OpenSim ground (X 전방, Y 위, Z 우측) [m].

1) 분절 = 강체 막대(Winter 질량·COM·회전반경). 각운동량 H = I⊥ (u × u̇) (장축 회전 무시)
2) 전신 합 → 추정 지면반력·압력중심. 결합 COM 의 좌우 위치로 지렛대 법칙 분배(정적 근사) → 발별 지면반력
3) 하지: 발에서 위로 bottom-up Newton-Euler / 몸통(L5/S1)·팔: 자유단에서 top-down
4) 관절 모멘트를 원위 분절의 굴곡-신전 축(골반 좌우축을 분절축에 직교화)에 투영 → 해부학 부호
5) 양측 근육(좌/우 복제) 정적 최적화, OpenSim 결과 파일이 있고 바벨 하중을 포함하면 그 값으로 대체
평면·대칭 동작에서는 2D 좌우 합산 모델과 같은 값을 준다 (tests/test_opencap_adapter.py).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from core.biomechanics.calibration import Anthropometry
from core.biomechanics.chains import JOINTS
from core.biomechanics.distribution import distribution, integrate_window
from core.biomechanics.filters import derivative, smooth_and_differentiate
from core.biomechanics.joint_contact import contact_loads, rotate_decomposition
from core.biomechanics.kinematics import anatomical_angles_deg, angle_rate_deg, segment_angles_rad
from core.biomechanics.muscle_solver import MuscleModel, load_muscles, solve_static_optimization
from core.biomechanics.segmentation import segment_reps
from core.constants import EPS, GRAVITY_3D
from core.exercises import get_exercise
from core.pipeline import AnalysisOptions, _peak, bench_horizontal_adduction
from core.schemas import (AccuracyTier, BiomechanicsResult, JointKinetics, MotionSequence, MuscleLoad,
                          TargetDistribution)

SIDES = ("r", "l")
SIDE_LABEL = {"r": "R", "l": "L"}

ASSUMPTIONS_3D = [
    "분절은 강체 막대(장축 회전 관성 무시), 질량·COM·회전반경은 Winter(2009) Table 4.1 입니다. (설계안의 Dumas 2007 관성 텐서 대신 2D 와 같은 표를 써서 두 모드가 같은 인체 모델을 공유합니다.)",
    "지면반력은 측정하지 않습니다. 전신 운동방정식으로 합력을 구하고, 결합 COM 의 좌우 위치에 대한 지렛대 법칙(정적 근사)으로 양발에 나눕니다.",
    "바벨 하중은 양손에 1/2 씩 나눕니다 (스쿼트는 팔이 닫힌 고리라 상체 자유물체에 포함).",
    "관절 모멘트는 골반 좌우축을 분절축에 직교화한 굴곡-신전 축에 투영해 보고합니다(내전·회전 성분은 근력 분배에 쓰지 않음).",
    "L5/S1 위치는 고관절 중점-어깨 중점 선 위의 고정 비율, 머리 COM 은 어깨 중점 위 고정 거리로 근사합니다.",
    "근력 분배는 정적 최적화(활성도 제곱합 최소)이며 공동수축을 과소평가할 수 있습니다.",
]
LIMITATIONS_3D = [
    "OpenCap 기본 출력에는 바벨이 모델에 없습니다. OpenSim 역학 결과 파일은 바벨 하중 포함 여부를 확인해야 그대로 쓸 수 있습니다.",
    "근육 PCSA·모멘트 암은 OpenSim 일반 성인 평균 모델(50백분위)입니다. OpenSim Static Optimization 결과가 있으면 하지 근육은 그 값을 씁니다.",
    "OpenSim 이름·좌표 부호(data/opensim_maps.json)는 OpenCap 기본 모델(LaiUhlrich2022.osim)로 확인했지만, 실제 OpenCap 출력 파일의 열 이름·단위로는 재확인이 필요합니다.",
    "이 결과는 공학적 추정치이며 의학적 판단 근거가 아닙니다.",
]


@dataclass
class Body3D:
    name: str
    mass: float
    com: np.ndarray       # (N,3)
    acc: np.ndarray       # (N,3)
    dH: np.ndarray        # (N,3) COM 기준 각운동량 변화율


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), EPS)


def _rod(anthro: Anthropometry, seg: str, name: str, p: np.ndarray, d: np.ndarray, dt: float, mass_scale: float = 1.0) -> Body3D:
    m = anthro.mass(seg) * mass_scale
    com = anthro.com(seg, p, d)
    L = np.linalg.norm(d - p, axis=1)
    rho = anthro.segments[seg].rog_frac or 0.0
    I = m * (rho * L) ** 2
    u = _unit(d - p)
    H = I[:, None] * np.cross(u, derivative(u, dt))
    return Body3D(name, m, com, derivative(derivative(com, dt), dt), derivative(H, dt))


def _point(name: str, m: float, p: np.ndarray, dt: float) -> Body3D:
    return Body3D(name, m, p, derivative(derivative(p, dt), dt), np.zeros_like(p))


def build_bodies_3d(lm: dict[str, np.ndarray], bar: np.ndarray, anthro: Anthropometry, load_kg: float, dt: float
                    ) -> dict[str, Body3D]:
    b: dict[str, Body3D] = {}
    for s in SIDES:
        g = lambda k: lm.get(f"{k}_{s}")
        if g("ankle") is not None and g("toe") is not None:
            b[f"foot_{s}"] = _rod(anthro, "foot", f"foot_{s}", g("ankle"), g("toe"), dt)
        if g("knee") is not None and g("ankle") is not None:
            b[f"shank_{s}"] = _rod(anthro, "shank", f"shank_{s}", g("knee"), g("ankle"), dt)
        if g("hip") is not None and g("knee") is not None:
            b[f"thigh_{s}"] = _rod(anthro, "thigh", f"thigh_{s}", g("hip"), g("knee"), dt)
        if g("shoulder") is not None and g("elbow") is not None:
            b[f"upper_arm_{s}"] = _rod(anthro, "upper_arm", f"upper_arm_{s}", g("shoulder"), g("elbow"), dt)
        if g("elbow") is not None and g("wrist") is not None:
            b[f"forearm_{s}"] = _rod(anthro, "forearm", f"forearm_{s}", g("elbow"), g("wrist"), dt)
        if g("wrist") is not None and g("knuckle") is not None:
            b[f"hand_{s}"] = _rod(anthro, "hand", f"hand_{s}", g("wrist"), g("knuckle"), dt)
    hip_mid = 0.5 * (lm["hip_r"] + lm["hip_l"])
    sh_mid = 0.5 * (lm["shoulder_r"] + lm["shoulder_l"])
    b["pelvis"] = _point("pelvis", anthro.mass("pelvis"), anthro.com("pelvis", lm["l5s1"], hip_mid), dt)
    b["thorax_abdomen"] = _point("thorax_abdomen", anthro.mass("thorax_abdomen"), anthro.com("thorax_abdomen", sh_mid, lm["l5s1"]), dt)
    b["head_neck"] = _rod(anthro, "head_neck", "head_neck", sh_mid, lm["ear"], dt)
    b["head_neck"].com = lm["ear"].copy()                      # com_frac 1.0
    b["head_neck"].acc = derivative(derivative(lm["ear"], dt), dt)
    b["bar"] = _point("bar", float(load_kg), bar, dt)
    return b


def _wrench(bodies: list[Body3D], r: np.ndarray, g: np.ndarray = GRAVITY_3D) -> tuple[np.ndarray, np.ndarray]:
    F = np.zeros_like(r)
    M = np.zeros_like(r)
    for b in bodies:
        f = b.mass * (b.acc - g)
        F += f
        M += np.cross(b.com - r, f) + b.dH
    return F, M


def _half_bar_at_hand(b: Body3D, grip: np.ndarray, z: np.ndarray) -> Body3D:
    """바벨 질량의 1/2 을 해당 손의 좌우 위치(그립)에 둔다: 바 축 위에서 손과 같은 z 로 옮긴 점."""
    shift = np.sum((grip - b.com) * z, axis=1, keepdims=True) * z
    return replace(b, mass=0.5 * b.mass, com=b.com + shift)


def sided_muscles(base: dict[str, MuscleModel], dofs_sided: list[str]) -> list[MuscleModel]:
    """좌/우 근육 복제 ('vasti_r', 관절 키 'knee_r'). 좌우 합 근육(척추기립근 등)은 그대로."""
    out = []
    for m in base.values():
        if m.bilateral:
            if any(m.crosses(d) for d in dofs_sided):
                out.append(m)
            continue
        for s in SIDES:
            ma = {f"{j}_{s}": t for j, t in m.moment_arms.items()}
            if not any(d in ma for d in dofs_sided):
                continue
            loa = {f"{j}_{s}": t for j, t in m.line_of_action.items()}
            tr = {f"{j}_{s}": t for j, t in m.transmission.items()}
            out.append(MuscleModel(f"{m.name}_{s}", m.group, False, m.pcsa_cm2, m.specific_tension, ma, loa, m.status, tr,
                                   m.flare_table, m.hadd_flare_table))
    return out


def sagittal_frame(lm: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(x̂ 전방, ŷ 위, ẑ 우측) 시계열. ẑ = 좌→우 고관절, ŷ = 세계 위쪽을 ẑ 에 직교화."""
    z = _unit(lm["hip_r"] - lm["hip_l"])
    up = np.broadcast_to(np.array([0.0, 1.0, 0.0]), z.shape)
    y = _unit(up - np.sum(up * z, axis=1, keepdims=True) * z)
    x = np.cross(y, z)
    return x, y, z


def project_2d(p: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.stack([np.sum(p * x, axis=1), np.sum(p * y, axis=1)], axis=1)


def analyze_3d(motion: MotionSequence, opts: AnalysisOptions | None = None) -> BiomechanicsResult:
    opts = opts or AnalysisOptions()
    ex = get_exercise(motion.exercise)
    anthro = Anthropometry(motion.subject.height_m, motion.subject.body_mass_kg)
    dt, t, n = motion.dt, np.asarray(motion.time_s, float), motion.n_frames
    filt = lambda a: smooth_and_differentiate(np.asarray(a, float), dt, opts.filter_method, opts.cutoff_hz, opts.sg_window_s)[0]
    lm = {k: filt(v) for k, v in motion.landmarks_m.items()}
    bar = filt(motion.bar_position_m)
    bodies = build_bodies_3d(lm, bar, anthro, motion.load.external_mass_kg, dt)
    X, Y, Z = sagittal_frame(lm)

    chain = ex.chain
    has_legs = not chain.supported
    arms_in_chain = "elbow" in chain.joints
    loads: dict[str, dict] = {}       # dof → dict(F, M, center, axis_from, axis_to, spec, side)

    def put(dof: str, base: str, side: str | None, F: np.ndarray, M: np.ndarray):
        loads[dof] = dict(F=F, M=M, base=base, side=side)

    # ---- 팔·몸통 top-down
    upper_names = ["thorax_abdomen", "head_neck"]
    arm_names = [f"{seg}_{s}" for s in SIDES for seg in ("hand", "forearm", "upper_arm")]
    if arms_in_chain:
        for s in SIDES:
            free = [bodies[f"hand_{s}"], bodies[f"forearm_{s}"], _half_bar_at_hand(bodies["bar"], lm[f"wrist_{s}"], Z)]
            put(f"elbow_{s}", "elbow", s, *_wrench(free, lm[f"elbow_{s}"]))
            free.append(bodies[f"upper_arm_{s}"])
            put(f"shoulder_{s}", "shoulder", s, *_wrench(free, lm[f"shoulder_{s}"]))
    grf = cop_x = None
    if has_legs:
        free = [bodies[k] for k in upper_names + arm_names if k in bodies] + [bodies["bar"]]
        put("l5s1", "l5s1", None, *_wrench(free, lm["l5s1"]))
        # ---- 전신 → 지면반력, 발별 분배
        allb = list(bodies.values())
        origin = np.zeros((n, 3))
        Fg, Mg = _wrench(allb, origin)
        with np.errstate(divide="ignore", invalid="ignore"):
            px = np.where(np.abs(Fg[:, 1]) > 1, Mg[:, 2] / Fg[:, 1], np.nan)
            pz = np.where(np.abs(Fg[:, 1]) > 1, -Mg[:, 0] / Fg[:, 1], np.nan)
        cop = np.stack([px, np.zeros(n), pz], axis=1)
        Tfree = Mg[:, 1] - (cop[:, 2] * Fg[:, 0] - cop[:, 0] * Fg[:, 2])
        mtot = sum(b.mass for b in allb)
        com = sum(b.mass * b.com for b in allb) / mtot
        c = {s: 0.5 * (lm[f"heel_{s}"] + lm[f"toe_{s}"]) for s in SIDES}
        zr, zl = np.sum(c["r"] * Z, 1), np.sum(c["l"] * Z, 1)
        share_r = np.clip((np.sum(com * Z, 1) - zl) / np.where(np.abs(zr - zl) > 1e-6, zr - zl, np.nan), 0.0, 1.0)
        share_r = np.nan_to_num(share_r, nan=0.5)
        share = {"r": share_r, "l": 1.0 - share_r}
        mix = share["r"][:, None] * c["r"] + share["l"][:, None] * c["l"]
        for s in SIDES:
            Fs = share[s][:, None] * Fg
            ps = c[s] + (np.nan_to_num(cop) - mix)
            ps[:, 1] = 0.0
            Ts = (share[s] * np.nan_to_num(Tfree))[:, None] * np.array([0.0, 1.0, 0.0])
            below: list[Body3D] = []
            for joint, seg in (("ankle", "foot"), ("knee", "shank"), ("hip", "thigh")):
                below.append(bodies[f"{seg}_{s}"])
                r = lm[f"{joint}_{s}"]
                Fb, Mb = _wrench(below, r)
                F = Fb - Fs
                M = Mb - np.cross(ps - r, Fs) - Ts
                put(f"{joint}_{s}", joint, s, F, M)
        grf = Fg
        cop_x = np.sum(cop * X, 1)
    else:
        pass

    # ---- 분해·해부학 부호
    dofs = [d for d in loads]
    torques, net_c, net_s, jinfo = {}, {}, {}, {}
    for d, L in loads.items():
        spec = JOINTS[L["base"]]
        sfx = f"_{L['side']}" if L["side"] else ""
        a_from = spec.axis[0] + ("" if spec.axis[0] == "l5s1" else sfx)
        a_to = spec.axis[1] + ("" if spec.axis[1] == "l5s1" else sfx)
        if L["base"] == "l5s1":
            a_from, a_to = "l5s1", "shoulder_mid"
        p_from = lm[a_from] if a_from in lm else 0.5 * (lm["shoulder_r"] + lm["shoulder_l"])
        p_to = lm[a_to] if a_to in lm else 0.5 * (lm["shoulder_r"] + lm["shoulder_l"])
        u = _unit(p_to - p_from)
        zs = _unit(Z - np.sum(Z * u, 1, keepdims=True) * u)
        e_inf = spec.inf_sign * u
        e_ant = _unit(np.cross(zs, e_inf))
        F, M = L["F"], L["M"]
        torques[d] = spec.sigma * np.sum(M * zs, 1)
        net_c[d] = np.sum(F * u, 1)
        net_s[d] = -np.sum(F * e_ant, 1)
        jinfo[d] = (spec, L["side"])

    # ---- 관절각: .mot 우선, 없으면 시상면 투영
    angles: dict[str, np.ndarray] = {}
    proj: dict[str, dict[str, np.ndarray]] = {}
    for s in SIDES:
        p2 = {}
        for k in ("heel", "toe", "ankle", "knee", "hip", "shoulder", "elbow", "wrist", "knuckle"):
            if f"{k}_{s}" in lm:
                p2[k] = project_2d(lm[f"{k}_{s}"], X, Y)
        p2["l5s1"] = project_2d(lm["l5s1"], X, Y)
        p2["ear"] = project_2d(lm["ear"], X, Y)
        proj[s] = p2
        a2 = anatomical_angles_deg(segment_angles_rad(p2))
        for j in ("ankle", "knee", "hip", "shoulder", "elbow"):
            if j in a2:
                angles[f"{j}_{s}"] = a2[j]
        angles.setdefault("l5s1", a2.get("l5s1", np.zeros(n)))
        angles.setdefault("trunk_lean", a2.get("trunk_lean", np.zeros(n)))
    if motion.joint_angles_deg:
        angles.update({k: np.asarray(v, float) for k, v in motion.joint_angles_deg.items()})

    # ---- OpenSim ID 결과로 대체 (바벨 포함일 때만)
    pre = motion.precomputed
    use_pre = bool(pre and pre.includes_external_load)
    sources: dict[str, str] = {}
    if use_pre and pre.joint_moments_nm:
        for d, v in pre.joint_moments_nm.items():
            if d in torques:
                torques[d] = np.asarray(v, float)
                sources[d] = "opensim_id"

    # ---- 정적 최적화 (양측)
    flare = ex.default_shoulder_flare_deg if opts.shoulder_flare_deg is None else opts.shoulder_flare_deg
    so_dofs = list(dofs)
    hadd_rates: dict[str, np.ndarray] = {}
    if str(motion.exercise) == "bench" and flare and flare > 0:
        # 2D 와 같은 가정(팔꿈치 벌림 f, 전완 수직)으로 수평내전 모멘트를 넣는다 (core/pipeline.py 참고)
        for s in SIDES:
            if f"shoulder_{s}" not in torques or f"shoulder_{s}" not in angles:
                continue
            nm = {"bar": "bar", "hand": f"hand_{s}", "forearm": f"forearm_{s}", "upper_arm": f"upper_arm_{s}"}
            m_h, rate = bench_horizontal_adduction(bodies, anthro, flare, angles[f"shoulder_{s}"], dt,
                                                   limb_scale=1.0, bar_scale=0.5, names=nm)
            torques[f"shoulder_hadd_{s}"] = m_h
            angles[f"shoulder_hadd_{s}"] = angles[f"shoulder_{s}"]
            hadd_rates[f"shoulder_hadd_{s}"] = rate
            so_dofs.append(f"shoulder_hadd_{s}")
    muscles = sided_muscles(load_muscles(), so_dofs)
    sol = solve_static_optimization(torques, angles, muscles, so_dofs, flare, use_reserves=opts.use_reserves)
    msrc = {m.name: "solver" for m in muscles}
    if use_pre and pre.muscle_forces_n:
        for i, m in enumerate(muscles):
            if m.name in pre.muscle_forces_n:
                sol.forces[:, i] = np.asarray(pre.muscle_forces_n[m.name], float)
                msrc[m.name] = "opensim"
        sol.activations = sol.forces / np.array([m.f_max for m in muscles])[None, :]

    reps = segment_reps(bar[:, 1], dt, ex.first_phase)

    # ---- 관절 결과
    joints_out: list[JointKinetics] = []
    sensitivity = {}
    seg_omega = {}
    for s in SIDES:
        for seg, (a, b) in {"shank": ("knee", "ankle"), "thigh": ("hip", "knee"), "foot": ("ankle", "toe"),
                            "upper_arm": ("shoulder", "elbow"), "forearm": ("elbow", "wrist")}.items():
            if f"{a}_{s}" in lm and f"{b}_{s}" in lm:
                u = _unit(lm[f"{b}_{s}"] - lm[f"{a}_{s}"])
                seg_omega[f"{seg}_{s}"] = np.cross(u, derivative(u, dt))
    tl = _unit(0.5 * (lm["shoulder_r"] + lm["shoulder_l"]) - 0.5 * (lm["hip_r"] + lm["hip_l"]))
    seg_omega["trunk"] = np.cross(tl, derivative(tl, dt))
    prox_of = {"ankle": "shank", "knee": "thigh", "hip": "trunk", "l5s1": "trunk", "shoulder": "trunk", "elbow": "upper_arm"}
    dist_of = {"ankle": "foot", "knee": "shank", "hip": "thigh", "l5s1": "trunk", "shoulder": "upper_arm", "elbow": "forearm"}
    order = ["ankle", "knee", "hip", "l5s1", "shoulder", "elbow"]
    for d in sorted(dofs, key=lambda x: (order.index(x.split("_")[0]), x)):
        spec, side = jinfo[d]
        c, sh = net_c[d], net_s[d]
        if spec.name == "l5s1" and opts.disc_angle_deg:
            c, sh = rotate_decomposition(c, sh, opts.disc_angle_deg)
        cl = contact_loads(d, c, sh, sol, angles)
        comp, shear = cl.compression, cl.shear
        if use_pre and d in pre.joint_reactions_n:
            jr = np.asarray(pre.joint_reactions_n[d], float)      # (N,3) 자식 분절 프레임 x 전방, y 위, z 우
            comp, shear = -jr[:, 1], -jr[:, 0]
        key = lambda seg: f"{seg}_{side}" if (side and seg != "trunk") else seg
        wd = seg_omega.get(key(dist_of[spec.name]), np.zeros((n, 3)))
        wp = seg_omega.get(key(prox_of[spec.name]), np.zeros((n, 3)))
        M_vec = loads[d]["M"]
        power = np.sum(M_vec * (wd - wp), 1)
        if spec.name == "l5s1":
            sensitivity["l5s1_shear_per_disc_deg_n"] = c * np.pi / 180.0
        ang_key = d if d in angles else spec.name
        jk = JointKinetics(joint=spec.name, side=SIDE_LABEL[side] if side else "bilateral",
                           angle_deg=angles.get(ang_key, np.full(n, np.nan)), net_moment_nm=torques[d], net_axial_n=c,
                           net_shear_n=sh, contact_compression_n=comp, contact_shear_n=shear, joint_power_w=power,
                           moment_label=spec.moment_label + (" [OpenSim ID]" if sources.get(d) else ""),
                           shear_label=spec.shear_label)
        jk.peaks = {"moment_nm": _peak(torques[d], t, reps, "absmax"),
                    "contact_compression_n": _peak(comp, t, reps, "max"),
                    "contact_shear_n": _peak(shear, t, reps, "absmax"),
                    "net_axial_n": _peak(c, t, reps, "max"), "net_shear_n": _peak(sh, t, reps, "absmax")}
        joints_out.append(jk)

    # ---- 근육·분배
    rates = {d: angle_rate_deg(angles[d], dt) for d in dofs if d in angles}
    rates.update(hadd_rates)
    whole = integrate_window(sol, rates, dt)
    per_rep = [(r, integrate_window(sol, rates, dt, r.start_idx, r.end_idx + 1)) for r in reps]
    stress = sol.stress_kpa
    muscles_out = []
    for i, m in enumerate(sol.muscles):
        base = m.name[:-2] if m.name.endswith(("_r", "_l")) else m.name
        muscles_out.append(MuscleLoad(
            muscle=m.name, group=m.group, role=ex.group_roles.get(m.group, "other"), force_n=sol.forces[:, i],
            activation=sol.activations[:, i], stress_kpa=stress[:, i], pcsa_cm2=m.pcsa_cm2, f_max_n=m.f_max,
            peak_force_n=float(np.max(sol.forces[:, i])), peak_stress_kpa=float(np.max(stress[:, i])),
            work_positive_j=float(whole.work_pos[i]), work_negative_j=float(whole.work_neg[i]),
            torque_impulse_nms=float(whole.torque_impulse[i]), source=msrc.get(m.name, "solver"),
            per_rep=[{"rep": r.index, "peak_force_n": float(np.max(sol.forces[r.start_idx:r.end_idx + 1, i])),
                      "torque_impulse_nms": float(ri.torque_impulse[i]), "work_positive_j": float(ri.work_pos[i]),
                      "work_negative_j": float(ri.work_neg[i])} for r, ri in per_rep],
        ))
    dists = []
    for method in ("torque_impulse", "mechanical_work"):
        ok, g, r = distribution(whole, sol, ex.group_roles, method, lumped_bilateral=False)
        dists.append(TargetDistribution(method=method, scope="set", defined=ok, by_group_pct=g, by_role_pct=r))
        for rep, ri in per_rep:
            ok, g, r = distribution(ri, sol, ex.group_roles, method, lumped_bilateral=False)
            dists.append(TargetDistribution(method=method, scope="rep", rep_index=rep.index, defined=ok,
                                            by_group_pct=g, by_role_pct=r))

    q = motion.quality.model_copy()
    q.accuracy_tier = AccuracyTier.A if (use_pre and (pre.joint_moments_nm or pre.muscle_forces_n)) else AccuracyTier.B
    result = BiomechanicsResult(
        inputs={"exercise": str(motion.exercise), "mode": str(motion.mode), "external_mass_kg": motion.load.external_mass_kg,
                "height_m": motion.subject.height_m, "body_mass_kg": motion.subject.body_mass_kg,
                "shoulder_flare_deg": flare, "disc_angle_deg": opts.disc_angle_deg,
                "filter": {"method": opts.filter_method, "cutoff_hz": opts.cutoff_hz},
                "opensim_sources": {"moments": sources, "muscles_from_opensim": [k for k, v in msrc.items() if v == "opensim"]}},
        quality=q, time_s=t, reps=reps, joints=joints_out, muscles=muscles_out, distributions=dists,
        reserve_usage=sol.reserve_fraction(), estimated_grf_n=grf, estimated_cop_x_m=cop_x,
        assumptions=list(ASSUMPTIONS_3D), limitations=list(LIMITATIONS_3D),
    )
    # 리포트용 시상면(오른쪽) 투영 시계열 — 2D 리포트 엔진·민감도 분석 공유
    p2 = proj["r"]
    series = {"kinematics": ex.metrics(p2, {**{k.split("_")[0]: v for k, v in angles.items() if k.endswith("_r")},
                                            "trunk_lean": angles.get("trunk_lean", np.zeros(n))}, project_2d(bar, X, Y)),
              "landmarks_filtered": p2, "bar_filtered": project_2d(bar, X, Y)}
    if "l5s1" in loads:
        F, M = loads["l5s1"]["F"], loads["l5s1"]["M"]
        with np.errstate(divide="ignore", invalid="ignore"):
            series["l5s1_lever_m"] = np.where(np.abs(F[:, 1]) > 1, np.sum(M * Z, 1) / F[:, 1], np.nan)
    series["reserve_overall"] = sol.reserve_overall()
    result.report.metrics = series
    result.report.sensitivity = sensitivity
    return result
