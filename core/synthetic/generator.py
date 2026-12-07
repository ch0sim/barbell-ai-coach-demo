"""평면 링크 순기구학으로 합성 자세·동작을 만든다 (우측면 정규화 좌표, X 전방, Y 위, 단위 m).

정답을 알고 있는 입력을 만드는 용도라 물리 엔진 코드는 쓰지 않는다.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from core.biomechanics.calibration import load_json
from core.schemas import AnalysisMode, CaptureQuality, ExerciseId, LoadInfo, MotionSequence, SubjectInfo

LANDMARKS = ["heel", "toe", "ankle", "knee", "hip", "shoulder", "elbow", "wrist", "knuckle", "ear"]


@dataclass(frozen=True)
class BodyDims:
    height_m: float

    def _r(self, key: str) -> float:
        d = load_json("segment_lengths.json")
        if key in d["lengths"]:
            return d["lengths"][key]
        return d["derived"][key]

    @property
    def ankle_h(self) -> float: return load_json("segment_lengths.json")["heights"]["ankle"] * self.height_m
    @property
    def shank(self) -> float: return self._r("shank") * self.height_m
    @property
    def thigh(self) -> float: return self._r("thigh") * self.height_m
    @property
    def trunk(self) -> float: return self._r("trunk_hip_to_shoulder") * self.height_m
    @property
    def upper_arm(self) -> float: return self._r("upper_arm") * self.height_m
    @property
    def forearm(self) -> float: return self._r("forearm") * self.height_m
    @property
    def hand(self) -> float: return self._r("hand") * self.height_m
    @property
    def foot(self) -> float: return self._r("foot") * self.height_m
    @property
    def neck_to_ear(self) -> float:   # 어깨→머리 COM (data/segment_lengths.json approximations)
        return load_json("segment_lengths.json")["approximations"]["head_com_above_shoulder_frac_H"] * self.height_m


# 바 위치 오프셋 (어깨 기준, 몸통 좌표: +전방, +위). data/exercises/squat.json 과 같은 값
BAR_OFFSETS = {k: tuple(v) for k, v in load_json("exercises/squat.json")["bar_offset_from_shoulder_m"].items()
               if not k.startswith("_")}
FOOT_HEEL_FRAC = 0.25      # 발목 아래 지점에서 뒤꿈치까지 = 발 길이의 25% (합성용)


def _two_link_ik(s: np.ndarray, w: np.ndarray, l1: float, l2: float, elbow_sign: float = -1.0) -> np.ndarray:
    """어깨 s, 손목 w → 팔꿈치 (평면 2링크). elbow_sign 으로 해 선택."""
    d = w - s
    dist = float(np.clip(np.linalg.norm(d), abs(l1 - l2) + 1e-6, l1 + l2 - 1e-6))   # 도달 불가 거리는 경계로
    a = (l1 ** 2 - l2 ** 2 + dist ** 2) / (2 * dist)
    h = np.sqrt(max(l1 ** 2 - a ** 2, 0.0))
    u = d / np.linalg.norm(d)
    perp = np.array([-u[1], u[0]])
    return s + a * u + elbow_sign * h * perp


def _rot(v: tuple[float, float], lean_rad: float) -> np.ndarray:
    """몸통 좌표(전방, 위) → 세계 좌표. 몸통이 전방으로 lean 만큼 기울어 있을 때."""
    f, u = v
    c, s = np.cos(lean_rad), np.sin(lean_rad)
    return np.array([f * c + u * s, -f * s + u * c])


def standing_lower(dims: BodyDims, shank_tilt_deg: float, thigh_deg: float, trunk_lean_deg: float) -> dict[str, np.ndarray]:
    """하지·몸통 기본 자세. shank_tilt: 정강이 전방 기울기, thigh: 대퇴의 수직 대비 각(엉덩이 후방), trunk_lean: 상체 전경각."""
    ts, tt, lam = np.radians([shank_tilt_deg, thigh_deg, trunk_lean_deg])
    ankle = np.array([0.0, dims.ankle_h])
    heel = np.array([-FOOT_HEEL_FRAC * dims.foot, 0.0])
    toe = np.array([(1 - FOOT_HEEL_FRAC) * dims.foot, 0.0])
    knee = ankle + dims.shank * np.array([np.sin(ts), np.cos(ts)])
    hip = knee + dims.thigh * np.array([-np.sin(tt), np.cos(tt)])
    shoulder = hip + dims.trunk * np.array([np.sin(lam), np.cos(lam)])
    ear = shoulder + dims.neck_to_ear * np.array([np.sin(lam), np.cos(lam)])
    return dict(heel=heel, toe=toe, ankle=ankle, knee=knee, hip=hip, shoulder=shoulder, ear=ear)


def squat_pose(dims: BodyDims, shank_tilt_deg: float, thigh_deg: float, trunk_lean_deg: float,
               bar_position: str = "high_bar") -> tuple[dict[str, np.ndarray], np.ndarray]:
    p = standing_lower(dims, shank_tilt_deg, thigh_deg, trunk_lean_deg)
    lam = np.radians(trunk_lean_deg)
    bar = p["shoulder"] + _rot(BAR_OFFSETS[bar_position], lam)
    wrist = bar + _rot((0.03, -0.02), lam)
    # 바를 잡은 손은 어깨보다 바깥(좌우)에 있어 팔이 측면 영상에서 짧게 투영된다:
    # 팔꿈치는 어깨 아래·뒤 (몸통 좌표 뒤 6 cm, 아래 16 cm). 시상면 2링크 IK 는 손목이 어깨에 너무 가까워 쓸 수 없음
    elbow = p["shoulder"] + _rot((-0.06, -0.16), lam)
    knuckle = wrist + 0.5 * dims.hand * (wrist - elbow) / np.linalg.norm(wrist - elbow)
    p.update(elbow=elbow, wrist=wrist, knuckle=knuckle)
    return p, bar


def deadlift_pose(dims: BodyDims, shank_tilt_deg: float, thigh_deg: float, trunk_lean_deg: float,
                  arm_angle_deg: float = 0.0) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """팔은 어깨에서 수직 아래(arm_angle_deg 만큼 전방으로 기울임). 바는 손바닥(손목→손끝 35%)."""
    p = standing_lower(dims, shank_tilt_deg, thigh_deg, trunk_lean_deg)
    a = np.radians(arm_angle_deg)
    down = np.array([np.sin(a), -np.cos(a)])
    elbow = p["shoulder"] + dims.upper_arm * down
    wrist = elbow + dims.forearm * down
    knuckle = wrist + 0.5 * dims.hand * down
    bar = wrist + 0.35 * dims.hand * down
    p.update(elbow=elbow, wrist=wrist, knuckle=knuckle)
    return p, bar


def bench_pose(dims: BodyDims, shoulder_flex_deg: float, elbow_flex_deg: float, bench_height: float = 0.45,
               ) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """누운 자세: 머리가 −X 쪽, 해부학적 전방 = +Y (우측면 시점이 되도록 배치)."""
    hip = np.array([0.0, bench_height + 0.10])
    shoulder = hip + np.array([-dims.trunk, 0.0])
    ear = shoulder + np.array([-dims.neck_to_ear, 0.0])
    knee = hip + np.array([dims.thigh * 0.8, dims.thigh * 0.6 - 0.05])
    ankle = knee + np.array([0.05, -(knee[1] - dims.ankle_h)])
    heel = ankle + np.array([-FOOT_HEEL_FRAC * dims.foot, -dims.ankle_h])
    toe = ankle + np.array([(1 - FOOT_HEEL_FRAC) * dims.foot, -dims.ankle_h])
    # 몸통 φ = 180°. 어깨 굴곡 = φ_ua − 180 + 180 = φ_ua
    phi_ua = np.radians(shoulder_flex_deg)
    elbow = shoulder + dims.upper_arm * np.array([np.cos(phi_ua), np.sin(phi_ua)])
    phi_fa = phi_ua + np.radians(elbow_flex_deg)
    wrist = elbow + dims.forearm * np.array([np.cos(phi_fa), np.sin(phi_fa)])
    knuckle = wrist + 0.5 * dims.hand * np.array([np.cos(phi_fa), np.sin(phi_fa)])
    bar = wrist + 0.35 * dims.hand * np.array([np.cos(phi_fa), np.sin(phi_fa)])
    return dict(heel=heel, toe=toe, ankle=ankle, knee=knee, hip=hip, shoulder=shoulder, ear=ear,
                elbow=elbow, wrist=wrist, knuckle=knuckle), bar


def ohp_pose(dims: BodyDims, shoulder_flex_deg: float, elbow_flex_deg: float, trunk_lean_deg: float = 0.0
             ) -> tuple[dict[str, np.ndarray], np.ndarray]:
    p = standing_lower(dims, 0.0, 0.0, trunk_lean_deg)
    phi_trunk = np.radians(90.0 - trunk_lean_deg)
    phi_ua = phi_trunk + np.radians(shoulder_flex_deg) - np.pi
    elbow = p["shoulder"] + dims.upper_arm * np.array([np.cos(phi_ua), np.sin(phi_ua)])
    phi_fa = phi_ua + np.radians(elbow_flex_deg)
    wrist = elbow + dims.forearm * np.array([np.cos(phi_fa), np.sin(phi_fa)])
    knuckle = wrist + 0.5 * dims.hand * np.array([np.cos(phi_fa), np.sin(phi_fa)])
    bar = wrist + 0.35 * dims.hand * np.array([np.cos(phi_fa), np.sin(phi_fa)])
    p.update(elbow=elbow, wrist=wrist, knuckle=knuckle)
    return p, bar


def balanced_squat_angles(dims: BodyDims, knee_flex_deg: float, trunk_lean_deg: float, bar_position: str = "high_bar"
                          ) -> tuple[float, float]:
    """무릎 굴곡각 κ = θs + θt 와 상체 전경각이 주어졌을 때 바가 발 중앙 위에 오도록 (θs, θt) 를 찾는다."""
    midfoot = 0.5 * ((1 - FOOT_HEEL_FRAC) * dims.foot - FOOT_HEEL_FRAC * dims.foot)

    def f(ts: float) -> float:
        _, bar = squat_pose(dims, ts, knee_flex_deg - ts, trunk_lean_deg, bar_position)
        return bar[0] - midfoot

    lo, hi = 0.0, knee_flex_deg
    if f(lo) * f(hi) > 0:
        raise ValueError("발 중앙 위로 바를 맞출 수 없는 자세입니다")
    ts = brentq(f, lo, hi, xtol=1e-10)
    return ts, knee_flex_deg - ts


def system_com_x(lm: dict[str, np.ndarray], bar: np.ndarray, body_mass_kg: float, load_kg: float) -> float:
    """사람(Winter 질량비, 사지 ×2) + 바벨 결합 COM 의 x [m]. 합성 자세의 균형 맞추기 전용 (물리 엔진과 별개 구현)."""
    W = load_json("anthropometry_winter.json")["segments"]
    f = load_json("segment_lengths.json")["l5s1_location"]["fraction_hip_to_shoulder"]
    l5 = lm["hip"] + f * (lm["shoulder"] - lm["hip"])
    seg = lambda s, p, d: (W[s]["mass_frac"] * body_mass_kg, p[0] + W[s]["com_frac"] * (d[0] - p[0]))
    parts = [
        seg("foot", lm["ankle"], lm["toe"]), seg("shank", lm["knee"], lm["ankle"]), seg("thigh", lm["hip"], lm["knee"]),
        seg("upper_arm", lm["shoulder"], lm["elbow"]), seg("forearm", lm["elbow"], lm["wrist"]),
        seg("hand", lm["wrist"], lm["knuckle"]),
    ]
    parts = [(2 * m, x) for m, x in parts]
    parts += [seg("pelvis", l5, lm["hip"]), seg("thorax_abdomen", lm["shoulder"], l5),
              (W["head_neck"]["mass_frac"] * body_mass_kg, lm["ear"][0]), (load_kg, bar[0])]
    m = sum(p[0] for p in parts)
    return sum(p[0] * p[1] for p in parts) / m


def midfoot_x(dims: BodyDims) -> float:
    return 0.5 * ((1 - FOOT_HEEL_FRAC) * dims.foot - FOOT_HEEL_FRAC * dims.foot)


def balance_about_ankle(lm: dict[str, np.ndarray], bar: np.ndarray, dims: BodyDims, body_mass_kg: float, load_kg: float
                        ) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """발 위 모든 점을 발목 중심으로 회전시켜 결합 COM 을 발 중앙 위에 둔다 (역진자 균형)."""
    above = [k for k in lm if k not in ("heel", "toe", "ankle")]
    a = lm["ankle"]

    def rotated(phi: float):
        c, s = np.cos(phi), np.sin(phi)
        R = np.array([[c, -s], [s, c]])
        out = dict(lm)
        for k in above:
            out[k] = a + R @ (lm[k] - a)
        return out, a + R @ (bar - a)

    target = midfoot_x(dims)
    g = lambda phi: system_com_x(*rotated(phi), body_mass_kg, load_kg) - target
    phi = brentq(g, -0.6, 0.6, xtol=1e-12)
    return rotated(phi)


def balanced_pose(pose_fn, dims: BodyDims, knee_flex_deg: float, trunk_lean_deg: float, body_mass_kg: float,
                  load_kg: float, **kw) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """무릎 굴곡각 κ = θs+θt, 상체 전경각 고정에서 결합 COM 이 발 중앙 위에 오도록 θs 를 찾는다."""
    target = midfoot_x(dims)
    if knee_flex_deg < 1e-6:
        lm, bar = pose_fn(dims, 0.0, 0.0, trunk_lean_deg, **kw)
        return balance_about_ankle(lm, bar, dims, body_mass_kg, load_kg)
    g = lambda ts: system_com_x(*pose_fn(dims, ts, knee_flex_deg - ts, trunk_lean_deg, **kw), body_mass_kg, load_kg) - target
    lo, hi = 0.0, knee_flex_deg
    if g(lo) * g(hi) > 0:
        lm, bar = pose_fn(dims, 0.5 * knee_flex_deg, 0.5 * knee_flex_deg, trunk_lean_deg, **kw)
        return balance_about_ankle(lm, bar, dims, body_mass_kg, load_kg)
    ts = brentq(g, lo, hi, xtol=1e-10)
    return pose_fn(dims, ts, knee_flex_deg - ts, trunk_lean_deg, **kw)


def projected_arm(shoulder: np.ndarray, theta_deg: float, flare_deg: float, v_up: np.ndarray, v_h: np.ndarray,
                  dims: BodyDims) -> dict[str, np.ndarray]:
    """3D 팔을 시상면에 정사영. 상완 = cosθ·v_up + sinθ·(cos f·v_h + sin f·ẑ), 전완은 수직(v_up).
    θ: 락아웃(팔 수직) 기준 상완 각, f: 팔꿈치 벌림각(ẑ 성분은 측면 영상에서 보이지 않음)."""
    th, f = np.radians(theta_deg), np.radians(flare_deg)
    elbow = shoulder + dims.upper_arm * (np.cos(th) * v_up + np.sin(th) * np.cos(f) * v_h)
    wrist = elbow + dims.forearm * v_up
    knuckle = wrist + 0.5 * dims.hand * v_up
    return dict(elbow=elbow, wrist=wrist, knuckle=knuckle, bar=wrist + 0.35 * dims.hand * v_up)


def bench_pose_bar_path(dims: BodyDims, s: float, bench_height: float = 0.45, flare_deg: float = 45.0
                        ) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """벤치: 상완이 수직(락아웃) → 수평보다 10° 아래(최저점), 전완 수직, 팔꿈치 벌림 flare (bench.json 기본 45°)."""
    lm, _ = bench_pose(dims, 90.0, 0.0, bench_height)
    arm = projected_arm(lm["shoulder"], 100.0 * s, flare_deg, np.array([0.0, 1.0]), np.array([1.0, 0.0]), dims)
    bar = arm.pop("bar")
    lm.update(arm)
    return lm, bar


def ohp_pose_projected(dims: BodyDims, s: float, flare_deg: float = 30.0, trunk_lean_deg: float = 0.0
                       ) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """OHP: s=0 바가 어깨 앞(상완 θ=140°), s=1 락아웃(θ=0). 전완 수직."""
    p = standing_lower(dims, 0.0, 0.0, trunk_lean_deg)
    arm = projected_arm(p["shoulder"], 140.0 * (1.0 - s), flare_deg, np.array([0.0, 1.0]), np.array([1.0, 0.0]), dims)
    bar = arm.pop("bar")
    p.update(arm)
    return p, bar


def _phase(t: np.ndarray, rep_s: float, pause_s: float) -> np.ndarray:
    """0(시작 자세) → 1(반대 극점) → 0 를 반복하는 매끄러운 위상. 반복 사이 pause_s 정지."""
    period = rep_s + pause_s
    tau = np.mod(t, period)
    s = np.where(tau < rep_s, 0.5 * (1 - np.cos(2 * np.pi * tau / rep_s)), 0.0)
    return s


EXERCISE_DEFAULTS = {
    "squat": dict(bar_position="high_bar", load=100.0),
    "deadlift": dict(bar_position="hands", load=140.0),
    "bench": dict(bar_position="hands", load=60.0),
    "ohp": dict(bar_position="hands", load=50.0),
}


def synthetic_series(exercise: str, height_m: float = 1.75, n_reps: int = 3, rep_s: float = 2.4, pause_s: float = 0.6,
                     fps: float = 30.0, trunk_lean_bottom_deg: float = 40.0, knee_flex_bottom_deg: float = 100.0,
                     lean_drift_per_rep_deg: float = 0.0, body_mass_kg: float = 80.0, load_kg: float | None = None
                     ) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """반복 동작 시계열 (landmarks_t (N,2), bar_t (N,2), t). 서서 하는 종목은 매 프레임 결합 COM 이 발 중앙 위.

    lean_drift_per_rep_deg: 반복마다 최저점 상체 전경각이 늘어나는 양 (피로 시뮬레이션, 리포트 테스트용).
    """
    dims = BodyDims(height_m)
    load = EXERCISE_DEFAULTS[exercise]["load"] if load_kg is None else load_kg
    total = pause_s + n_reps * (rep_s + pause_s)
    t = np.arange(0.0, total, 1.0 / fps)
    s = _phase(t - pause_s, rep_s, pause_s) * (t >= pause_s) * (t < pause_s + n_reps * (rep_s + pause_s))
    rep_idx = np.clip(np.floor((t - pause_s) / (rep_s + pause_s)), 0, n_reps - 1)
    frames = []
    for si, ri in zip(s, rep_idx):
        if exercise == "squat":
            lam_b = trunk_lean_bottom_deg + lean_drift_per_rep_deg * ri
            frames.append(balanced_pose(squat_pose, dims, si * knee_flex_bottom_deg, 5.0 + si * (lam_b - 5.0),
                                        body_mass_kg, load, bar_position="high_bar"))
        elif exercise == "deadlift":
            lam_b = 45.0 + lean_drift_per_rep_deg * ri
            u = 1.0 - si        # s=0 → 바닥(시작), s=1 → 락아웃. 팔은 수직
            frames.append(balanced_pose(deadlift_pose, dims, u * 75.0, u * lam_b + (1 - u) * 2.0, body_mass_kg, load))
        elif exercise == "bench":
            frames.append(bench_pose_bar_path(dims, si))
        elif exercise == "ohp":
            lm, bar = ohp_pose_projected(dims, si, trunk_lean_deg=-3.0 * si)
            frames.append(balance_about_ankle(lm, bar, dims, body_mass_kg, load))
        else:
            raise ValueError(exercise)
    names = frames[0][0].keys()
    lm_t = {k: np.stack([f[0][k] for f in frames]) for k in names}
    bar_t = np.stack([f[1] for f in frames])
    return lm_t, bar_t, t


def to_motion(pose_fn_out: tuple[dict[str, np.ndarray], np.ndarray] | None, exercise: str, height_m: float,
              body_mass_kg: float, load_kg: float, n_frames: int = 60, fps: float = 60.0,
              landmarks_t: dict[str, np.ndarray] | None = None, bar_t: np.ndarray | None = None,
              bar_position: str = "hands") -> MotionSequence:
    """정지 자세(포즈 1개 반복) 또는 시계열(landmarks_t, bar_t)을 MotionSequence 로."""
    if landmarks_t is None:
        lm, bar = pose_fn_out
        landmarks_t = {k: np.repeat(v[None, :], n_frames, axis=0) for k, v in lm.items()}
        bar_t = np.repeat(bar[None, :], n_frames, axis=0)
    n = len(bar_t)
    to3 = lambda a: np.hstack([a, np.zeros((len(a), 1))]) if a.shape[1] == 2 else a
    return MotionSequence(
        mode=AnalysisMode.VIDEO_2D, exercise=ExerciseId(exercise),
        subject=SubjectInfo(height_m=height_m, body_mass_kg=body_mass_kg),
        load=LoadInfo(external_mass_kg=load_kg, bar_position=bar_position),
        time_s=np.arange(n) / fps,
        landmarks_m={k: to3(v) for k, v in landmarks_t.items()},
        landmark_conf={k: np.ones(n) for k in landmarks_t},
        bar_position_m=to3(bar_t),
        quality=CaptureQuality(calibration_method="synthetic", fps=fps),
        source_meta={"synthetic": True},
    )
