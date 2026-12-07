"""What-if 민감도: 핵심 프레임 자세에서 상체 전경각을 ±Δ 바꿔 같은 솔버로 정적 재계산 (DESIGN §9.2).

가상 자세 만들기 (우측면 정규화 좌표):
1) 고관절 위 점들(어깨·귀·팔·바)을 고관절 중심으로 회전 (전경각 +Δ = 시계방향)
2) 바의 수평 위치가 원래대로 오도록 고관절을 수평 이동하고, 발목 고정 2링크 IK 로 무릎 재배치
3) 데드리프트·OHP 처럼 바가 손에 있으면 팔은 어깨를 따라 평행 이동
"""

from __future__ import annotations

import numpy as np

from core.schemas import AnalysisMode, CaptureQuality, ExerciseId, LoadInfo, MotionSequence, SubjectInfo

UPPER = ("shoulder", "ear", "elbow", "wrist", "knuckle")


def _rot(p: np.ndarray, c: np.ndarray, ang: float) -> np.ndarray:
    ca, sa = np.cos(ang), np.sin(ang)
    d = p - c
    return c + np.array([ca * d[0] - sa * d[1], sa * d[0] + ca * d[1]])


def _ik_knee(ankle: np.ndarray, hip: np.ndarray, l_shank: float, l_thigh: float) -> np.ndarray | None:
    d = hip - ankle
    dist = np.linalg.norm(d)
    if dist >= l_shank + l_thigh or dist <= abs(l_shank - l_thigh):
        return None
    a = (l_shank ** 2 - l_thigh ** 2 + dist ** 2) / (2 * dist)
    h = np.sqrt(max(l_shank ** 2 - a ** 2, 0.0))
    u = d / dist
    perp = np.array([-u[1], u[0]])
    k1, k2 = ankle + a * u + h * perp, ankle + a * u - h * perp
    return k1 if k1[0] > k2[0] else k2          # 무릎은 앞(+x)


def perturb_trunk(lm: dict[str, np.ndarray], bar: np.ndarray, delta_deg: float, bar_in_hands: bool
                  ) -> tuple[dict[str, np.ndarray], np.ndarray] | None:
    hip = lm["hip"]
    ang = -np.radians(delta_deg)
    new = {k: v.copy() for k, v in lm.items()}
    if bar_in_hands:
        sh_new = _rot(lm["shoulder"], hip, ang)
        shift = sh_new - lm["shoulder"]
        new["shoulder"], new["ear"] = sh_new, _rot(lm["ear"], hip, ang)
        for k in ("elbow", "wrist", "knuckle"):
            new[k] = lm[k] + shift
        bar_new = bar + shift
    else:
        for k in UPPER:
            new[k] = _rot(lm[k], hip, ang)
        bar_new = _rot(bar, hip, ang)
    dx = bar[0] - bar_new[0]
    hip_new = hip + np.array([dx, 0.0])
    knee = _ik_knee(lm["ankle"], hip_new, np.linalg.norm(lm["knee"] - lm["ankle"]), np.linalg.norm(lm["hip"] - lm["knee"]))
    if knee is None:
        return None
    new["knee"], new["hip"] = knee, hip_new
    for k in UPPER:
        new[k] = new[k] + np.array([dx, 0.0])
    return new, bar_new + np.array([dx, 0.0])


def static_motion(lm: dict[str, np.ndarray], bar: np.ndarray, base: MotionSequence, n: int = 12) -> MotionSequence:
    fps = 1.0 / base.dt
    to3 = lambda a: np.hstack([np.repeat(a[None, :2], n, axis=0), np.zeros((n, 1))])
    keep = {k: v for k, v in lm.items() if k != "l5s1"}
    return MotionSequence(
        mode=AnalysisMode.VIDEO_2D, exercise=ExerciseId(base.exercise), subject=base.subject, load=base.load,
        time_s=np.arange(n) / fps, landmarks_m={k: to3(v) for k, v in keep.items()},
        bar_position_m=to3(bar), quality=CaptureQuality(calibration_method="synthetic", fps=fps),
        source_meta={"what_if": True},
    )


def trunk_lean_what_if(motion: MotionSequence, lm_f: dict[str, np.ndarray], bar_f: np.ndarray, frame: int,
                       target_groups: list[str], delta_deg: float = 5.0) -> dict | None:
    """frame 자세에서 상체 전경각 +Δ 의 효과 (정적 근사). 반환 값은 모두 솔버 계산값."""
    from core.pipeline import AnalysisOptions, analyze

    lm0 = {k: v[frame, :2] for k, v in lm_f.items()}
    bar0 = bar_f[frame, :2]
    pert = perturb_trunk(lm0, bar0, delta_deg, bar_in_hands=str(motion.exercise) != "squat")
    if pert is None:
        return None
    opts = AnalysisOptions(filter_method="none")
    r0 = analyze(static_motion(lm0, bar0, motion), opts)
    r1 = analyze(static_motion(*pert, motion), opts)
    mid = 6

    def grab(r):
        d = r.distribution("torque_impulse", "set").by_group_pct
        out = {"erectors_pct": d.get("erectors", 0.0), "target_pct": sum(d.get(g, 0.0) for g in target_groups)}
        if any(j.joint == "l5s1" for j in r.joints):
            j = r.joint("l5s1")
            out.update(l5s1_moment_nm=float(j.net_moment_nm[mid]), l5s1_shear_n=float(j.contact_shear_n[mid]),
                       l5s1_compression_n=float(j.contact_compression_n[mid]))
        for jn in ("hip", "knee"):
            if any(j.joint == jn for j in r.joints):
                out[f"{jn}_moment_nm"] = float(r.joint(jn).net_moment_nm[mid])
        return out

    a, b = grab(r0), grab(r1)
    return {"delta_deg": delta_deg, "frame": frame, "baseline": a, "perturbed": b,
            "change": {k: b[k] - a[k] for k in a if k in b}}
