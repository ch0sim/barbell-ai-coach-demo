"""2D 기구학: 분절각, 해부학 관절각, 각속도 (DESIGN §3.3).

모든 입력은 우측면 정규화 좌표 (N,2) [m]. 분절각 φ 는 근위→원위 벡터의 X축 기준 CCW 각.
"""

from __future__ import annotations

import numpy as np

from core.biomechanics.chains import SEGMENT_ENDPOINTS
from core.biomechanics.filters import derivative


def wrap_deg(a: np.ndarray) -> np.ndarray:
    return (np.asarray(a, dtype=float) + 180.0) % 360.0 - 180.0


def segment_angle_rad(lm: dict[str, np.ndarray], segment: str) -> np.ndarray:
    a, b = SEGMENT_ENDPOINTS[segment]
    v = lm[b][:, :2] - lm[a][:, :2]
    return np.unwrap(np.arctan2(v[:, 1], v[:, 0]))


def segment_angles_rad(lm: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    out = {}
    for seg, (a, b) in SEGMENT_ENDPOINTS.items():
        if a in lm and b in lm:
            out[seg] = segment_angle_rad(lm, seg)
    return out


def anatomical_angles_deg(phi: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """해부학 관절각 (deg).

    ankle    배측굴곡 = φ_foot − φ_shank − 90
    knee     굴곡     = φ_thigh − φ_shank
    hip      굴곡     = φ_thigh − φ_trunkline + 180
    l5s1     굴곡     = φ_pelvis − φ_trunk  (2D 에서 L5/S1 이 몸통선 위에 있으면 0 — 요추 굴곡 관측 불가)
    shoulder 굴곡     = φ_upperarm − φ_trunk + 180
    elbow    굴곡     = φ_forearm − φ_upperarm
    trunk_lean 상체 전경각 = 90 − φ_trunkline (수직 기준 전방 +)
    """
    d = {k: np.degrees(v) for k, v in phi.items()}
    out: dict[str, np.ndarray] = {}
    if "foot" in d and "shank" in d:
        out["ankle"] = wrap_deg(d["foot"] - d["shank"] - 90.0)
    if "thigh" in d and "shank" in d:
        out["knee"] = wrap_deg(d["thigh"] - d["shank"])
    if "thigh" in d and "trunk_line" in d:
        out["hip"] = wrap_deg(d["thigh"] - d["trunk_line"] + 180.0)
    if "pelvis" in d and "trunk" in d:
        out["l5s1"] = wrap_deg(d["pelvis"] - d["trunk"])
    if "upper_arm" in d and "trunk" in d:
        out["shoulder"] = wrap_deg(d["upper_arm"] - d["trunk"] + 180.0)
    if "forearm" in d and "upper_arm" in d:
        out["elbow"] = wrap_deg(d["forearm"] - d["upper_arm"])
    if "trunk_line" in d:
        out["trunk_lean"] = wrap_deg(90.0 - d["trunk_line"])
    return out


def angular_velocity(phi_rad: np.ndarray, dt: float) -> np.ndarray:
    return derivative(np.unwrap(phi_rad), dt)


def angle_rate_deg(angle_deg: np.ndarray, dt: float) -> np.ndarray:
    """해부학 관절각의 시간미분 [rad/s] (wrap 경계 보정 포함)."""
    return derivative(np.unwrap(np.radians(angle_deg)), dt)
