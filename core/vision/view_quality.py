"""정측면(90°) 촬영 적합도 점수와 캘리브레이션 신뢰도 (DESIGN §5.3).

정측면이면 좌우 어깨·골반 키포인트가 이미지에서 겹친다. 카메라가 δ 만큼 돌아가면
좌우 간격 ≈ 너비 · sin δ  →  δ = arcsin( (간격/몸통길이) / (너비/몸통길이)_기준 ).
기준 너비비는 Drillis & Contini (어깨너비 0.259H, 골반너비 0.191H, 몸통 0.288H).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from core.biomechanics.calibration import load_json


@dataclass
class ViewQuality:
    yaw_deg: float
    score: float
    label: str
    foreshortening: float           # cos δ
    per_frame_yaw_deg: np.ndarray
    segment_length_cv: dict[str, float] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def _ref_ratios() -> tuple[float, float]:
    d = load_json("segment_lengths.json")
    trunk = d["derived"]["trunk_hip_to_shoulder"]
    return d["lengths"]["shoulder_width"] / trunk, d["lengths"]["hip_width"] / trunk


def side_view_quality(kp: dict[str, np.ndarray], min_vis: float = 0.3) -> ViewQuality:
    """kp: name → (N,3) 픽셀 좌표 + visibility (pose_backends.RawPose.keypoints)."""
    r_sh_ref, r_hip_ref = _ref_ratios()
    ls, rs, lh, rh = (kp[k][:, :2] for k in ("left_shoulder", "right_shoulder", "left_hip", "right_hip"))
    vis = np.minimum.reduce([kp[k][:, 2] for k in ("left_shoulder", "right_shoulder", "left_hip", "right_hip")])
    trunk = np.linalg.norm(0.5 * (ls + rs) - 0.5 * (lh + rh), axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        q_sh = np.linalg.norm(ls - rs, axis=1) / trunk / r_sh_ref
        q_hip = np.linalg.norm(lh - rh, axis=1) / trunk / r_hip_ref
    q = 0.5 * (q_sh + q_hip)
    ok = (vis >= min_vis) & np.isfinite(q)
    per_frame = np.degrees(np.arcsin(np.clip(q, 0.0, 1.0)))
    per_frame[~ok] = np.nan
    yaw = float(np.nanmedian(per_frame)) if ok.any() else float("nan")
    score = float(100.0 * np.clip(1.0 - yaw / 45.0, 0.0, 1.0)) if np.isfinite(yaw) else 0.0
    if not np.isfinite(yaw):
        label = "판정 불가"
    elif yaw < 10:
        label = "양호"
    elif yaw < 20:
        label = "주의"
    else:
        label = "부적합"
    warns = []
    if label == "주의":
        warns.append(f"정측면에서 약 {yaw:.0f}° 벗어남: 수평 거리(모멘트 암)가 최대 약 {100 * (1 - np.cos(np.radians(yaw))):.1f}% 과소평가될 수 있습니다.")
    elif label == "부적합":
        warns.append(f"정측면에서 약 {yaw:.0f}° 벗어남: 2D 시상면 가정이 크게 어긋납니다. 정측면 90°에서 재촬영을 권장합니다.")
    return ViewQuality(yaw, score, label, float(np.cos(np.radians(yaw))) if np.isfinite(yaw) else float("nan"),
                       per_frame, warnings=warns)


def segment_length_cv(points: dict[str, np.ndarray], pairs: dict[str, tuple[str, str]]) -> dict[str, float]:
    """분절 길이 변동계수 (정측면 강체면 ≈ 0). points: name → (N,2)."""
    out = {}
    for seg, (a, b) in pairs.items():
        if a in points and b in points:
            L = np.linalg.norm(points[b] - points[a], axis=1)
            L = L[np.isfinite(L)]
            if L.size > 2 and np.mean(L) > 0:
                out[seg] = float(np.std(L) / np.mean(L))
    return out


def calibration_confidence(method: str, plate_detect_frac: float, plate_cv: float, scale_mismatch: float,
                           mean_vis: float) -> float:
    """0~1 신뢰도 (표시용 점수, 물리량 아님).
    원판: 검출 비율 × (1 − min(1, CV/0.1)) , 신장: 평균 키포인트 신뢰도 × 0.8 (개인 체형 편차 반영),
    둘 다 있으면 불일치율이 20% 에 가까울수록 감점."""
    if method.startswith("plate"):
        c = plate_detect_frac * (1.0 - min(1.0, plate_cv / 0.1))
    else:
        c = 0.8 * mean_vis
    if method == "plate+height" and np.isfinite(scale_mismatch):
        c *= 1.0 - min(1.0, scale_mismatch / 0.2)
    return float(np.clip(c, 0.0, 1.0))
