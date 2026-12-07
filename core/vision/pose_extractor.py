"""포즈 키포인트(픽셀) → MotionSequence (우측면 정규화 좌표, m) (DESIGN §5).

순서: 결측 처리 → 근측 사지 선택 → 우측면 정규화 부호 f → 스케일(분절 길이 / 원판) → 원점 → 바 궤적 → 품질.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from core.biomechanics.calibration import Anthropometry, combine_scales, load_json
from core.schemas import (AccuracyTier, AnalysisMode, CaptureQuality, ExerciseId, LoadInfo, MotionSequence,
                          SubjectInfo)
from core.vision.plate_detector import track_plate
from core.vision.pose_backends import RawPose
from core.vision.video_io import resample_uniform
from core.vision.view_quality import calibration_confidence, segment_length_cv, side_view_quality

INTERNAL = {"ear": "ear", "shoulder": "shoulder", "elbow": "elbow", "wrist": "wrist", "knuckle": "index",
            "hip": "hip", "knee": "knee", "ankle": "ankle", "heel": "heel", "toe": "foot_index"}
LIMB_PAIRS = {"shank": ("knee", "ankle"), "thigh": ("hip", "knee"), "trunk_hip_to_shoulder": ("hip", "shoulder"),
              "upper_arm": ("shoulder", "elbow"), "forearm": ("elbow", "wrist")}


@dataclass
class PixelTransform:
    scale_m_per_px: float
    u0: float
    v0: float
    facing: float          # f = ±1

    def to_world(self, uv: np.ndarray) -> np.ndarray:
        return np.stack([self.facing * self.scale_m_per_px * (uv[..., 0] - self.u0),
                         self.scale_m_per_px * (self.v0 - uv[..., 1])], axis=-1)

    def to_px(self, xy: np.ndarray) -> np.ndarray:
        return np.stack([self.u0 + self.facing * xy[..., 0] / self.scale_m_per_px,
                         self.v0 - xy[..., 1] / self.scale_m_per_px], axis=-1)

    def as_dict(self) -> dict:
        return {"scale_m_per_px": self.scale_m_per_px, "u0": self.u0, "v0": self.v0, "facing": self.facing}


def _fill_gaps(a: np.ndarray, valid: np.ndarray, t: np.ndarray, max_gap_s: float = 0.5) -> tuple[np.ndarray, int]:
    """짧은 결측 구간 선형 보간. 반환: (배열, 남은 결측 프레임 수)."""
    out = a.copy()
    if valid.sum() < 2:
        return out, int((~valid).sum())
    idx = np.where(valid)[0]
    for j in range(a.shape[1]):
        out[:, j] = np.interp(t, t[idx], a[idx, j])
    # 긴 결측은 NaN 유지
    long_missing = 0
    i = 0
    n = len(t)
    while i < n:
        if not valid[i]:
            k = i
            while k < n and not valid[k]:
                k += 1
            if t[min(k, n - 1)] - t[i] > max_gap_s and 0 < i and k < n:
                out[i:k] = np.nan
                long_missing += k - i
            i = k
        else:
            i += 1
    return out, long_missing


def choose_near_side(kp: dict[str, np.ndarray]) -> str:
    names = list(INTERNAL.values())
    vr = np.nanmean([np.nanmean(kp[f"right_{n}"][:, 2]) for n in names])
    vl = np.nanmean([np.nanmean(kp[f"left_{n}"][:, 2]) for n in names])
    return "right" if vr >= vl else "left"


def facing_sign(pts: dict[str, np.ndarray]) -> float:
    """우측면 정규화 부호 f (DESIGN §3.1). 이미지 좌표를 y-위로 바꿔 a(전방)×s(상방) 의 z 부호."""
    a = pts["nose"] - pts["ear"]
    s = pts["shoulder"] - pts["hip"]
    a = np.stack([a[:, 0], -a[:, 1]], axis=1)
    s = np.stack([s[:, 0], -s[:, 1]], axis=1)
    z = a[:, 0] * s[:, 1] - a[:, 1] * s[:, 0]
    z = z[np.isfinite(z)]
    return 1.0 if (z.size == 0 or np.median(z) >= 0) else -1.0


def extract_motion(raw: RawPose, exercise: str, height_m: float, body_mass_kg: float, load_kg: float,
                   bar_position: str = "hands", plate_diameter_m: float = 0.45, video_path: str | None = None,
                   use_plate: bool = True, min_vis: float = 0.5, target_fps: float | None = None
                   ) -> tuple[MotionSequence, PixelTransform, dict]:
    anthro = Anthropometry(height_m, body_mass_kg)
    t = np.asarray(raw.t, float)
    kp = raw.keypoints
    warnings: list[str] = []

    vq = side_view_quality(kp)
    warnings += vq.warnings
    side = choose_near_side(kp)

    # 근측 랜드마크 + 결측 처리
    pts: dict[str, np.ndarray] = {}
    conf: dict[str, np.ndarray] = {}
    missing_total = 0
    for internal, mp in INTERNAL.items():
        a = kp[f"{side}_{mp}"]
        valid = (a[:, 2] >= min_vis) & np.all(np.isfinite(a[:, :2]), axis=1)
        filled, miss = _fill_gaps(a[:, :2], valid, t)
        missing_total += miss
        pts[internal] = filled
        conf[internal] = a[:, 2]
    nose = kp["nose"]
    pts["nose"], _ = _fill_gaps(nose[:, :2], nose[:, 2] >= min_vis, t)
    if missing_total:
        warnings.append(f"키포인트 장기 결측 {missing_total} 프레임-랜드마크: 해당 구간 계산 신뢰도가 낮습니다.")
    mean_vis = float(np.nanmean([np.nanmean(c) for c in conf.values()]))

    f = facing_sign(pts)

    # 스케일 1: 분절 길이 (측면에서 강체 분절의 픽셀 길이는 자세와 무관)
    seg_scales = []
    for seg, (a, b) in LIMB_PAIRS.items():
        L = np.linalg.norm(pts[b] - pts[a], axis=1)
        L = L[np.isfinite(L) & (L > 1)]
        if L.size:
            seg_scales.append(anthro.expected_length(seg) / float(np.median(L)))
    s_height = float(np.median(seg_scales)) if seg_scales else None
    seg_cv = segment_length_cv(pts, {k: v for k, v in LIMB_PAIRS.items() if k != "trunk_hip_to_shoulder"})

    # 바 위치 추정 (원판 못 찾을 때 + 원판 검색 ROI 중심)
    if exercise == "squat":
        offs = load_json("exercises/squat.json")["bar_offset_from_shoulder_m"][bar_position if bar_position in ("high_bar", "low_bar") else "high_bar"]
        ax = pts["shoulder"] - pts["hip"]
        ax = ax / np.maximum(np.linalg.norm(ax, axis=1, keepdims=True), 1e-9)          # 몸통 상방 (이미지 좌표)
        # 이미지 좌표(v 아래 +)에서 몸통 전방 = 상방을 90° 회전, 방향은 f 로 결정
        fwd = np.stack([-f * ax[:, 1], f * ax[:, 0]], axis=1)
        bar_guess = pts["shoulder"] + (offs[0] * fwd + offs[1] * ax) / (s_height or 1.0)
    else:
        # 손바닥: 손목→검지 MCP(BlazePose 'index') 의 70% 지점 (근사)
        bar_guess = pts["wrist"] + 0.7 * (pts["knuckle"] - pts["wrist"])

    plate = None
    s_plate = None
    if use_plate and video_path and s_height:
        plate = track_plate(video_path, bar_guess, plate_diameter_m / s_height, max_frames=len(t))
        if plate.detect_frac >= 0.3:
            s_plate = plate_diameter_m / float(np.nanmedian(plate.diameter_px))
        else:
            warnings.append("원판을 충분히 검출하지 못해 신장 기반 스케일과 관절 기반 바 위치 추정을 사용합니다.")
    scale, method, mismatch = combine_scales(s_plate, s_height)
    if method == "plate+height" and mismatch > 0.20:
        warnings.append(
            f"원판 스케일과 신장 스케일이 {100 * mismatch:.0f}% 달라(원판 오검출 또는 비표준 지름) "
            "신장 기반 스케일과 관절 기반 바 위치 추정을 사용합니다."
        )
        s_plate = None
        scale, method, mismatch = s_height, "height", float("nan")
    elif method == "plate+height" and mismatch > 0.1:
        warnings.append(f"원판 스케일과 신장 스케일이 {100 * mismatch:.0f}% 다릅니다(원판 지름 입력값·검출 확인 필요).")
    cv_plate = float(np.nanstd(plate.diameter_px) / np.nanmedian(plate.diameter_px)) if (plate and s_plate) else 1.0
    if s_plate is not None and s_height is not None and (not np.isfinite(cv_plate) or cv_plate > 0.15):
        warnings.append(
            "원판 검출 크기가 프레임마다 크게 흔들려(배경 원판·가림 등) "
            "신장 기반 스케일과 관절 기반 바 위치 추정을 사용합니다."
        )
        s_plate = None
        scale, method, mismatch, cv_plate = s_height, "height", float("nan"), 1.0
    cal_conf = calibration_confidence(method, plate.detect_frac if plate else 0.0, cv_plate, mismatch, mean_vis)

    if plate is not None and s_plate is not None:
        bar_px, _ = _fill_gaps(plate.center_px, np.isfinite(plate.center_px[:, 0]), t, max_gap_s=1.0)
        bar_px = np.where(np.isfinite(bar_px), bar_px, bar_guess)
        if np.isfinite(plate.axis_ratio).any():
            yaw_plate = float(np.degrees(np.arccos(np.clip(np.nanmedian(plate.axis_ratio), 0, 1))))
        else:
            yaw_plate = float("nan")
    else:
        bar_px, yaw_plate = bar_guess, float("nan")

    # 원점: 초반 1초 발 중앙(뒤꿈치·발끝 중점), 지면 = 뒤꿈치/발끝 중 낮은 쪽
    # 발이 화면 밖으로 잘린 상체 영상(벤치/OHP 등)에서는 발목 → 골반 → 어깨 순으로 안전 대체
    n0 = max(1, int(min(len(t), 1.0 * raw.fps)))
    mid = 0.5 * (pts["heel"][:n0] + pts["toe"][:n0])
    u0 = float(np.nanmedian(mid[:, 0])) if np.isfinite(mid[:, 0]).any() else float("nan")
    foot_y = np.maximum(pts["heel"][:n0, 1], pts["toe"][:n0, 1])
    v0 = float(np.nanmax(foot_y)) if np.isfinite(foot_y).any() else float("nan")
    if not (np.isfinite(u0) and np.isfinite(v0)):
        for fb in ("ankle", "hip", "shoulder"):
            arr = pts[fb]
            if np.isfinite(arr[:, 0]).any() and np.isfinite(arr[:, 1]).any():
                if not np.isfinite(u0):
                    u0 = float(np.nanmedian(arr[:, 0]))
                if not np.isfinite(v0):
                    v0 = float(np.nanmax(arr[:, 1]))
                break
        if not np.isfinite(u0):
            u0 = 0.5 * float(raw.width)
        if not np.isfinite(v0):
            v0 = float(raw.height)
        warnings.append("발 키포인트가 화면에 충분히 보이지 않아 기준 원점을 몸통/화면 기준으로 근사했습니다.")
    tf = PixelTransform(scale, u0, v0, f)

    world = {k: tf.to_world(v) for k, v in pts.items() if k != "nose"}
    bar_w = tf.to_world(bar_px)

    # 등간격 리샘플
    fps = target_fps or raw.fps
    dt = np.diff(t)
    if np.ptp(dt) > 1e-3 * np.mean(dt) or target_fps:
        names = list(world)
        stack = np.stack([world[k] for k in names] + [bar_w], axis=1)
        t_u, stack_u = resample_uniform(t, stack, fps)
        world = {k: stack_u[:, i] for i, k in enumerate(names)}
        bar_w = stack_u[:, -1]
        conf = {k: np.interp(t_u, t - t[0], v) for k, v in conf.items()}
        t = t_u
    else:
        t = t - t[0]

    # 남은 NaN (긴 결측) 은 가장 가까운 유효값으로 (경고는 위에서 남김)
    for k, v in list(world.items()) + [("_bar", bar_w)]:
        for j in range(2):
            col = v[:, j]
            ok = np.isfinite(col)
            if ok.any() and not ok.all():
                col[~ok] = np.interp(np.where(~ok)[0], np.where(ok)[0], col[ok])

    tier = AccuracyTier.C if (vq.score >= 75 and cal_conf >= 0.7) else AccuracyTier.D
    quality = CaptureQuality(
        side_view_score=vq.score, yaw_deviation_deg=vq.yaw_deg, calibration_method=method,
        calibration_confidence=cal_conf, scale_m_per_px=scale, segment_length_cv=seg_cv,
        mean_keypoint_confidence=mean_vis, fps=float(fps), warnings=warnings, accuracy_tier=tier,
    )
    to3 = lambda a: np.hstack([a, np.zeros((len(a), 1))])
    motion = MotionSequence(
        mode=AnalysisMode.VIDEO_2D, exercise=ExerciseId(exercise),
        subject=SubjectInfo(height_m=height_m, body_mass_kg=body_mass_kg),
        load=LoadInfo(external_mass_kg=load_kg, bar_position=bar_position, plate_diameter_m=plate_diameter_m),
        time_s=t, landmarks_m={k: to3(v) for k, v in world.items()}, landmark_conf=conf, bar_position_m=to3(bar_w),
        quality=quality,
        source_meta={"backend": raw.backend, "near_side": side, "transform": tf.as_dict(), "view_label": vq.label,
                     "yaw_from_plate_deg": yaw_plate, "segment_scale_spread": float(np.ptp(seg_scales) / np.median(seg_scales)) if seg_scales else None,
                     "scale_mismatch": mismatch, "video_size": [raw.width, raw.height], "source_fps": raw.fps},
    )
    info = {"view": vq, "plate": plate, "transform": tf, "bar_px": bar_px}
    return motion, tf, info
