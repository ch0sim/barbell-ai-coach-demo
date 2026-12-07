"""바벨 원판 검출 → 스케일(m/px) + 바벨 축 궤적 (DESIGN §5.4).

원판의 '세로 지름'은 카메라 yaw 와 무관하므로(원판 면이 시상면) 스케일 기준으로 쓰고,
가로/세로 비(타원률) ≈ cos(yaw) 는 촬영 각도의 독립 추정치로 쓴다.
1차: 바 예상 위치 주변 ROI 에서 어두운 덩어리 윤곽 → 타원 맞춤.  2차: Hough 원 검출.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from core.vision.video_io import iter_frames


@dataclass
class PlateTrack:
    center_px: np.ndarray        # (N,2) NaN = 미검출
    diameter_px: np.ndarray      # (N,) 세로 지름
    axis_ratio: np.ndarray       # (N,) 가로/세로
    detect_frac: float


def _detect_one(gray: np.ndarray, guess: np.ndarray, d_exp: float) -> tuple[np.ndarray, float, float] | None:
    h, w = gray.shape
    half = int(1.0 * d_exp)
    if not np.all(np.isfinite(guess)):
        return None
    x0, y0 = int(max(0, guess[0] - half)), int(max(0, guess[1] - half))
    x1, y1 = int(min(w, guess[0] + half)), int(min(h, guess[1] + half))
    roi = gray[y0:y1, x0:x1]
    if roi.size < 100:
        return None
    otsu, _ = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    thr = min(70.0, float(otsu))
    _, mask = cv2.threshold(roi, thr, 255, cv2.THRESH_BINARY_INV)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    best = None
    for c in cnts:
        if len(c) < 20:
            continue
        (cx, cy), (a1, a2), ang = cv2.fitEllipse(c)
        # 세로 지름 = 타원의 수직 방향 반지름 ×2
        th = np.radians(ang)
        ra, rb = a1 / 2, a2 / 2
        vert = 2 * np.sqrt((ra * np.sin(th)) ** 2 + (rb * np.cos(th)) ** 2)
        horz = 2 * np.sqrt((ra * np.cos(th)) ** 2 + (rb * np.sin(th)) ** 2)
        if not (0.6 * d_exp < vert < 1.5 * d_exp):
            continue
        dist = np.hypot(cx + x0 - guess[0], cy + y0 - guess[1])
        if best is None or dist < best[0]:
            best = (dist, np.array([cx + x0, cy + y0]), vert, horz / vert)
    if best is not None:
        return best[1], best[2], best[3]
    circles = cv2.HoughCircles(cv2.GaussianBlur(roi, (5, 5), 1.5), cv2.HOUGH_GRADIENT, dp=1.2, minDist=d_exp,
                               param1=100, param2=30, minRadius=int(0.3 * d_exp), maxRadius=int(0.75 * d_exp))
    if circles is not None:
        cx, cy, r = circles[0][0]
        return np.array([cx + x0, cy + y0]), 2 * float(r), 1.0
    return None


def track_plate(video_path: str, bar_guess_px: np.ndarray, expected_diameter_px: float,
                max_frames: int | None = None) -> PlateTrack:
    n = len(bar_guess_px)
    centers = np.full((n, 2), np.nan)
    diam = np.full(n, np.nan)
    ratio = np.full(n, np.nan)
    for i, _, frame in iter_frames(video_path, max_frames):
        if i >= n:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        guess = bar_guess_px[i] if np.all(np.isfinite(bar_guess_px[i])) else (centers[i - 1] if i else bar_guess_px[i])
        r = _detect_one(gray, guess, expected_diameter_px)
        if r is not None:
            centers[i], diam[i], ratio[i] = r
    # 이상치 제거: 지름 중앙값 ±15% 밖
    if np.isfinite(diam).any():
        med = np.nanmedian(diam)
        bad = np.abs(diam - med) > 0.15 * med
        centers[bad], diam[bad], ratio[bad] = np.nan, np.nan, np.nan
    frac = float(np.mean(np.isfinite(diam)))
    return PlateTrack(centers, diam, ratio, frac)
