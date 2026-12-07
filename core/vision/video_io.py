"""영상 읽기: 프레임 + 타임스탬프 (가변 FPS 대응)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np


@dataclass
class VideoInfo:
    path: str
    fps: float
    width: int
    height: int
    n_frames: int


def probe(path: str | Path) -> VideoInfo:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"영상을 열 수 없습니다: {path}")
    info = VideoInfo(str(path), float(cap.get(cv2.CAP_PROP_FPS) or 30.0), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                     int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    cap.release()
    return info


def iter_frames(path: str | Path, max_frames: int | None = None) -> Iterator[tuple[int, float, np.ndarray]]:
    """(프레임 번호, 시간[s], BGR 이미지)."""
    cap = cv2.VideoCapture(str(path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    i = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            t = t_ms / 1000.0 if t_ms and t_ms > 0 else i / fps
            yield i, t, frame
            i += 1
            if max_frames and i >= max_frames:
                break
    finally:
        cap.release()


def resample_uniform(t: np.ndarray, values: np.ndarray, fps: float) -> tuple[np.ndarray, np.ndarray]:
    """비균일 시간 → 등간격. values (N, ...) 은 시간 축 0, NaN 은 선형 보간 전에 채운다."""
    t = np.asarray(t, float)
    t_new = np.arange(t[0], t[-1] + 1e-9, 1.0 / fps)
    v = np.asarray(values, float).reshape(len(t), -1)
    out = np.empty((len(t_new), v.shape[1]))
    for j in range(v.shape[1]):
        col = v[:, j]
        ok = np.isfinite(col)
        out[:, j] = np.interp(t_new, t[ok], col[ok]) if ok.sum() >= 2 else np.nan
    return t_new - t_new[0], out.reshape((len(t_new),) + np.asarray(values).shape[1:])
