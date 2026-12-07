"""저역통과 필터와 수치 미분 (DESIGN §5.5)."""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, filtfilt, savgol_filter


DEFAULT_CUTOFF_HZ = 4.0
"""근력 운동 영상 기본 차단 주파수. 합성 영상 검증(2026-11-29): 6 Hz 에서는 원판 중심 0.4 px 흔들림이
바벨 수평 가속도 노이즈로 증폭돼 발목 모멘트 피크가 14~18% 틀어졌고, 4 Hz 에서 주요 관절 모두 2% 이내.
Winter 잔차분석 자동 선택은 노이즈가 있으면 1 Hz 부근을 골라 동역학을 왜곡해 채택하지 않음."""


def butter_lowpass(x: np.ndarray, fs: float, fc: float = DEFAULT_CUTOFF_HZ, order: int = 4, axis: int = 0) -> np.ndarray:
    """Zero-lag Butterworth 저역통과 (filtfilt). 샘플 수가 부족하면 원본 반환.

    filtfilt 는 필터를 두 번 통과시키므로 실효 차수는 2*order 이다.
    """
    x = np.asarray(x, dtype=float)
    if fc <= 0 or fc >= fs / 2:
        return x.copy()
    b, a = butter(order, fc / (fs / 2.0), btype="low")
    padlen = 3 * max(len(a), len(b))
    if x.shape[axis] <= padlen:
        return x.copy()
    return filtfilt(b, a, x, axis=axis, padtype="odd", padlen=min(padlen * 3, x.shape[axis] - 1))


def savgol(x: np.ndarray, fs: float, window_s: float = 0.25, polyorder: int = 3, deriv: int = 0, axis: int = 0) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    win = max(polyorder + 2, int(round(window_s * fs)) | 1)
    if win % 2 == 0:
        win += 1
    if x.shape[axis] < win:
        return x.copy() if deriv == 0 else np.gradient(x, 1.0 / fs, axis=axis)
    return savgol_filter(x, win, polyorder, deriv=deriv, delta=1.0 / fs, axis=axis, mode="interp")


def derivative(x: np.ndarray, dt: float, axis: int = 0) -> np.ndarray:
    """2차 정확도 중앙차분 (양 끝은 2차 단측차분)."""
    return np.gradient(np.asarray(x, dtype=float), dt, axis=axis, edge_order=2)


def smooth_and_differentiate(x: np.ndarray, dt: float, method: str = "butterworth", fc: float = DEFAULT_CUTOFF_HZ,
                             sg_window_s: float = 0.25) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(위치, 속도, 가속도) 반환. axis=0 이 시간."""
    fs = 1.0 / dt
    if method == "none":
        p = np.asarray(x, dtype=float)
    elif method == "savgol":
        p = savgol(x, fs, sg_window_s)
        v = savgol(x, fs, sg_window_s, deriv=1)
        a = savgol(x, fs, sg_window_s, deriv=2)
        return p, v, a
    else:
        p = butter_lowpass(x, fs, fc)
    v = derivative(p, dt)
    a = derivative(v, dt)
    return p, v, a


def unwrap_angle(theta_rad: np.ndarray) -> np.ndarray:
    return np.unwrap(np.asarray(theta_rad, dtype=float), axis=0)
