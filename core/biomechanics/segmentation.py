"""반복(Rep) 자동 분할과 페이즈 라벨 (DESIGN §5.6).

- first_phase="eccentric" (스쿼트·벤치): 위 → 최저점 → 위. 최저점 = 신호의 극소.
- first_phase="concentric" (데드리프트·OHP): 아래 → 최고점 → 아래. 최고점 = 신호의 극대.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks

from core.schemas import Phase, RepSegment


def segment_reps(signal: np.ndarray, dt: float, first_phase: str = "eccentric", min_prominence_frac: float = 0.3,
                 min_distance_s: float = 0.6, still_velocity: float = 0.05) -> list[RepSegment]:
    """signal: 바벨(또는 대체) 수직 위치 [m]."""
    y = np.asarray(signal, dtype=float)
    n = len(y)
    if n < 3:
        return []
    rom = float(np.nanmax(y) - np.nanmin(y))
    if rom < 1e-3:
        return []
    s = -y if first_phase == "eccentric" else y          # 극점(최저점/최고점)을 피크로
    peaks, _ = find_peaks(s, prominence=min_prominence_frac * rom, distance=max(1, int(min_distance_s / dt)))
    if len(peaks) == 0:
        return []
    # 경계 = 인접 극점 사이 구간에서 반대 극값 (시작·끝은 신호 양 끝)
    bounds = [int(np.argmin(s[: peaks[0] + 1]))]
    for a, b in zip(peaks[:-1], peaks[1:]):
        bounds.append(int(a + np.argmin(s[a: b + 1])))
    bounds.append(int(peaks[-1] + np.argmin(s[peaks[-1]:])))

    v = np.gradient(y, dt)
    reps: list[RepSegment] = []
    for k, p in enumerate(peaks):
        st, en = bounds[k], bounds[k + 1]
        # 극점 주변 정지 구간 (|v| < still_velocity)
        lo = p
        while lo > st and abs(v[lo - 1]) < still_velocity:
            lo -= 1
        hi = p
        while hi < en and abs(v[hi + 1]) < still_velocity:
            hi += 1
        if first_phase == "eccentric":
            phases = [Phase(name="eccentric", start_idx=st, end_idx=lo),
                      Phase(name="bottom", start_idx=lo, end_idx=hi),
                      Phase(name="concentric", start_idx=hi, end_idx=en)]
        else:
            phases = [Phase(name="concentric", start_idx=st, end_idx=lo),
                      Phase(name="lockout", start_idx=lo, end_idx=hi),
                      Phase(name="eccentric", start_idx=hi, end_idx=en)]
        reps.append(RepSegment(index=k + 1, start_idx=st, bottom_idx=int(p), end_idx=en, phases=phases))
    return reps
