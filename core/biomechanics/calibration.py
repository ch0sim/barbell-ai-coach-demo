"""인체측정 모델과 캘리브레이션 (DESIGN §5.4, §6.1).

- Winter(2009) Table 4.1 분절 질량비·COM 위치비·회전반경비
- Drillis & Contini 신장비 (Winter Fig 4.1)
- 픽셀 → 미터 스케일 (원판 지름 / 신장)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parents[2] / "data"


@lru_cache(maxsize=None)
def _load_json_cached(name: str, mtime_ns: int) -> dict:
    with open(DATA_DIR / name, encoding="utf-8") as f:
        return json.load(f)


def load_json(name: str) -> dict:
    """data/ JSON 로드. 파일 수정 시각을 캐시 키에 넣어 실행 중 서버에서도 수정 내용이 반영되게 한다."""
    return _load_json_cached(name, (DATA_DIR / name).stat().st_mtime_ns)


@dataclass(frozen=True)
class SegmentParams:
    name: str
    mass_frac: float
    com_frac: float
    rog_frac: float | None
    proximal: str
    distal: str


class Anthropometry:
    """피험자 한 명의 분절 질량·COM·관성 계산기."""

    def __init__(self, height_m: float, body_mass_kg: float):
        if height_m <= 0 or body_mass_kg <= 0:
            raise ValueError("키와 체중은 양수여야 합니다")
        self.height_m = float(height_m)
        self.body_mass_kg = float(body_mass_kg)
        winter = load_json("anthropometry_winter.json")["segments"]
        self.segments = {k: SegmentParams(k, v["mass_frac"], v["com_frac"], v["rog_frac"], v["proximal"], v["distal"])
                         for k, v in winter.items()}
        self._lengths = load_json("segment_lengths.json")

    # ---- 질량·COM·관성
    def mass(self, segment: str) -> float:
        return self.segments[segment].mass_frac * self.body_mass_kg

    def com(self, segment: str, proximal_xyz: np.ndarray, distal_xyz: np.ndarray) -> np.ndarray:
        """근위·원위 끝점 좌표 (N,d) → COM 좌표 (N,d)."""
        c = self.segments[segment].com_frac
        return proximal_xyz + c * (distal_xyz - proximal_xyz)

    def inertia_about_com(self, segment: str, length_m: np.ndarray | float) -> np.ndarray | float:
        """I = m (rho L)^2 . 회전반경이 표에 없으면 0 (질점 근사)."""
        rho = self.segments[segment].rog_frac
        if rho is None:
            return np.zeros_like(np.asarray(length_m, dtype=float))
        return self.mass(segment) * (rho * np.asarray(length_m, dtype=float)) ** 2

    # ---- 길이
    def expected_length(self, name: str) -> float:
        d = self._lengths
        if name in d["lengths"]:
            return d["lengths"][name] * self.height_m
        if name in d["derived"] and not name.startswith("_"):
            return d["derived"][name] * self.height_m
        raise KeyError(name)

    def expected_height(self, landmark: str) -> float:
        return self._lengths["heights"][landmark] * self.height_m

    @property
    def l5s1_params(self) -> dict:
        return self._lengths["l5s1_location"]


# --------------------------------------------------------------------------- L5/S1 위치
def estimate_l5s1(hip: np.ndarray, shoulder: np.ndarray, fraction: float, posterior_offset_m: float = 0.0,
                  anterior_dir: np.ndarray | None = None) -> np.ndarray:
    """고관절-어깨 선 위 fraction 위치 + 후방 오프셋 (DESIGN §7.2, data/segment_lengths.json).

    anterior_dir: (N,d) 해부학적 전방 단위벡터. 2D 우측면 정규화 좌표에서는 몸통축을 -90° 회전한 방향.
    """
    p = hip + fraction * (shoulder - hip)
    if posterior_offset_m:
        if anterior_dir is None:
            axis = shoulder - hip
            axis = axis / np.linalg.norm(axis, axis=-1, keepdims=True)
            if axis.shape[-1] == 2:
                anterior_dir = np.stack([axis[..., 1], -axis[..., 0]], axis=-1)  # R(-90°)
            else:
                raise ValueError("3D 에서는 anterior_dir 를 지정해야 합니다")
        p = p - posterior_offset_m * anterior_dir
    return p


# --------------------------------------------------------------------------- 스케일
def scale_from_plate(diameter_px: np.ndarray, plate_diameter_m: float) -> tuple[float, float]:
    """원판 지름 픽셀 시계열 → (스케일 m/px, 변동계수)."""
    d = np.asarray(diameter_px, dtype=float)
    d = d[np.isfinite(d) & (d > 0)]
    if d.size == 0:
        raise ValueError("원판 검출값이 없습니다")
    med = float(np.median(d))
    cv = float(np.std(d) / med) if d.size > 1 else 0.0
    return plate_diameter_m / med, cv


def scale_from_height(anthro: Anthropometry, shank_px: np.ndarray, thigh_px: np.ndarray, trunk_px: np.ndarray) -> tuple[float, float]:
    """기립 프레임의 정강이+대퇴+몸통(고관절→어깨) 픽셀 길이 → (스케일 m/px, 변동계수).

    기대 길이 = (0.246 + 0.245 + 0.288) H  (Drillis & Contini).
    """
    total_px = np.asarray(shank_px, float) + np.asarray(thigh_px, float) + np.asarray(trunk_px, float)
    total_px = total_px[np.isfinite(total_px) & (total_px > 0)]
    if total_px.size == 0:
        raise ValueError("기립 프레임이 없습니다")
    expected = anthro.expected_length("shank") + anthro.expected_length("thigh") + anthro.expected_length("trunk_hip_to_shoulder")
    med = float(np.median(total_px))
    cv = float(np.std(total_px) / med) if total_px.size > 1 else 0.0
    return expected / med, cv


def combine_scales(s_plate: float | None, s_height: float | None) -> tuple[float, str, float]:
    """(스케일, 방법, 불일치율). 둘 다 있으면 원판 우선."""
    if s_plate and s_height:
        mismatch = abs(s_plate - s_height) / (0.5 * (s_plate + s_height))
        return s_plate, "plate+height", mismatch
    if s_plate:
        return s_plate, "plate", float("nan")
    if s_height:
        return s_height, "height", float("nan")
    raise ValueError("스케일을 계산할 수 없습니다")
