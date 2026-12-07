"""랜드마크 → 강체 몸체(질량, COM, 관성, 가속도) 목록 (DESIGN §6.1).

2D 좌우 합산 모델: 사지 몸체는 질량 2배(chains.BILATERAL_BODIES), 결과는 관절별로 ÷2 해서 한쪽 기준 보고.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from core.biomechanics.calibration import Anthropometry
from core.biomechanics.chains import BILATERAL_BODIES
from core.biomechanics.filters import derivative


@dataclass
class Body:
    name: str
    mass: float                 # [kg] (좌우 합산 반영)
    com: np.ndarray             # (N,d) [m]
    acc: np.ndarray             # (N,d) [m/s^2]
    inertia: np.ndarray         # (N,) [kg m^2] COM 기준 (2D: z축)
    alpha: np.ndarray           # (N,) [rad/s^2] (2D: z축)


def _seg_angle(p: np.ndarray, d: np.ndarray) -> np.ndarray:
    v = d - p
    return np.unwrap(np.arctan2(v[:, 1], v[:, 0]))


def build_bodies_2d(lm: dict[str, np.ndarray], bar: np.ndarray, anthro: Anthropometry, load_mass_kg: float,
                    dt: float, lumped_bilateral: bool = True) -> dict[str, Body]:
    """lm: 필터된 정규화 좌표 (N,2). bar: (N,2)."""
    n = len(bar)
    bodies: dict[str, Body] = {}

    def lin_body(name: str, seg: str, prox: str, dist: str) -> None:
        if prox not in lm or dist not in lm:
            return
        p, d = lm[prox], lm[dist]
        k = 2.0 if (lumped_bilateral and name in BILATERAL_BODIES) else 1.0
        com = anthro.com(seg, p, d)
        length = np.linalg.norm(d - p, axis=1)
        inertia = k * np.asarray(anthro.inertia_about_com(seg, length), dtype=float) * np.ones(n)
        phi = _seg_angle(p, d)
        bodies[name] = Body(name, k * anthro.mass(seg), com, derivative(derivative(com, dt), dt), inertia,
                            derivative(derivative(phi, dt), dt))

    lin_body("foot", "foot", "ankle", "toe")
    lin_body("shank", "shank", "knee", "ankle")
    lin_body("thigh", "thigh", "hip", "knee")
    lin_body("upper_arm", "upper_arm", "shoulder", "elbow")
    lin_body("forearm", "forearm", "elbow", "wrist")
    if "knuckle" in lm:
        lin_body("hand", "hand", "wrist", "knuckle")
    elif "wrist" in lm:  # 손 끝점이 없으면 손목에 질점 (근사)
        k = 2.0 if lumped_bilateral else 1.0
        bodies["hand"] = Body("hand", k * anthro.mass("hand"), lm["wrist"].copy(),
                              derivative(derivative(lm["wrist"], dt), dt), np.zeros(n), np.zeros(n))

    # 골반: L4L5(=L5/S1 대용) → 대전자(=고관절), COM 0.105, 질점
    if "l5s1" in lm and "hip" in lm:
        com = anthro.com("pelvis", lm["l5s1"], lm["hip"])
        bodies["pelvis"] = Body("pelvis", anthro.mass("pelvis"), com, derivative(derivative(com, dt), dt),
                                np.zeros(n), np.zeros(n))
    # 흉부+복부: C7T1(=어깨 근사) → L4L5(=L5/S1 대용), COM 0.63, 질점
    if "l5s1" in lm and "shoulder" in lm:
        com = anthro.com("thorax_abdomen", lm["shoulder"], lm["l5s1"])
        bodies["thorax_abdomen"] = Body("thorax_abdomen", anthro.mass("thorax_abdomen"), com,
                                        derivative(derivative(com, dt), dt), np.zeros(n), np.zeros(n))
    # 머리·목: COM = 귀 (com_frac 1.0), 길이 = 어깨→귀
    if "ear" in lm and "shoulder" in lm:
        com = anthro.com("head_neck", lm["shoulder"], lm["ear"])
        length = np.linalg.norm(lm["ear"] - lm["shoulder"], axis=1)
        inertia = np.asarray(anthro.inertia_about_com("head_neck", length), dtype=float) * np.ones(n)
        phi = _seg_angle(lm["shoulder"], lm["ear"])
        bodies["head_neck"] = Body("head_neck", anthro.mass("head_neck"), com, derivative(derivative(com, dt), dt),
                                   inertia, derivative(derivative(phi, dt), dt))
    # 바벨: 질점
    bodies["bar"] = Body("bar", float(load_mass_kg), bar.copy(), derivative(derivative(bar, dt), dt),
                         np.zeros(n), np.zeros(n))
    return bodies
