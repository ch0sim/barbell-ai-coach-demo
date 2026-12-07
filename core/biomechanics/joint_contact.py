"""근력 포함 관절 접촉 압축력·전단 하중 (DESIGN §6.5).

순수 관절간력 F_net (근위 → 원위) = 근력 + 수동 구조물(접촉·인대) 힘.
근육 i 가 원위 분절을 당기는 방향  d_i = cosβ_i (−û) + sinβ_i ê_ant
수동 구조물이 받는 힘  P = F_net − Σ F_i d_i

    압축      C = P·û        = C_net + Σ k_i F_i cos β_i
    전단 하중 S = −P·ê_ant   = S_net + Σ k_i F_i sin β_i     (+ = 원위 분절이 전방으로 밀리려는 하중)
k_i = 전달비(원위 분절에 실제로 걸리는 힘 / 근력). OpenSim 모델에서 뽑은 근육만 테이블이 있고 나머지는 1.
슬개골 기구가 있는 대퇴사두근은 k = F_슬개건 / F_대퇴사두근 에 해당한다.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from core.biomechanics.muscle_solver import MuscleSolution


@dataclass
class ContactLoad:
    joint: str
    compression: np.ndarray   # (N,) [N]
    shear: np.ndarray         # (N,) [N]
    muscle_compression: np.ndarray
    muscle_shear: np.ndarray


def contact_loads(joint: str, net_axial: np.ndarray, net_shear: np.ndarray, sol: MuscleSolution | None,
                  angles_deg: dict[str, np.ndarray]) -> ContactLoad:
    """L5/S1 디스크 경사 보정은 호출자가 rotate_decomposition 으로 순수력 분해를 돌려서 넘긴다
    (척추기립근은 단일 등가근으로 디스크 축에 평행하다고 가정하므로 β 는 그대로)."""
    n = len(net_axial)
    mc = np.zeros(n)
    ms = np.zeros(n)
    if sol is not None:
        theta = angles_deg.get(joint, np.zeros(n))
        for i, m in enumerate(sol.muscles):
            if not m.crosses(joint):
                continue
            tab = m.line_of_action.get(joint)
            beta = np.radians(tab(theta) if tab is not None else np.zeros(n))
            k = m.transmission.get(joint)
            f = sol.forces[:, i] * (k(theta) if k is not None else 1.0)
            mc += f * np.cos(beta)
            ms += f * np.sin(beta)
    return ContactLoad(joint, net_axial + mc, net_shear + ms, mc, ms)


def rotate_decomposition(net_axial: np.ndarray, net_shear: np.ndarray, delta_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """분해 축을 delta 만큼 돌렸을 때의 (압축, 전단) — 디스크 경사 민감도용.

    축 û' = cosδ û + sinδ ê_ant  (전방으로 δ 기울임).  C = F·û, S = −F·ê_ant 에서
    C' = cosδ C − sinδ S ,  S' = sinδ C + cosδ S
    """
    d = np.radians(delta_deg)
    c, s = np.cos(d), np.sin(d)
    return c * net_axial - s * net_shear, s * net_axial + c * net_shear
