"""2D 시상면 Newton-Euler 역동역학 — top-down (DESIGN §6.2, §6.3).

관절 J 에서 자유단 쪽 몸체 집합 S 를 자유물체로 잘라 뉴턴-오일러 방정식을 쓴다.

    F_J = Σ_{i∈S} m_i (a_i − g)
    M_J = Σ_{i∈S} [ (r_i − r_J) × m_i (a_i − g) + I_i α_i ]

F_J, M_J 는 '기저 쪽이 자유단 쪽에 가하는' 관절력·관절 모멘트다. 분절별 재귀식
(F_B = m a − m g − F_A, ...)을 S 안의 분절에 대해 모두 더한 것과 수학적으로 같다.
바벨은 질점 몸체(m_L, a_bar)로 S 에 들어가므로 외부하중 F_ext = m_L (g − a_bar) 가 자동 반영된다.
지면반력은 필요 없고, 전체 몸체를 다 더한 값이 '추정' 지면반력이 된다(COP 타당성 검사용).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from core.biomechanics.body_model import Body
from core.biomechanics.chains import JOINTS, Chain
from core.constants import EPS, GRAVITY_2D


def cross2(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def rot90(v: np.ndarray) -> np.ndarray:
    """+90° (CCW) 회전."""
    return np.stack([-v[..., 1], v[..., 0]], axis=-1)


def unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), EPS)


def free_body_loads(bodies: list[Body], r_joint: np.ndarray, g: np.ndarray = GRAVITY_2D) -> tuple[np.ndarray, np.ndarray]:
    """자유단 쪽 몸체 집합 → (F_J (N,2), M_J (N,)) : 기저 쪽이 자유단 쪽에 가하는 힘·모멘트."""
    n = len(r_joint)
    F = np.zeros((n, 2))
    M = np.zeros(n)
    for b in bodies:
        if b.mass == 0:
            continue
        f_i = b.mass * (b.acc - g)                  # m(a − g)
        F += f_i
        M += cross2(b.com - r_joint, f_i) + b.inertia * b.alpha
    return F, M


@dataclass
class JointLoad2D:
    joint: str
    force_on_distal: np.ndarray      # (N,2) 근위 분절이 원위 분절에 가하는 순수 관절간력 [N] (합산 모델)
    moment_on_distal: np.ndarray     # (N,) z [Nm] (합산 모델)
    moment_anat: np.ndarray          # (N,) 해부학 부호 [Nm] — 한쪽 기준(사지) / 전체(L5/S1)
    net_axial: np.ndarray            # (N,) 순수 압축(+) [N] — 한쪽 기준
    net_shear: np.ndarray            # (N,) 원위 분절 전방 전단 하중(+) [N] — 한쪽 기준
    u_axis: np.ndarray               # (N,2) û
    e_ant: np.ndarray                # (N,2) ê_ant
    limb_factor: float               # 합산 → 한쪽 변환 계수 (0.5 또는 1)


@dataclass
class InverseDynamicsResult:
    joints: dict[str, JointLoad2D] = field(default_factory=dict)
    grf: np.ndarray | None = None        # (N,2) 지면이 몸에 가하는 힘 (추정) — 합산
    cop_x: np.ndarray | None = None      # (N,) 압력중심 x [m]


def solve_chain_2d(bodies: dict[str, Body], landmarks: dict[str, np.ndarray], chain: Chain,
                   lumped_bilateral: bool = True) -> InverseDynamicsResult:
    res = InverseDynamicsResult()
    free: list[Body] = []
    for step in chain.steps:
        for name in step.add_bodies:
            if name in bodies:
                free.append(bodies[name])
        spec = JOINTS[step.joint]
        r_j = landmarks[spec.center][:, :2]
        F_J, M_J = free_body_loads(free, r_j)
        s = 1.0 if step.free_side_is_distal else -1.0
        F_d, M_d = s * F_J, s * M_J
        k = 0.5 if (lumped_bilateral and spec.lumped_bilateral) else 1.0
        u = unit(landmarks[spec.axis[1]][:, :2] - landmarks[spec.axis[0]][:, :2])
        e_inf = spec.inf_sign * u
        e_ant = rot90(e_inf)
        res.joints[step.joint] = JointLoad2D(
            joint=step.joint,
            force_on_distal=F_d,
            moment_on_distal=M_d,
            moment_anat=k * spec.sigma * M_d,
            net_axial=k * np.einsum("ij,ij->i", F_d, u),
            net_shear=-k * np.einsum("ij,ij->i", F_d, e_ant),
            u_axis=u,
            e_ant=e_ant,
            limb_factor=k,
        )
    if chain.ground_bodies:
        for name in chain.ground_bodies:
            if name in bodies:
                free.append(bodies[name])
        n = len(next(iter(landmarks.values())))
        F_g, M_g = free_body_loads(free, np.zeros((n, 2)))
        res.grf = F_g
        with np.errstate(divide="ignore", invalid="ignore"):
            res.cop_x = np.where(np.abs(F_g[:, 1]) > 1.0, M_g / F_g[:, 1], np.nan)
    return res


def joint_power(moment_on_distal: np.ndarray, omega_distal: np.ndarray, omega_proximal: np.ndarray, limb_factor: float) -> np.ndarray:
    """관절 파워 [W] = M_z · (ω_원위 − ω_근위). 한쪽 기준."""
    return limb_factor * moment_on_distal * (omega_distal - omega_proximal)
