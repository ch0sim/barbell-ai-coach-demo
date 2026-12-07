"""근육별 토크 충격량·기계적 일과 타깃/협력/보상 부하 비율 (DESIGN §6.6).

    토크 기여 c_i(t) = Σ_j |r_ij F_i|                 → 충격량 J_i = ∫ c_i dt
    근육 파워  P_i(t) = F_i Σ_j r_ij s_j dθ_j/dt      (s_j: 해부학 + 모멘트 방향 부호, + = 구심)
    양의 일 W⁺ = ∫ max(P,0) dt,  음의 일 W⁻ = ∫ min(P,0) dt
비율(%) = 근육(또는 그룹·역할)의 값 / 전체 합 × 100  → 합 = 100 보장.
비율은 전신 기준: 한쪽 기준으로 푼 사지 근육은 ×2, 좌우 합으로 정의된 근육(척추기립근·복직근)은 ×1.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from core.biomechanics.chains import JOINTS
from core.biomechanics.muscle_solver import MuscleSolution

WORK_UNDEFINED_THRESHOLD_J = 1e-3


def _integrate(y: np.ndarray, dt: float) -> float:
    if len(y) == 1:
        return float(y[0] * dt)
    return float(np.trapezoid(y, dx=dt))


@dataclass
class MuscleIntegrals:
    torque_impulse: np.ndarray    # (n_mus,) [N m s]
    work_pos: np.ndarray          # (n_mus,) [J]
    work_neg: np.ndarray          # (n_mus,) [J]


def torque_contribution(sol: MuscleSolution) -> np.ndarray:
    """(N, n_mus) Σ_j |r_ij F_i| [Nm]."""
    return np.sum(np.abs(sol.moment_arms * sol.forces[:, None, :]), axis=1)


def muscle_power(sol: MuscleSolution, angle_rates: dict[str, np.ndarray]) -> np.ndarray:
    """(N, n_mus) [W]. angle_rates: dof → d(해부학 관절각)/dt [rad/s]."""
    n = sol.forces.shape[0]
    omega = np.zeros((n, len(sol.dofs)))
    for j, d in enumerate(sol.dofs):
        omega[:, j] = JOINTS[d.split("_")[0]].angle_to_moment_sign * angle_rates.get(d, np.zeros(n))   # 'knee_r' → knee
    v = np.einsum("tjm,tj->tm", sol.moment_arms, omega)      # 단축 속도 [m/s]
    return sol.forces * v


def integrate_window(sol: MuscleSolution, angle_rates: dict[str, np.ndarray], dt: float,
                     start: int = 0, end: int | None = None) -> MuscleIntegrals:
    end = sol.forces.shape[0] if end is None else end
    sl = slice(start, end)
    c = torque_contribution(sol)[sl]
    p = muscle_power(sol, angle_rates)[sl]
    n_m = sol.forces.shape[1]
    J = np.array([_integrate(c[:, i], dt) for i in range(n_m)])
    Wp = np.array([_integrate(np.maximum(p[:, i], 0.0), dt) for i in range(n_m)])
    Wn = np.array([_integrate(np.minimum(p[:, i], 0.0), dt) for i in range(n_m)])
    return MuscleIntegrals(J, Wp, Wn)


def percentages(values: np.ndarray, keys: list[str]) -> dict[str, float]:
    """같은 키끼리 합산한 비율(%). 합이 0 이면 빈 dict."""
    total = float(np.sum(values))
    if total <= 0:
        return {}
    out: dict[str, float] = {}
    for v, k in zip(values, keys):
        out[k] = out.get(k, 0.0) + 100.0 * float(v) / total
    return out


def side_weights(sol: MuscleSolution, lumped_bilateral: bool = True) -> np.ndarray:
    """전신 기준 가중치: 한쪽 기준 사지 근육 ×2, 좌우 합으로 정의된 근육(척추기립근 등) ×1."""
    if not lumped_bilateral:
        return np.ones(len(sol.muscles))
    return np.array([1.0 if m.bilateral else 2.0 for m in sol.muscles])


def distribution(integrals: MuscleIntegrals, sol: MuscleSolution, group_roles: dict[str, str],
                 method: str = "torque_impulse", lumped_bilateral: bool = True) -> tuple[bool, dict[str, float], dict[str, float]]:
    """(정의 여부, 그룹별 %, 역할별 %) — 전신(좌우 합) 기준."""
    w = side_weights(sol, lumped_bilateral)
    if method == "torque_impulse":
        vals = w * integrals.torque_impulse
    elif method == "mechanical_work":
        vals = w * (np.abs(integrals.work_pos) + np.abs(integrals.work_neg))
        if float(np.sum(vals)) < WORK_UNDEFINED_THRESHOLD_J:
            return False, {}, {}
    else:
        raise ValueError(method)
    groups = [m.group for m in sol.muscles]
    roles = [group_roles.get(g, "other") for g in groups]
    return True, percentages(vals, groups), percentages(vals, roles)
