"""정적 최적화 근력 분배 (DESIGN §6.4).

프레임마다
    min  Σ_i (F_i / Fmax_i)^2 + w_R Σ_j (R_j / Rmax_j)^2
    s.t. Σ_i r_ij(θ) F_i + R_j = τ_j ,   0 ≤ F_i ≤ Fmax_i
R_j 는 잔여(reserve) 액추에이터: 근력만으로 모멘트를 못 채우면 쓰이고, 사용량을 신뢰도 경고로 보고한다.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize

from core.biomechanics.calibration import load_json
from core.constants import N_PER_CM2_TO_KPA


@dataclass(frozen=True)
class Table1D:
    x: np.ndarray
    y: np.ndarray

    def __call__(self, q: np.ndarray | float) -> np.ndarray:
        return np.interp(q, self.x, self.y)   # 범위 밖은 끝값 유지


@dataclass(frozen=True)
class FlareTable:
    """벤치프레스 어깨: (측면 투영 굴곡각 φ, 팔꿈치 벌림 f) → 내외측축 모멘트 암 [m]. 범위 밖은 끝값(쌍선형)."""
    phi: np.ndarray        # (P,)
    flare: np.ndarray      # (F,)
    r: np.ndarray          # (F, P)

    def __call__(self, phi: np.ndarray, flare_deg: float) -> np.ndarray:
        f = float(np.clip(flare_deg, self.flare[0], self.flare[-1]))
        k = int(np.clip(np.searchsorted(self.flare, f) - 1, 0, len(self.flare) - 2))
        w = (f - self.flare[k]) / (self.flare[k + 1] - self.flare[k])
        lo = np.interp(phi, self.phi, self.r[k])
        hi = np.interp(phi, self.phi, self.r[k + 1])
        return (1.0 - w) * lo + w * hi


@dataclass
class MuscleModel:
    name: str
    group: str
    bilateral: bool
    pcsa_cm2: float
    specific_tension: float              # N/cm^2
    moment_arms: dict[str, Table1D]      # joint → r(θ) [m]
    line_of_action: dict[str, Table1D]   # joint → β(θ) [deg]
    status: dict[str, str] = field(default_factory=dict)
    transmission: dict[str, Table1D] = field(default_factory=dict)   # joint → k(θ): 원위 분절에 걸리는 힘 / 근력 (없으면 1)
    flare_table: FlareTable | None = None                             # 벤치 어깨 (φ, 벌림) 굴곡축 모멘트 암
    hadd_flare_table: FlareTable | None = None                        # 벤치 어깨 (φ, 벌림) 수평내전축 모멘트 암

    @property
    def f_max(self) -> float:
        return self.pcsa_cm2 * self.specific_tension

    def crosses(self, joint: str) -> bool:
        return joint in self.moment_arms


def load_muscles(filename: str = "anatomy_params.json") -> dict[str, MuscleModel]:
    d = load_json(filename)
    st_default = float(d["specific_tension_n_per_cm2"])
    out = {}
    for name, m in d["muscles"].items():
        ma = {j: Table1D(np.asarray(t["angle_deg"], float), np.asarray(t["moment_arm_m"], float))
              for j, t in m["moment_arms"].items()}
        loa = {j: Table1D(np.asarray(t["angle_deg"], float), np.asarray(t["beta_deg"], float))
               for j, t in m.get("line_of_action_deg", {}).items()}
        tr = {j: Table1D(np.asarray(t["angle_deg"], float), np.asarray(t["ratio"], float))
              for j, t in m.get("transmission", {}).items()}
        def _ft(key: str) -> FlareTable | None:
            t = m.get(key)
            return (FlareTable(np.asarray(t["angle_deg"], float), np.asarray(t["flare_deg"], float),
                               np.asarray(t["moment_arm_m"], float)) if t else None)
        flare_tab, hadd_tab = _ft("shoulder_flare_table"), _ft("shoulder_hadd_flare_table")
        status = {"pcsa": m.get("pcsa_status", "unverified")}
        status.update({f"moment_arm:{j}": t.get("status", "unverified") for j, t in m["moment_arms"].items()})
        out[name] = MuscleModel(name, m["group"], bool(m.get("bilateral", False)), float(m["pcsa_cm2"]),
                                float(m.get("specific_tension_n_per_cm2", st_default)), ma, loa, status, tr, flare_tab,
                                hadd_tab)
    return out


def moment_arm_matrix(muscles: list[MuscleModel], dofs: list[str], angles_deg: dict[str, np.ndarray],
                      shoulder_flare_deg: float = 0.0) -> np.ndarray:
    """(N, n_dof, n_mus) 모멘트 암 [m].

    shoulder_flare_deg: 벤치프레스 팔꿈치 벌림각 f (> 0 일 때만 적용).
        근육에 flare_table 이 있으면(OpenSim 모델에서 뽑은 실제 3D 팔 자세의 내외측축 모멘트 암) 그것을 쓰고,
        없으면 근사식 r_eff = r_flexion cos(f) + r_horizontal_adduction sin(f) 를 쓴다 (DESIGN §6.4).
    """
    n = len(next(iter(angles_deg.values())))
    R = np.zeros((n, len(dofs), len(muscles)))
    flare = float(shoulder_flare_deg or 0.0)
    c, s = np.cos(np.radians(flare)), np.sin(np.radians(flare))
    for i, m in enumerate(muscles):
        for j, dof in enumerate(dofs):
            if dof not in m.moment_arms:
                continue
            theta = angles_deg.get(dof, np.zeros(n))
            r = m.moment_arms[dof](theta)
            if dof.startswith("shoulder_hadd"):
                # 벤치 수평내전 자유도: θ = 측면 투영 굴곡각 φ (파이프라인이 넣어 줌)
                r = (m.hadd_flare_table(theta, flare) if (flare > 0.0 and m.hadd_flare_table is not None)
                     else np.zeros(n))
            elif dof.split("_")[0] == "shoulder" and flare > 0.0 and m.flare_table is not None:
                r = m.flare_table(theta, flare)
            elif dof.split("_")[0] == "shoulder":                   # 'shoulder' 또는 양측 'shoulder_r'
                sfx = dof[len("shoulder"):]
                hadd = m.moment_arms.get("shoulder_hadd" + sfx)
                r = r * c + (hadd(theta) if hadd is not None else 0.0) * s
            R[:, j, i] = r
    return R


@dataclass
class MuscleSolution:
    muscles: list[MuscleModel]
    dofs: list[str]
    forces: np.ndarray          # (N, n_mus) [N]
    activations: np.ndarray     # (N, n_mus)
    reserves: np.ndarray        # (N, n_dof) [Nm]
    moment_arms: np.ndarray     # (N, n_dof, n_mus) [m]
    torques: np.ndarray         # (N, n_dof) [Nm] 입력
    success: np.ndarray         # (N,) bool

    @property
    def stress_kpa(self) -> np.ndarray:
        pcsa = np.array([m.pcsa_cm2 for m in self.muscles])
        return self.forces / pcsa * N_PER_CM2_TO_KPA

    def reserve_overall(self) -> float:
        """전체 자유도 합: Σ∫|R| / Σ∫|τ|. 모멘트가 작은 관절(예: 벤치 팔꿈치)의 비율이 튀는 것을 막는 신뢰도 지표."""
        denom = float(np.sum(np.abs(self.torques)))
        return float(np.sum(np.abs(self.reserves)) / denom) if denom > 1e-9 else 0.0

    def reserve_fraction(self) -> dict[str, float]:
        """자유도별 |R| 적분 / |τ| 적분."""
        out = {}
        for j, d in enumerate(self.dofs):
            denom = float(np.sum(np.abs(self.torques[:, j])))
            out[d] = float(np.sum(np.abs(self.reserves[:, j])) / denom) if denom > 1e-9 else 0.0
        return out


def select_muscles(all_muscles: dict[str, MuscleModel], dofs: list[str]) -> list[MuscleModel]:
    return [m for m in all_muscles.values() if any(m.crosses(d) for d in dofs)]


def solve_static_optimization(torques: dict[str, np.ndarray], angles_deg: dict[str, np.ndarray],
                              muscles: list[MuscleModel], dofs: list[str], shoulder_flare_deg: float = 0.0,
                              use_reserves: bool = True, reserve_weight: float = 1.0, reserve_scale_nm: float = 1.0,
                              ) -> MuscleSolution:
    """torques: dof → (N,) 해부학 부호 모멘트 [Nm] (사지는 한쪽, L5/S1 은 전체)."""
    n = len(next(iter(torques.values())))
    n_m, n_d = len(muscles), len(dofs)
    tau = np.stack([torques[d] for d in dofs], axis=1)
    R = moment_arm_matrix(muscles, dofs, angles_deg, shoulder_flare_deg)
    fmax = np.array([m.f_max for m in muscles])

    forces = np.zeros((n, n_m))
    reserves = np.zeros((n, n_d))
    success = np.zeros(n, dtype=bool)
    nv = n_m + (n_d if use_reserves else 0)
    x0 = np.zeros(nv)
    bounds = [(0.0, 1.0)] * n_m + ([(None, None)] * n_d if use_reserves else [])
    w = np.concatenate([np.ones(n_m), reserve_weight * np.ones(n_d if use_reserves else 0)])

    def cost(x: np.ndarray) -> float:
        return float(np.sum(w * x * x))

    def cost_jac(x: np.ndarray) -> np.ndarray:
        return 2.0 * w * x

    for t in range(n):
        A = R[t] * fmax[None, :]                                   # (n_d, n_m) : 활성도 → 모멘트
        if use_reserves:
            A = np.hstack([A, reserve_scale_nm * np.eye(n_d)])
        b = tau[t]
        scale = max(1.0, float(np.max(np.abs(b))))
        A_s, b_s = A / scale, b / scale
        cons = {"type": "eq", "fun": lambda x, A_s=A_s, b_s=b_s: A_s @ x - b_s, "jac": lambda x, A_s=A_s: A_s}
        r = minimize(cost, x0, jac=cost_jac, bounds=bounds, constraints=[cons], method="SLSQP",
                     options={"ftol": 1e-12, "maxiter": 500})
        x = r.x
        if not r.success or np.max(np.abs(A @ x - b)) > 1e-3 * scale:
            # 이전 해 대신 0 에서 재시도
            r = minimize(cost, np.zeros(nv), jac=cost_jac, bounds=bounds, constraints=[cons], method="SLSQP",
                         options={"ftol": 1e-12, "maxiter": 1000})
            x = r.x
        success[t] = bool(r.success)
        forces[t] = np.clip(x[:n_m], 0.0, 1.0) * fmax
        if use_reserves:
            reserves[t] = x[n_m:] * reserve_scale_nm
        x0 = x
    return MuscleSolution(muscles, dofs, forces, forces / fmax[None, :], reserves, R, tau, success)
