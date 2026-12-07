"""손계산 기준값 — 물리 엔진(core/biomechanics) 코드를 import 하지 않고 독립적으로 쓴다.

같은 버그가 솔버와 기준값 양쪽에 들어가는 것을 막기 위해, 여기서는
'정지 상태 = 중량 × 수평 지렛대 팔' 이라는 가장 기초적인 식과 삼각함수만 쓴다.
입력 데이터(JSON 표, 합성 자세 좌표)만 공유한다.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

G = 9.80665
DATA = Path(__file__).resolve().parents[1] / "data"


def _j(name: str) -> dict:
    return json.loads((DATA / name).read_text(encoding="utf-8"))


WINTER = _j("anthropometry_winter.json")["segments"]
LENGTHS = _j("segment_lengths.json")
ANAT = _j("anatomy_params.json")


def l5s1_point(hip, shoulder):
    f = LENGTHS["l5s1_location"]["fraction_hip_to_shoulder"]
    assert LENGTHS["l5s1_location"]["posterior_offset_m"] == 0.0
    return (hip[0] + f * (shoulder[0] - hip[0]), hip[1] + f * (shoulder[1] - hip[1]))


def point_masses(lm: dict, bar, body_mass: float, load: float) -> dict[str, tuple[float, float]]:
    """몸체별 (질량[kg], COM x[m]) — 좌우 합산(사지 ×2). 정지 상태 모멘트에는 x 만 필요."""
    def com_x(seg, p, d):
        c = WINTER[seg]["com_frac"]
        return p[0] + c * (d[0] - p[0])

    l5 = l5s1_point(lm["hip"], lm["shoulder"])
    m = lambda seg: WINTER[seg]["mass_frac"] * body_mass
    out = {
        "foot": (2 * m("foot"), com_x("foot", lm["ankle"], lm["toe"])),
        "shank": (2 * m("shank"), com_x("shank", lm["knee"], lm["ankle"])),
        "thigh": (2 * m("thigh"), com_x("thigh", lm["hip"], lm["knee"])),
        "pelvis": (m("pelvis"), com_x("pelvis", l5, lm["hip"])),
        "thorax_abdomen": (m("thorax_abdomen"), com_x("thorax_abdomen", lm["shoulder"], l5)),
        "head_neck": (m("head_neck"), lm["ear"][0]),
        "upper_arm": (2 * m("upper_arm"), com_x("upper_arm", lm["shoulder"], lm["elbow"])),
        "forearm": (2 * m("forearm"), com_x("forearm", lm["elbow"], lm["wrist"])),
        "hand": (2 * m("hand"), com_x("hand", lm["wrist"], lm["knuckle"])),
        "bar": (load, bar[0]),
    }
    return out


def lever_moment(masses: dict, names: list[str], x_joint: float, toward: str) -> float:
    """정지 상태 관절 모멘트 = Σ W_i × 수평거리.
    toward='front' : 몸체가 관절 앞(+x)에 있을 때 + (고관절·L5/S1 신전, 발목 족저굴곡, 어깨 굴곡)
    toward='back'  : 몸체가 관절 뒤에 있을 때 + (무릎 신전, 팔꿈치 신전)
    """
    s = 1.0 if toward == "front" else -1.0
    return sum(masses[k][0] * G * s * (masses[k][1] - x_joint) for k in names)


def total_weight(masses: dict, names: list[str]) -> float:
    return sum(masses[k][0] for k in names) * G


SQUAT_ABOVE = {
    "l5s1": ["bar", "thorax_abdomen", "head_neck", "upper_arm", "forearm", "hand"],
}
SQUAT_ABOVE["hip"] = SQUAT_ABOVE["l5s1"] + ["pelvis"]
SQUAT_ABOVE["knee"] = SQUAT_ABOVE["hip"] + ["thigh"]
SQUAT_ABOVE["ankle"] = SQUAT_ABOVE["knee"] + ["shank"]

DL_DISTAL = {"elbow": ["bar", "hand", "forearm"]}
DL_DISTAL["shoulder"] = DL_DISTAL["elbow"] + ["upper_arm"]
DL_DISTAL["l5s1"] = DL_DISTAL["shoulder"] + ["thorax_abdomen", "head_neck"]
DL_DISTAL["hip"] = DL_DISTAL["l5s1"] + ["pelvis"]
DL_DISTAL["knee"] = DL_DISTAL["hip"] + ["thigh"]
DL_DISTAL["ankle"] = DL_DISTAL["knee"] + ["shank"]

TOWARD = {"ankle": "front", "knee": "back", "hip": "front", "l5s1": "front", "shoulder": "front", "elbow": "back"}
PER_LIMB = {"ankle": 0.5, "knee": 0.5, "hip": 0.5, "l5s1": 1.0, "shoulder": 0.5, "elbow": 0.5}


def static_moments(lm: dict, bar, body_mass: float, load: float, sets: dict) -> dict[str, float]:
    ms = point_masses(lm, bar, body_mass, load)
    out = {}
    for j, names in sets.items():
        xj = (l5s1_point(lm["hip"], lm["shoulder"]) if j == "l5s1" else lm[j])[0]
        out[j] = PER_LIMB[j] * lever_moment(ms, names, xj, TOWARD[j])
    return out


def static_net_forces_squat(body_mass: float, load: float, lm: dict, bar, shank_tilt_deg: float, trunk_lean_deg: float):
    """(무릎 압축, 무릎 전단, L5/S1 압축, L5/S1 전단) — 삼각함수로 직접.
    무릎: 위 몸체 무게 W 가 정강이(전방 기울기 θs)를 수직으로 누름 → 압축 W/2·cosθs, 전단(전방+) −W/2·sinθs
    L5/S1: 상체 무게 W' 가 전경각 λ 몸통축을 수직으로 누름 → 압축 W'cosλ, 전단 W'sinλ
    """
    ms = point_masses(lm, bar, body_mass, load)
    wk = total_weight(ms, SQUAT_ABOVE["knee"])
    wl = total_weight(ms, SQUAT_ABOVE["l5s1"])
    ts, lam = math.radians(shank_tilt_deg), math.radians(trunk_lean_deg)
    return 0.5 * wk * math.cos(ts), -0.5 * wk * math.sin(ts), wl * math.cos(lam), wl * math.sin(lam)


def pendulum_shoulder_moment(theta, theta_ddot, L_ua, L_fa, L_hand, body_mass, load):
    """곧게 편 팔(팔꿈치 0°)이 어깨를 축으로 강체 회전할 때의 어깨 굴곡 모멘트 (한쪽 기준).
    θ: 수직 아래 기준 전방(+) 회전각.  M = (Σ I_c + m d²) θ̈ + Σ m g d sinθ
    질량: 사지 좌우 합산(×2) 후 ÷2 → 사지는 한쪽 질량, 바벨은 m_L/2.
    """
    m = lambda seg: WINTER[seg]["mass_frac"] * body_mass
    rog = lambda seg: WINTER[seg]["rog_frac"]
    com = lambda seg: WINTER[seg]["com_frac"]
    knuckle_len = 0.5 * L_hand
    parts = [
        (m("upper_arm"), com("upper_arm") * L_ua, m("upper_arm") * (rog("upper_arm") * L_ua) ** 2),
        (m("forearm"), L_ua + com("forearm") * L_fa, m("forearm") * (rog("forearm") * L_fa) ** 2),
        (m("hand"), L_ua + L_fa + com("hand") * knuckle_len, m("hand") * (rog("hand") * knuckle_len) ** 2),
        (0.5 * load, L_ua + L_fa + 0.35 * L_hand, 0.0),
    ]
    I_s = sum(I + mm * d ** 2 for mm, d, I in parts)
    md = sum(mm * d for mm, d, _ in parts)
    return I_s * theta_ddot + md * G * np.sin(theta)


# ----------------------------------------------------------------------------- 근력 분배 (독립 구현)
def interp_table(tab: dict, x: float, key: str) -> float:
    return float(np.interp(x, tab["angle_deg"], tab[key]))


def muscle_matrix(dofs: list[str], angles: dict[str, float]) -> tuple[list[str], list[str], np.ndarray, np.ndarray]:
    """(근육 이름, 그룹, R[n_dof, n_mus], Fmax[n_mus]) — 해당 자유도를 지나는 근육만."""
    st0 = ANAT["specific_tension_n_per_cm2"]
    names, groups, cols, fmax = [], [], [], []
    for name, m in ANAT["muscles"].items():
        if not any(d in m["moment_arms"] for d in dofs):
            continue
        col = [interp_table(m["moment_arms"][d], angles.get(d, 0.0), "moment_arm_m") if d in m["moment_arms"] else 0.0
               for d in dofs]
        names.append(name)
        groups.append(m["group"])
        cols.append(col)
        fmax.append(m["pcsa_cm2"] * m.get("specific_tension_n_per_cm2", st0))
    return names, groups, np.array(cols).T, np.array(fmax)


def active_set_qp(R: np.ndarray, fmax: np.ndarray, tau: np.ndarray, max_iter: int = 200) -> np.ndarray:
    """min Σ (F/Fmax)^2  s.t. R F = τ, 0 ≤ F ≤ Fmax  — 라그랑주 닫힌형 + 박스 제약 능동집합(KKT) 반복.

    라그랑지안 L = Σ F_i²/W_i − 2λ·(R F − τ),  W = Fmax²  →  자유 근육  F_i = W_i (r_i·λ)
    자유 집합 A, 상한 고정 집합 U 에서  λ = (R_A W_A R_Aᵀ)⁻¹ (τ − R_U Fmax_U)
    KKT: 하한 고정 i → W_i r_i·λ ≤ 0,  상한 고정 i → W_i r_i·λ ≥ Fmax_i
    """
    n = R.shape[1]
    state = np.zeros(n, dtype=int)        # 0 자유, -1 하한(0), +1 상한(Fmax)
    W = fmax ** 2
    F = np.zeros(n)
    for _ in range(max_iter):
        free = state == 0
        up = state == 1
        tau_eff = tau - R[:, up] @ fmax[up]
        Ra, Wa = R[:, free], W[free]
        lam = np.linalg.lstsq((Ra * Wa) @ Ra.T, tau_eff, rcond=None)[0]
        F = np.where(up, fmax, 0.0)
        F[free] = Wa * (Ra.T @ lam)
        unc = W * (R.T @ lam)                  # 제약 없을 때의 값
        neg = free & (F < -1e-9)
        over = free & (F > fmax * (1 + 1e-9))
        if neg.any():
            state[np.where(neg)[0][np.argmin(F[neg])]] = -1
            continue
        if over.any():
            state[np.where(over)[0][np.argmax((F - fmax)[over])]] = 1
            continue
        viol_lo = (state == -1) & (unc > 1e-9)
        viol_up = (state == 1) & (unc < fmax * (1 - 1e-9))
        if viol_lo.any():
            state[np.where(viol_lo)[0][np.argmax(unc[viol_lo])]] = 0
            continue
        if viol_up.any():
            state[np.where(viol_up)[0][np.argmin((unc - fmax)[viol_up])]] = 0
            continue
        break
    else:
        raise RuntimeError("능동집합 반복이 수렴하지 않음")
    assert np.allclose(R @ F, tau, rtol=1e-6, atol=1e-6), "모멘트 평형 불만족 (근력 용량 부족)"
    return np.clip(F, 0.0, fmax)


def closed_form_1dof(tau: float, r: np.ndarray, fmax: np.ndarray) -> np.ndarray:
    """1자유도, 모든 근육 활성: F_i = τ r_i Fmax_i² / Σ r_k² Fmax_k²"""
    return tau * r * fmax ** 2 / np.sum(r ** 2 * fmax ** 2)


def torque_shares_by_group(R: np.ndarray, F: np.ndarray, groups: list[str], names: list[str]) -> dict[str, float]:
    """전신 기준 토크 기여 비율: 한쪽 기준 사지 근육은 양쪽이므로 ×2, bilateral 근육은 ×1."""
    both_sides = np.array([1.0 if ANAT["muscles"][n].get("bilateral", False) else 2.0 for n in names])
    c = both_sides * np.sum(np.abs(R * F[None, :]), axis=0)
    tot = c.sum()
    out: dict[str, float] = {}
    for g, v in zip(groups, c):
        out[g] = out.get(g, 0.0) + 100.0 * v / tot
    return out
