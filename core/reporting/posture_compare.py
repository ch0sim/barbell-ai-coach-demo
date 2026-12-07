"""동일 중량에서 자세 조건을 바꿨을 때 역학 모델의 추정치 변화를 비교하는 모듈.

주의: 실제 근전도(EMG) 자극 증가를 단정하는 것이 아니라, 입력 자세/각도 조건 변화에 따라
역동역학 + 정적 최적화 모델이 산출하는 추정치 변화를 결정론적으로 계산한다.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from core.exercises import get_exercise
from core.pipeline import AnalysisOptions, analyze
from core.reporting.simple_summary import GROUP_EASY, JOINT_EASY, MUSCLE_EASY, ROLE_EASY
from core.schemas import BiomechanicsResult, MotionSequence

DISCLAIMER_KO = (
    "이 비교는 실제 근육 자극(근전도)의 증가를 단정하는 것이 아니라, "
    "동일한 중량에서 자세 조건을 바꿨을 때 역학 모델이 계산하는 부하 분배 추정치의 변화입니다."
)


@dataclass(frozen=True)
class PosturePreset:
    key: str
    label: str
    description: str
    shoulder_flare_deg: float | None = None
    trunk_lean_delta_deg: float = 0.0
    bar_x_shift_m: float = 0.0
    disc_angle_deg: float | None = None
    bar_position: str | None = None


@dataclass
class PostureComparison:
    base_label: str
    variant_label: str
    disclaimer: str
    role_rows: list[dict[str, Any]]
    group_rows: list[dict[str, Any]]
    muscle_rows: list[dict[str, Any]]
    joint_rows: list[dict[str, Any]]
    bullets: list[str] = field(default_factory=list)


def get_posture_presets(exercise_id: str, current_flare_deg: float | None = None) -> list[PosturePreset]:
    """종목별 대표 자세 변화 프리셋 목록."""
    if exercise_id == "bench":
        return [
            PosturePreset(
                key="bench_narrow",
                label="팔꿈치 모음 / 좁은 그립 스타일 (벌림각 25°)",
                description="팔꿈치를 몸통 쪽으로 더 모은 조건의 모델 추정치",
                shoulder_flare_deg=25.0,
            ),
            PosturePreset(
                key="bench_mid",
                label="표준 그립 스타일 (벌림각 45°)",
                description="팔꿈치를 약 45° 벌린 기본 조건의 모델 추정치",
                shoulder_flare_deg=45.0,
            ),
            PosturePreset(
                key="bench_wide",
                label="팔꿈치 벌림 / 넓은 그립 스타일 (벌림각 75°)",
                description="팔꿈치를 옆으로 더 벌린 조건의 모델 추정치",
                shoulder_flare_deg=75.0,
            ),
        ]
    if exercise_id == "squat":
        return [
            PosturePreset(
                key="squat_upright",
                label="상체를 10° 더 세운 자세 (하이바 스타일)",
                description="고관절 기준으로 상체와 바를 10° 덜 숙인 조건의 모델 추정치",
                trunk_lean_delta_deg=-10.0,
                bar_position="high_bar",
            ),
            PosturePreset(
                key="squat_lean",
                label="상체를 10° 더 숙인 자세 (로우바 스타일)",
                description="고관절 기준으로 상체와 바를 10° 더 숙인 조건의 모델 추정치",
                trunk_lean_delta_deg=10.0,
                bar_position="low_bar",
            ),
            PosturePreset(
                key="squat_bar_fwd",
                label="바가 앞쪽으로 5 cm 쏠린 자세",
                description="바벨 중심이 발 중앙보다 앞쪽으로 5 cm 이동한 조건의 모델 추정치",
                bar_x_shift_m=0.05,
            ),
        ]
    if exercise_id == "deadlift":
        return [
            PosturePreset(
                key="dl_upright",
                label="상체를 8° 더 세운 자세 (다리 비중 ↑)",
                description="고관절 기준으로 상체를 8° 더 세운 조건의 모델 추정치",
                trunk_lean_delta_deg=-8.0,
            ),
            PosturePreset(
                key="dl_hinge",
                label="상체를 8° 더 숙인 자세 (힙 힌지 강화)",
                description="고관절 기준으로 상체를 8° 더 숙인 조건의 모델 추정치",
                trunk_lean_delta_deg=8.0,
            ),
            PosturePreset(
                key="dl_bar_fwd",
                label="바가 정강이에서 5 cm 멀어진 자세",
                description="바벨이 몸에서 앞쪽으로 5 cm 떨어진 조건의 모델 추정치",
                bar_x_shift_m=0.05,
            ),
        ]
    # ohp 및 기타
    return [
        PosturePreset(
            key="ohp_close",
            label="바가 몸에 5 cm 더 가까운 경로",
            description="바벨을 어깨선 쪽으로 5 cm 가깝게 든 조건의 모델 추정치",
            bar_x_shift_m=-0.05,
        ),
        PosturePreset(
            key="ohp_fwd",
            label="바가 앞으로 5 cm 쏠린 경로",
            description="바벨이 어깨보다 앞쪽으로 5 cm 벗어난 조건의 모델 추정치",
            bar_x_shift_m=0.05,
        ),
        PosturePreset(
            key="ohp_lean_back",
            label="상체를 8° 뒤로 젖힌 자세",
            description="상체가 뒤쪽으로 8° 젖혀진 조건의 모델 추정치",
            trunk_lean_delta_deg=-8.0,
        ),
    ]


def _rotate_2d_about(pts: np.ndarray, pivot: np.ndarray, angle_rad: float) -> np.ndarray:
    """2D/3D 좌표열(N, 2|3)의 xy 평면을 pivot 기준으로 회전한다.

    우측면(+x 전방, +y 상방)에서 상체 전경(+delta_deg)은 시계방향(-angle_rad) 회전이다.
    """
    out = np.array(pts, dtype=float, copy=True)
    dx = out[:, 0] - pivot[:, 0]
    dy = out[:, 1] - pivot[:, 1]
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    out[:, 0] = pivot[:, 0] + c * dx - s * dy
    out[:, 1] = pivot[:, 1] + s * dx + c * dy
    return out


def transform_motion_posture(
    motion: MotionSequence,
    trunk_lean_delta_deg: float = 0.0,
    bar_x_shift_m: float = 0.0,
    bar_position: str | None = None,
) -> MotionSequence:
    """상체 숙임 또는 바벨 위치 조건을 기구학적으로 변형한 MotionSequence 복사본을 반환한다.

    서서 하는 종목(스쿼트·데드리프트)에서 상체 각도를 바꿀 때는 바벨의 수평 중심(발 중앙 위)이
    유지되도록 골반·상체 전체를 수평 보정해 실제 저중심(로우바/힙힌지) 자세 변화에 가깝게 근사한다.
    """
    lm = {k: np.array(v, dtype=float, copy=True) for k, v in motion.landmarks_m.items()}
    bar = np.array(motion.bar_position_m, dtype=float, copy=True)

    if abs(trunk_lean_delta_deg) > 1e-6 and "hip" in lm:
        # 우측면(+x 앞, +y 위): 상체를 앞으로 숙임(+) = 시계방향(-rad) 회전
        rad = -np.radians(trunk_lean_delta_deg)
        pivot = lm["hip"]
        ex_str = str(motion.exercise)

        if ex_str == "deadlift":
            # 데드리프트: 바벨은 발 중앙 위에 두고 몸통만 회전한 뒤 어깨가 바 위에 유지되도록 골반·상체 수평 이동
            sh_x_orig = lm["shoulder"][:, 0].copy() if "shoulder" in lm else bar[:, 0].copy()
            for k in ("shoulder", "ear", "l5s1"):
                if k in lm:
                    lm[k] = _rotate_2d_about(lm[k], pivot, rad)
            dx = (lm["shoulder"][:, 0] - sh_x_orig) if "shoulder" in lm else np.zeros(len(bar))
            for k in ("hip", "l5s1", "shoulder", "ear"):
                if k in lm:
                    lm[k][:, 0] -= dx
            if "knee" in lm:
                lm["knee"][:, 0] -= 0.5 * dx
        else:
            bar_x_orig = bar[:, 0].copy()
            upper_keys = ("shoulder", "ear", "elbow", "wrist", "knuckle", "l5s1")
            for k in upper_keys:
                if k in lm:
                    lm[k] = _rotate_2d_about(lm[k], pivot, rad)
            bar = _rotate_2d_about(bar, pivot, rad)

            # 스쿼트: 바벨이 발 중앙 위 균형을 유지하도록 골반·상체를 반대로 수평 이동
            if ex_str == "squat":
                dx = bar[:, 0] - bar_x_orig
                for k in ("hip",) + upper_keys:
                    if k in lm:
                        lm[k][:, 0] -= dx
                if "knee" in lm:
                    lm["knee"][:, 0] -= 0.5 * dx
                bar[:, 0] -= dx

    if abs(bar_x_shift_m) > 1e-6:
        bar[:, 0] += bar_x_shift_m

    load_info = motion.load.model_copy(
        update={"bar_position": bar_position} if bar_position else {}
    )
    return motion.model_copy(update={"landmarks_m": lm, "bar_position_m": bar, "load": load_info})


def compare_posture(
    motion: MotionSequence,
    base_result: BiomechanicsResult,
    base_opts: AnalysisOptions,
    preset: PosturePreset,
    base_label: str = "현재 자세",
    dist_method: str = "torque_impulse",
) -> PostureComparison:
    """현재 분석 결과와 변형 자세 조건의 결정론적 역학 모델 추정치를 비교한다."""
    ex = get_exercise(str(motion.exercise))
    mod_motion = transform_motion_posture(
        motion,
        trunk_lean_delta_deg=preset.trunk_lean_delta_deg,
        bar_x_shift_m=preset.bar_x_shift_m,
        bar_position=preset.bar_position,
    )
    mod_opts = AnalysisOptions(
        filter_method=base_opts.filter_method,
        cutoff_hz=base_opts.cutoff_hz,
        sg_window_s=base_opts.sg_window_s,
        shoulder_flare_deg=(
            preset.shoulder_flare_deg
            if preset.shoulder_flare_deg is not None
            else base_opts.shoulder_flare_deg
        ),
        disc_angle_deg=(
            preset.disc_angle_deg
            if preset.disc_angle_deg is not None
            else base_opts.disc_angle_deg
        ),
        use_reserves=base_opts.use_reserves,
        lumped_bilateral=base_opts.lumped_bilateral,
        l5s1_fraction=base_opts.l5s1_fraction,
        l5s1_posterior_offset_m=base_opts.l5s1_posterior_offset_m,
    )
    var_result = analyze(mod_motion, mod_opts)

    d_base = base_result.distribution(dist_method, "set")
    if not d_base.defined:
        d_base = base_result.distribution("torque_impulse", "set")
    d_var = var_result.distribution(dist_method, "set")
    if not d_var.defined:
        d_var = var_result.distribution("torque_impulse", "set")

    role_rows: list[dict[str, Any]] = []
    for r_key in ("target", "synergist", "compensator"):
        v0 = float(d_base.by_role_pct.get(r_key, 0.0))
        v1 = float(d_var.by_role_pct.get(r_key, 0.0))
        if v0 >= 0.1 or v1 >= 0.1 or r_key in ("target", "synergist"):
            role_rows.append({
                "구분": ROLE_EASY[r_key],
                base_label: round(v0, 1),
                "비교 자세": round(v1, 1),
                "변화 (%p)": round(v1 - v0, 1),
                "_role": r_key,
            })

    all_groups = set(d_base.by_group_pct) | set(d_var.by_group_pct)
    group_rows: list[dict[str, Any]] = []
    for g in all_groups:
        v0 = float(d_base.by_group_pct.get(g, 0.0))
        v1 = float(d_var.by_group_pct.get(g, 0.0))
        if v0 < 0.5 and v1 < 0.5:
            continue
        r_key = ex.group_roles.get(g, "other")
        group_rows.append({
            "근육 부위": GROUP_EASY.get(g, g),
            "역할": ROLE_EASY.get(r_key, r_key),
            f"{base_label} (%)": round(v0, 1),
            "비교 자세 (%)": round(v1, 1),
            "변화 (%p)": round(v1 - v0, 1),
            "_group": g,
            "_role": r_key,
        })
    group_rows.sort(key=lambda row: -max(row[f"{base_label} (%)"], row["비교 자세 (%)"]))

    m_base = {m.muscle: m for m in base_result.muscles}
    m_var = {m.muscle: m for m in var_result.muscles}
    muscle_rows: list[dict[str, Any]] = []
    for name in sorted(set(m_base) | set(m_var)):
        f0 = float(m_base[name].peak_force_n) if name in m_base else 0.0
        f1 = float(m_var[name].peak_force_n) if name in m_var else 0.0
        if f0 < 20.0 and f1 < 20.0:
            continue
        role = (m_base.get(name) or m_var[name]).role
        pct_chg = (100.0 * (f1 - f0) / f0) if f0 >= 10.0 else 0.0
        muscle_rows.append({
            "근육": MUSCLE_EASY.get(name, name),
            "역할": ROLE_EASY.get(role, role),
            f"{base_label} 최대 힘 (N)": round(f0),
            "비교 자세 최대 힘 (N)": round(f1),
            "차이 (N)": round(f1 - f0),
            "변화율 (%)": round(pct_chg, 1),
            "_role": role,
        })
    muscle_rows.sort(key=lambda row: -abs(row["차이 (N)"]))

    j_base = {j.joint: j for j in base_result.joints}
    j_var = {j.joint: j for j in var_result.joints}
    joint_rows: list[dict[str, Any]] = []
    for jn in ex.key_joints:
        if jn in j_base and jn in j_var:
            c0 = float(np.nanmax(j_base[jn].contact_compression_n))
            c1 = float(np.nanmax(j_var[jn].contact_compression_n))
            m0 = float(np.nanmax(np.abs(j_base[jn].net_moment_nm)))
            m1 = float(np.nanmax(np.abs(j_var[jn].net_moment_nm)))
            joint_rows.append({
                "관절": JOINT_EASY.get(jn, jn),
                f"{base_label} 최대 토크 (Nm)": round(m0, 1),
                "비교 자세 최대 토크 (Nm)": round(m1, 1),
                f"{base_label} 최대 압축력 (N)": round(c0),
                "비교 자세 최대 압축력 (N)": round(c1),
                "압축력 차이 (N)": round(c1 - c0),
            })

    bullets: list[str] = []
    if group_rows:
        inc = max(group_rows, key=lambda r: r["변화 (%p)"])
        dec = min(group_rows, key=lambda r: r["변화 (%p)"])
        if inc["변화 (%p)"] >= 0.5:
            bullets.append(
                f"**{preset.label}** 조건에서는 **{inc['근육 부위']}**의 분배 추정치가 "
                f"**{inc[f'{base_label} (%)']:.1f}% → {inc['비교 자세 (%)']:.1f}% ({inc['변화 (%p)']:+.1f}%p)** 로 가장 크게 증가하는 것으로 추정됩니다."
            )
        if dec["변화 (%p)"] <= -0.5:
            bullets.append(
                f"반대로 **{dec['근육 부위']}**의 분배 추정치는 "
                f"**{dec[f'{base_label} (%)']:.1f}% → {dec['비교 자세 (%)']:.1f}% ({dec['변화 (%p)']:+.1f}%p)** 로 줄어드는 것으로 추정됩니다."
            )
        if not bullets:
            bullets.append("두 자세 조건 간 주요 근육 부위의 모델 추정 비율 차이가 0.5%p 이내로 거의 비슷합니다.")

    if joint_rows:
        top_j = max(joint_rows, key=lambda r: abs(r["압축력 차이 (N)"]))
        if abs(top_j["압축력 차이 (N)"]) >= 30:
            bullets.append(
                f"관절 부담 측면에서는 **{top_j['관절']}** 최대 압축력 추정치가 "
                f"**{top_j[f'{base_label} 최대 압축력 (N)']:,} N → {top_j['비교 자세 최대 압축력 (N)']:,} N ({top_j['압축력 차이 (N)']:+,} N)** 로 변합니다."
            )

    return PostureComparison(
        base_label=base_label,
        variant_label=preset.label,
        disclaimer=DISCLAIMER_KO,
        role_rows=role_rows,
        group_rows=group_rows,
        muscle_rows=muscle_rows[:8],
        joint_rows=joint_rows,
        bullets=bullets,
    )
