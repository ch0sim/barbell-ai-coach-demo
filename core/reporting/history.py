"""개인별 운동 기록 저장·조회 및 과거 기록 vs 현재 분석 비교 모듈.

로컬 JSON 파일(기본: data/workout_history.json)에 세트 요약 수치를 저장한다.
모든 수치는 BiomechanicsResult 의 결정론적 계산 결과만 기록한다.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from core.exercises import get_exercise
from core.reporting.simple_summary import GROUP_EASY, ROLE_EASY
from core.schemas import BiomechanicsResult

DEFAULT_HISTORY_PATH = Path(__file__).resolve().parents[2] / "data" / "workout_history.json"


def load_workout_history(path: Path = DEFAULT_HISTORY_PATH) -> list[dict[str, Any]]:
    """저장된 운동 기록 목록을 최신순으로 반환한다."""
    p = Path(path)
    if not p.exists():
        return []
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return data
    except Exception:
        pass
    return []


def _write_history(records: list[dict[str, Any]], path: Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")


def save_workout_record(
    result: BiomechanicsResult,
    exercise_id: str,
    memo: str = "",
    dist_method: str = "torque_impulse",
    path: Path = DEFAULT_HISTORY_PATH,
) -> dict[str, Any]:
    """현재 분석 결과를 개인 운동 기록에 저장하고 생성된 레코드를 반환한다."""
    ex = get_exercise(exercise_id)
    d = result.distribution(dist_method, "set")
    if not d.defined:
        d = result.distribution("torque_impulse", "set")

    now = datetime.now()
    key_joint_peaks: dict[str, float] = {}
    for j in result.joints:
        if j.joint in ex.key_joints:
            key_joint_peaks[j.joint] = round(float(np.nanmax(j.contact_compression_n)), 1)

    record = {
        "id": uuid.uuid4().hex[:10],
        "timestamp": now.isoformat(timespec="seconds"),
        "date_label": now.strftime("%Y-%m-%d %H:%M"),
        "exercise": exercise_id,
        "exercise_name": ex.display_name,
        "load_kg": float(result.inputs.get("external_mass_kg", 0.0)),
        "body_mass_kg": float(result.inputs.get("body_mass_kg", 0.0)),
        "height_cm": round(100.0 * float(result.inputs.get("height_m", 1.75)), 1),
        "memo": memo.strip(),
        "reps": len(result.reps),
        "side_view_score": (
            round(float(result.quality.side_view_score), 1)
            if result.quality.side_view_score is not None
            else None
        ),
        "by_role_pct": {k: round(float(v), 1) for k, v in d.by_role_pct.items()},
        "by_group_pct": {k: round(float(v), 1) for k, v in d.by_group_pct.items() if v >= 0.3},
        "key_joint_compression_n": key_joint_peaks,
    }
    # AI 코치가 읽는 자세 체크·신뢰도 (실패해도 기록 저장은 진행)
    try:
        from core.reporting.form_check import build_form_check
        record["form_check"] = [
            {"key": f.key, "title": f.title, "status": f.status, "value": f.value, "tip": f.tip}
            for f in build_form_check(result, exercise_id)
        ]
    except Exception:
        pass
    try:
        from core.reporting.simple_summary import build_simple_summary
        record["quality_level"] = build_simple_summary(result, exercise_id, dist_method).quality_level
    except Exception:
        pass
    records = load_workout_history(path)
    records.insert(0, record)
    _write_history(records[:200], path)
    return record


def delete_workout_record(record_id: str, path: Path = DEFAULT_HISTORY_PATH) -> bool:
    """ID 에 해당하는 기록을 삭제한다."""
    records = load_workout_history(path)
    kept = [r for r in records if r.get("id") != record_id]
    if len(kept) == len(records):
        return False
    _write_history(kept, path)
    return True


def compare_with_record(
    current_result: BiomechanicsResult,
    exercise_id: str,
    past_record: dict[str, Any],
    dist_method: str = "torque_impulse",
) -> dict[str, Any]:
    """과거 저장 기록과 현재 분석 결과를 비교하는 표와 요약 문장을 만든다."""
    ex = get_exercise(exercise_id)
    d = current_result.distribution(dist_method, "set")
    if not d.defined:
        d = current_result.distribution("torque_impulse", "set")

    prev_roles = past_record.get("by_role_pct", {})
    prev_groups = past_record.get("by_group_pct", {})
    curr_load = float(current_result.inputs.get("external_mass_kg", 0.0))
    prev_load = float(past_record.get("load_kg", 0.0))

    role_rows = []
    for r_key in ("target", "synergist", "compensator"):
        v0 = float(prev_roles.get(r_key, 0.0))
        v1 = float(d.by_role_pct.get(r_key, 0.0))
        role_rows.append({
            "구분": ROLE_EASY[r_key],
            "과거 기록 (%)": round(v0, 1),
            "현재 분석 (%)": round(v1, 1),
            "변화 (%p)": round(v1 - v0, 1),
            "_role": r_key,
        })

    all_g = set(prev_groups) | set(d.by_group_pct)
    group_rows = []
    for g in all_g:
        v0 = float(prev_groups.get(g, 0.0))
        v1 = float(d.by_group_pct.get(g, 0.0))
        if v0 < 0.5 and v1 < 0.5:
            continue
        r_key = ex.group_roles.get(g, "other")
        group_rows.append({
            "근육 부위": GROUP_EASY.get(g, g),
            "역할": ROLE_EASY.get(r_key, r_key),
            "과거 기록 (%)": round(v0, 1),
            "현재 분석 (%)": round(v1, 1),
            "변화 (%p)": round(v1 - v0, 1),
            "_group": g,
            "_role": r_key,
        })
    group_rows.sort(key=lambda r: -max(r["과거 기록 (%)"], r["현재 분석 (%)"]))

    bullets = []
    if abs(curr_load - prev_load) >= 0.5:
        bullets.append(f"중량은 과거 **{prev_load:g} kg**에서 현재 **{curr_load:g} kg** ({curr_load - prev_load:+g} kg)로 바뀌었습니다.")
    else:
        bullets.append(f"동일 중량(**{curr_load:g} kg**) 조건에서의 비교입니다.")

    t_diff = float(d.by_role_pct.get("target", 0.0)) - float(prev_roles.get("target", 0.0))
    c_diff = float(d.by_role_pct.get("compensator", 0.0)) - float(prev_roles.get("compensator", 0.0))
    bullets.append(
        f"모델 추정 주동근 비율은 **{float(prev_roles.get('target', 0.0)):.1f}% → {float(d.by_role_pct.get('target', 0.0)):.1f}% ({t_diff:+.1f}%p)**, "
        f"안정근 비율은 **{float(prev_roles.get('compensator', 0.0)):.1f}% → {float(d.by_role_pct.get('compensator', 0.0)):.1f}% ({c_diff:+.1f}%p)** 변화했습니다."
    )

    return {
        "past_label": f"{past_record.get('date_label', '')} ({past_record.get('load_kg', 0):g}kg"
                      + (f" · {past_record['memo']}" if past_record.get("memo") else "") + ")",
        "load_delta_kg": round(curr_load - prev_load, 1),
        "role_rows": role_rows,
        "group_rows": group_rows,
        "bullets": bullets,
    }
