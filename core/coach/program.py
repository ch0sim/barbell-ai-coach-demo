"""루틴 생성·증량 규칙·추정 1RM (결정론적 계산, LLM 없음).

규칙은 초·중급자에게 널리 쓰이는 선형 증량(linear progression) 방식이다.
- 지난 세션에 목표 반복을 모두 채웠고 RPE 9 이하 → 다음 세션 증량
- 목표 반복을 못 채움 → 같은 중량 유지
- 두 세션 연속 못 채움 → 10% 디로드
- 최근 영상 분석의 자세 체크에 '확인' 항목이 있으면 → 증량하지 않고 자세 먼저 (영상 신뢰도 낮으면 참고만)
판정 기준은 RULES 로 공개한다. 의학적 판단이 아니다.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any

EXERCISE_KO = {
    "squat": "스쿼트",
    "deadlift": "데드리프트",
    "bench": "벤치프레스",
    "ohp": "오버헤드프레스",
    "row": "바벨 로우",
}
LOWER = {"squat", "deadlift"}

# 영상 분석이 가능한 종목의 주요 근육 (주간 부위별 세트 수 계산용, 주동근 기준)
EXERCISE_MUSCLES = {
    "squat": ["앞허벅지", "엉덩이"],
    "deadlift": ["엉덩이", "뒤허벅지", "허리"],
    "bench": ["가슴", "앞어깨", "팔 뒤쪽"],
    "ohp": ["어깨", "팔 뒤쪽"],
    "row": ["등", "뒤어깨", "팔 앞쪽"],
}

# 시작 중량: 5회 작업 세트 기준 체중 배수 (일반적인 초·중급자 표준표를 보수적으로 낮춘 값)
START_RATIO_5RM = {
    "beginner": {"squat": 0.5, "deadlift": 0.6, "bench": 0.4, "ohp": 0.25, "row": 0.35},
    "intermediate": {"squat": 1.0, "deadlift": 1.2, "bench": 0.75, "ohp": 0.45, "row": 0.6},
}
INCREMENT_KG = {
    "beginner": {"lower": 5.0, "upper": 2.5},
    "intermediate": {"lower": 2.5, "upper": 1.25},
}
DELOAD_RATIO = 0.9
MAX_RPE_FOR_INCREASE = 9.0
BAR_KG = 20.0

GOAL_KO = {"strength": "근력", "hypertrophy": "근비대", "general": "건강·기본 체력"}
LEVEL_KO = {"beginner": "초급", "intermediate": "중급"}

RULES = [
    "지난 세션에 목표 반복을 모두 채우고 RPE 9 이하였으면 다음 세션에 증량합니다 "
    "(초급: 하체 5 kg·상체 2.5 kg, 중급: 하체 2.5 kg·상체 1.25 kg).",
    "목표 반복을 못 채웠으면 같은 중량을 한 번 더 합니다.",
    "두 세션 연속 못 채웠으면 10% 낮춰서 다시 올라갑니다(디로드).",
    "최근 영상 분석의 자세 체크에 '확인' 항목이 있으면 증량하지 않고 자세부터 맞춥니다.",
    "영상 신뢰도가 낮으면 영상 결과는 참고만 하고 중량 판단에 쓰지 않습니다.",
    "추정 1RM = 중량 × (1 + 반복/30) (Epley 공식). 실제로 1회 최대를 들어 본 값이 아닙니다.",
]


def round_plate(kg: float, step: float = 2.5) -> float:
    return max(BAR_KG, round(kg / step) * step)


def e1rm(weight_kg: float, reps: int) -> float:
    """Epley 추정 1RM."""
    if reps <= 0:
        return 0.0
    if reps == 1:
        return float(weight_kg)
    return float(weight_kg) * (1.0 + reps / 30.0)


def weight_for_reps(one_rm: float, reps: int, rir: int = 2) -> float:
    """추정 1RM 에서 '반복 + 여유 RIR' 을 할 수 있는 중량 (Epley 역산)."""
    return one_rm / (1.0 + (reps + rir) / 30.0)


def _increment(exercise: str, level: str) -> float:
    inc = INCREMENT_KG.get(level, INCREMENT_KG["beginner"])
    return inc["lower"] if exercise in LOWER else inc["upper"]


# --------------------------------------------------------------------------- 루틴 템플릿
def _scheme(goal: str, main: bool) -> tuple[int, int]:
    """(세트, 반복)"""
    if goal == "hypertrophy":
        return (4, 8) if main else (3, 10)
    if goal == "general":
        return (3, 8) if main else (3, 10)
    return (3, 5) if main else (3, 8)


def build_routine(days_per_week: int, goal: str = "strength", level: str = "beginner") -> dict[str, Any]:
    days_per_week = int(min(max(days_per_week, 2), 4))
    goal = goal if goal in GOAL_KO else "strength"
    level = level if level in LEVEL_KO else "beginner"

    def item(ex: str, main: bool = True) -> dict[str, Any]:
        s, r = _scheme(goal, main)
        if ex == "deadlift" and goal == "strength" and level == "beginner":
            s = 1                                   # 초급 데드리프트는 1세트 (회복 부담)
        return {"exercise": ex, "name": EXERCISE_KO[ex], "sets": s, "reps": r}

    if days_per_week <= 3:
        sessions = [
            {"label": "A", "title": "A: 스쿼트·벤치·로우", "items": [item("squat"), item("bench"), item("row", False)]},
            {"label": "B", "title": "B: 스쿼트·오버헤드·데드", "items": [item("squat"), item("ohp"), item("deadlift")]},
        ]
        schedule = ["월", "목"] if days_per_week == 2 else ["월", "수", "금"]
    else:
        sessions = [
            {"label": "하체1", "title": "하체1: 스쿼트 중심", "items": [item("squat"), item("deadlift", False)]},
            {"label": "상체1", "title": "상체1: 벤치 중심", "items": [item("bench"), item("row", False)]},
            {"label": "하체2", "title": "하체2: 데드 중심", "items": [item("deadlift"), item("squat", False)]},
            {"label": "상체2", "title": "상체2: 오버헤드 중심", "items": [item("ohp"), item("bench", False), item("row", False)]},
        ]
        schedule = ["월", "화", "목", "금"]

    return {
        "days_per_week": days_per_week,
        "goal": goal,
        "level": level,
        "title": f"주 {days_per_week}회 {GOAL_KO[goal]} 루틴 ({LEVEL_KO[level]})",
        "schedule": schedule,
        "sessions": sessions,
    }


def next_session_index(routine: dict[str, Any], training_dates: list[str], today: str | None = None) -> tuple[int, bool]:
    """(다음에 할 세션 번호, 오늘 이미 운동했는지)."""
    today = today or date.today().isoformat()
    since = [d for d in training_dates if d >= routine.get("start_date", "0000")]
    done_today = today in since
    n_done = len([d for d in since if d < today]) if done_today else len(since)
    return n_done % len(routine["sessions"]), done_today


# --------------------------------------------------------------------------- 증량 판단
@dataclass
class WeightDecision:
    exercise: str
    weight_kg: float
    target_reps: int
    action: str                    # start | increase | hold | deload | hold_form
    reasons: list[str] = field(default_factory=list)
    cues: list[str] = field(default_factory=list)
    last: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "exercise": self.exercise, "name": EXERCISE_KO.get(self.exercise, self.exercise),
            "weight_kg": self.weight_kg, "target_reps": self.target_reps, "action": self.action,
            "reasons": self.reasons, "cues": self.cues, "last": self.last,
        }


def _sessions_by_date(sets: list[dict[str, Any]]) -> list[tuple[str, list[dict[str, Any]]]]:
    by: dict[str, list[dict[str, Any]]] = {}
    for s in sets:
        by.setdefault(s["date"], []).append(s)
    return sorted(by.items(), key=lambda kv: kv[0], reverse=True)


def _session_hit(rows: list[dict[str, Any]], target_reps: int) -> tuple[bool, float, int, float | None]:
    """그날의 가장 무거운 작업 세트가 목표 반복을 채웠는지."""
    top = max(rows, key=lambda r: (r["weight_kg"], r["reps"]))
    rpes = [r["rpe"] for r in rows if r.get("rpe") is not None]
    rpe = max(rpes) if rpes else None
    hit = top["reps"] >= target_reps and (rpe is None or rpe <= MAX_RPE_FOR_INCREASE)
    return hit, float(top["weight_kg"]), int(top["reps"]), rpe


def latest_video_record(video_records: list[dict[str, Any]], exercise: str, max_age_days: int = 21,
                        today: date | None = None) -> dict[str, Any] | None:
    today = today or date.today()
    for r in video_records:                      # 최신순
        if r.get("exercise") != exercise:
            continue
        try:
            d = datetime.fromisoformat(r.get("timestamp", "")).date()
        except ValueError:
            continue
        if (today - d).days <= max_age_days:
            return r
    return None


def decide_weight(exercise: str, target_reps: int, sets_history: list[dict[str, Any]],
                  profile: dict[str, Any], video_records: list[dict[str, Any]] | None = None) -> WeightDecision:
    """다음 세션 작업 중량과 그 이유."""
    level = profile.get("level", "beginner")
    inc = _increment(exercise, level)
    rows = [s for s in sets_history if s["exercise"] == exercise]
    sessions = _sessions_by_date(rows)

    if not sessions:
        ratio = START_RATIO_5RM.get(level, START_RATIO_5RM["beginner"])[exercise]
        one_rm = e1rm(ratio * float(profile.get("body_mass_kg", 75.0)), 5)
        w = round_plate(weight_for_reps(one_rm, target_reps, rir=0))
        dec = WeightDecision(exercise, w, target_reps, "start",
                             [f"기록이 없어 체중 {float(profile.get('body_mass_kg', 75.0)):g} kg 기준 보수적인 시작 중량입니다."])
    else:
        last_date, last_rows = sessions[0]
        hit, w_last, reps_last, rpe_last = _session_hit(last_rows, target_reps)
        last = {"date": last_date, "weight_kg": w_last, "reps": reps_last, "rpe": rpe_last}
        if hit:
            dec = WeightDecision(exercise, w_last + inc, target_reps, "increase",
                                 [f"지난 세션({last_date}) {w_last:g} kg × {reps_last}회로 목표 {target_reps}회를 채웠어요 → +{inc:g} kg."],
                                 last=last)
        else:
            prev_miss = False
            if len(sessions) >= 2:
                prev_hit, w_prev, _, _ = _session_hit(sessions[1][1], target_reps)
                prev_miss = (not prev_hit) and abs(w_prev - w_last) < 0.01
            if prev_miss:
                w = round_plate(w_last * DELOAD_RATIO, 2.5)
                dec = WeightDecision(exercise, w, target_reps, "deload",
                                     [f"{w_last:g} kg 에서 두 세션 연속 목표 {target_reps}회를 못 채웠어요 → 10% 낮춰 {w:g} kg 부터 다시."],
                                     last=last)
            else:
                why = f"{reps_last}회" + (f", RPE {rpe_last:g}" if rpe_last is not None else "")
                dec = WeightDecision(exercise, w_last, target_reps, "hold",
                                     [f"지난 세션({last_date}) {w_last:g} kg 에서 {why}로 목표 {target_reps}회에 못 미쳤어요 → 같은 중량 한 번 더."],
                                     last=last)

    # 영상 분석 연결
    vrec = latest_video_record(video_records or [], exercise)
    if vrec:
        checks = [f for f in vrec.get("form_check", []) if f.get("status") == "check"]
        if vrec.get("quality_level") == "poor":
            dec.reasons.append(f"{vrec.get('date_label', '')} 영상은 촬영 각도 때문에 신뢰도가 낮아 중량 판단에 쓰지 않았어요.")
        elif checks:
            if dec.action == "increase":
                dec.weight_kg = dec.last["weight_kg"] if dec.last else dec.weight_kg
                dec.action = "hold_form"
            titles = ", ".join(f["title"] for f in checks)
            dec.reasons.append(f"{vrec.get('date_label', '')} 영상 분석에서 '{titles}' 확인이 나와 증량보다 자세를 먼저 잡아요.")
            dec.cues += [f["tip"] for f in checks]
        else:
            dec.reasons.append(f"{vrec.get('date_label', '')} 영상 분석의 자세 체크가 모두 괜찮았어요.")
    return dec


# --------------------------------------------------------------------------- 진행 상황
def progress_summary(exercise: str, sets_history: list[dict[str, Any]]) -> dict[str, Any]:
    rows = sorted([s for s in sets_history if s["exercise"] == exercise], key=lambda s: (s["date"], s["id"]))
    if not rows:
        return {"exercise": exercise, "name": EXERCISE_KO.get(exercise, exercise), "sessions": 0, "trend": []}
    trend: dict[str, float] = {}
    for s in rows:
        trend[s["date"]] = max(trend.get(s["date"], 0.0), round(e1rm(s["weight_kg"], s["reps"]), 1))
    pts = [{"date": d, "e1rm_kg": v} for d, v in trend.items()]
    best = max(rows, key=lambda s: e1rm(s["weight_kg"], s["reps"]))
    first, last = pts[0]["e1rm_kg"], pts[-1]["e1rm_kg"]
    return {
        "exercise": exercise,
        "name": EXERCISE_KO.get(exercise, exercise),
        "sessions": len(pts),
        "first_date": pts[0]["date"],
        "last_date": pts[-1]["date"],
        "e1rm_first_kg": first,
        "e1rm_last_kg": last,
        "e1rm_change_kg": round(last - first, 1),
        "best_set": {"date": best["date"], "weight_kg": best["weight_kg"], "reps": best["reps"]},
        "trend": pts,
    }
