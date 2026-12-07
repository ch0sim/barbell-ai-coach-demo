"""규칙 기반 한국어 의도 해석 (LLM 이 꺼져 있을 때의 백업 코치).

메시지 하나를 [(도구 이름, 인자), ...] 로 바꾼다. 해석하지 못하면 빈 목록.
"""

from __future__ import annotations

import re
from typing import Any

from core.coach.tools import EXERCISE_ALIASES, normalize_exercise

_ALIAS_RE = "|".join(re.escape(a) for a in sorted(EXERCISE_ALIASES, key=len, reverse=True))
_NUM = r"(\d+(?:\.\d+)?)"


def _goal(text: str) -> str | None:
    if re.search(r"근비대|벌크|몸\s*키|사이즈|보디빌딩|볼륨", text):
        return "hypertrophy"
    if re.search(r"근력|힘\s*(을|이)?\s*(키|늘)|스트렝스|파워|1\s*rm|3대", text, re.I):
        return "strength"
    if re.search(r"건강|다이어트|체력|가볍게", text):
        return "general"
    return None


def _level(text: str) -> str | None:
    if re.search(r"중급", text):
        return "intermediate"
    if re.search(r"초보|초급|입문|처음", text):
        return "beginner"
    return None


def parse_log_segment(seg: str) -> dict[str, Any] | None:
    """'스쿼트 100kg 5x5', '벤치 60키로 8회 3세트 rpe 8' → log_workout 인자."""
    ex = normalize_exercise(seg)
    if ex is None:
        return None
    rest = re.sub(_ALIAS_RE, " ", seg, flags=re.I)
    rpe = None
    m = re.search(r"rpe\s*" + _NUM, rest, re.I)
    if m:
        rpe = float(m.group(1))
        rest = rest[:m.start()] + " " + rest[m.end():]
    sets = reps = weight = None
    m = re.search(r"(\d+)\s*[x×X\*]\s*(\d+)", rest)          # 5x5 = 세트 x 반복
    if m:
        sets, reps = int(m.group(1)), int(m.group(2))
        rest = rest[:m.start()] + " " + rest[m.end():]
    m = re.search(_NUM + r"\s*(kg|킬로|키로|k\b)", rest, re.I)
    if m:
        weight = float(m.group(1))
        rest = rest[:m.start()] + " " + rest[m.end():]
    m = re.search(r"(\d+)\s*(회|개|번|reps?)", rest, re.I)
    if m and reps is None:
        reps = int(m.group(1))
        rest = rest[:m.start()] + " " + rest[m.end():]
    m = re.search(r"(\d+)\s*(세트|set)", rest, re.I)
    if m and sets is None:
        sets = int(m.group(1))
        rest = rest[:m.start()] + " " + rest[m.end():]
    if weight is None:                                   # 단위 없이 숫자만: 가장 큰 숫자를 중량으로
        nums = [float(x) for x in re.findall(_NUM, rest)]
        if nums:
            weight = max(nums)
    if weight is None or reps is None:
        return None
    return {"exercise": ex, "weight_kg": weight, "reps": reps, "sets": sets or 1,
            **({"rpe": rpe} if rpe is not None else {})}


def parse(message: str) -> list[tuple[str, dict[str, Any]]]:
    t = message.strip()
    low = t.lower()
    ex = normalize_exercise(t)
    question = bool(re.search(r"\?|몇|어때|어땠|알려|뭐|어떻게|할까|해야", t))

    # 기능 질문·인사 → 도구 없음 (도움말)
    if re.search(r"(뭐|무엇|어떤\s*것).{0,6}(할\s*수\s*있|해\s*줄\s*수|가능)|기능|도움말|사용법|넌\s*누구", t):
        return []

    # 취소
    if re.search(r"취소|지워|삭제|잘못\s*(적|썼|입력)", t):
        return [("delete_last_log", {})]

    # 루틴 생성
    if re.search(r"루틴|프로그램|분할", t) and re.search(r"짜|만들|추천|바꿔|새로|구성|짤", t):
        m = re.search(r"주\s*(\d)\s*(회|일|번|분할)?|(\d)\s*분할|(\d)\s*일", t)
        days = next((int(g) for g in (m.groups() if m else []) if g and g.isdigit()), 3)
        args: dict[str, Any] = {"days_per_week": days}
        if g := _goal(t):
            args["goal"] = g
        if lv := _level(t):
            args["level"] = lv
        return [("create_routine", args)]

    # 기록 (여러 종목 한 번에 가능)
    if ex and not question:
        segs = re.split(r"[,\n/]|그리고|하고|랑|이랑", t)
        logs = [a for a in (parse_log_segment(s) for s in segs) if a]
        if logs:
            return [("log_workout", a) for a in logs]

    # 프로필
    prof: dict[str, Any] = {}
    if m := re.search(r"(체중|몸무게)\D{0,6}" + _NUM, t):
        prof["body_mass_kg"] = float(m.group(2))
    if m := re.search(r"키\s*(는|가)?\s*" + _NUM, t):
        prof["height_cm"] = float(m.group(2))
    if prof:
        if lv := _level(t):
            prof["level"] = lv
        return [("update_profile", prof)]

    # 영상·자세
    if re.search(r"영상|자세|폼|분석|근육.*(썼|쓰|비율)", t):
        return [("get_video_feedback", {"exercise": ex} if ex else {})]

    # 다음 중량
    if ex and re.search(r"몇\s*(kg|키로|킬로)|무게|중량|증량|올려|올릴|다음", low):
        return [("suggest_next_weight", {"exercise": ex})]

    # 진행 상황
    if re.search(r"성장|늘었|추이|진행|1\s*rm|발전|기록\s*(어때|변화)", low):
        if ex:
            return [("get_progress", {"exercise": ex})]
        return [("get_progress", {"exercise": e}) for e in ("squat", "bench", "deadlift")]

    # 주간 정리
    if re.search(r"이번\s*주|주간|일주일|이번주", t):
        return [("get_weekly_summary", {})]

    # 오늘 계획
    if re.search(r"오늘|뭐\s*(해|하|할)|다음\s*운동|계획|스케줄|루틴\s*(보여|알려|뭐)", t):
        return [("get_today_plan", {})]

    # 최근 기록
    if re.search(r"최근|기록|지난|히스토리", t):
        return [("get_recent_workouts", {"exercise": ex} if ex else {})]

    return []


HELP_TEXT = (
    "이렇게 말해 보세요:\n"
    "- **주 3회 근력 루틴 짜줘** — 루틴 만들기\n"
    "- **오늘 뭐 해?** — 오늘 할 운동과 추천 중량\n"
    "- **스쿼트 100kg 5x5 했어** — 기록 (5x5 = 5세트 5회)\n"
    "- **방금 영상 자세 어땠어?** — 영상 근골격 분석 결과\n"
    "- **벤치 다음엔 몇 kg?** — 기록 + 영상으로 다음 중량 계산\n"
    "- **이번 주 정리해줘** / **스쿼트 얼마나 늘었어?**"
)
