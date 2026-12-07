"""AI 코치 도구 모음.

LLM(또는 규칙 기반 코치)은 여기 있는 함수만 불러서 기록을 읽고 쓴다. 모든 숫자는 이 함수들이 계산한다.
각 도구는 dict 결과를 돌려주고, format_ko() 가 그 결과를 한국어 문장으로 바꾼다
(LLM 이 없거나 LLM 답변이 숫자 가드에 걸렸을 때 그대로 보여 준다).
"""

from __future__ import annotations

import re
from datetime import date, timedelta
from typing import Any, Callable

from core.coach import program as P
from core.coach.store import CoachStore

EX_ENUM = list(P.EXERCISE_KO)

# 한국어·영어 별칭 → 종목 ID (긴 별칭부터 매칭)
EXERCISE_ALIASES: dict[str, str] = {
    "오버헤드프레스": "ohp", "오버헤드 프레스": "ohp", "밀리터리프레스": "ohp", "밀리터리 프레스": "ohp",
    "숄더프레스": "ohp", "숄더 프레스": "ohp", "오버헤드": "ohp", "밀프": "ohp", "ohp": "ohp",
    "벤치프레스": "bench", "벤치 프레스": "bench", "벤치": "bench", "bench": "bench",
    "데드리프트": "deadlift", "데드": "deadlift", "deadlift": "deadlift",
    "바벨로우": "row", "바벨 로우": "row", "벤트오버로우": "row", "로우": "row", "row": "row",
    "스쿼트": "squat", "스쿼": "squat", "squat": "squat",
}


def normalize_exercise(x: Any) -> str | None:
    if x is None:
        return None
    s = str(x).strip().lower()
    if s in P.EXERCISE_KO:
        return s
    for alias in sorted(EXERCISE_ALIASES, key=len, reverse=True):
        if alias in s:
            return EXERCISE_ALIASES[alias]
    return None


def _num(x: Any, default: float | None = None) -> float | None:
    if x is None or x == "":
        return default
    if isinstance(x, (int, float)):
        return float(x)
    m = re.search(r"-?\d+(?:\.\d+)?", str(x))
    return float(m.group()) if m else default


def _ex_param(desc: str = "종목") -> dict[str, Any]:
    return {"type": "string", "enum": EX_ENUM,
            "description": f"{desc}. squat=스쿼트, deadlift=데드리프트, bench=벤치프레스, ohp=오버헤드프레스, row=바벨 로우"}


TOOL_SPECS: list[dict[str, Any]] = [
    {"type": "function", "function": {
        "name": "log_workout",
        "description": "사용자가 이미 한 운동 세트를 기록한다. '벤치 60kg 5x5 했어' 같은 말에 쓴다. 5x5 는 5세트 5회.",
        "parameters": {"type": "object", "properties": {
            "exercise": _ex_param(),
            "weight_kg": {"type": "number", "description": "중량 kg (빈 봉 포함)"},
            "reps": {"type": "integer", "description": "세트당 반복 수"},
            "sets": {"type": "integer", "description": "세트 수, 모르면 1"},
            "rpe": {"type": "number", "description": "체감 강도 RPE 1~10, 말하지 않았으면 생략"},
            "note": {"type": "string", "description": "메모, 없으면 생략"},
        }, "required": ["exercise", "weight_kg", "reps"]}}},
    {"type": "function", "function": {
        "name": "get_today_plan",
        "description": "오늘(다음에) 할 운동 계획과 종목별 추천 중량을 가져온다. '오늘 뭐 해?' 에 쓴다.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "create_routine",
        "description": "새 주간 루틴을 만들어 저장한다. '주 3회 루틴 짜줘' 에 쓴다.",
        "parameters": {"type": "object", "properties": {
            "days_per_week": {"type": "integer", "description": "주당 운동 횟수 2~4"},
            "goal": {"type": "string", "enum": ["strength", "hypertrophy", "general"],
                     "description": "strength=근력, hypertrophy=근비대, general=건강"},
            "level": {"type": "string", "enum": ["beginner", "intermediate"], "description": "초급/중급, 모르면 생략"},
        }, "required": ["days_per_week"]}}},
    {"type": "function", "function": {
        "name": "get_recent_workouts",
        "description": "최근 운동 기록을 조회한다.",
        "parameters": {"type": "object", "properties": {
            "exercise": _ex_param("특정 종목만 볼 때"),
            "days": {"type": "integer", "description": "최근 며칠, 기본 14"},
        }}}},
    {"type": "function", "function": {
        "name": "get_progress",
        "description": "한 종목의 성장 추이(추정 1RM 변화, 최고 세트)를 가져온다.",
        "parameters": {"type": "object", "properties": {"exercise": _ex_param()}, "required": ["exercise"]}}},
    {"type": "function", "function": {
        "name": "get_video_feedback",
        "description": "사용자가 올린 운동 영상의 근골격 분석 결과(자세 체크, 근육별 부담 비율, 신뢰도)를 가져온다. 자세·폼·영상 질문에 쓴다.",
        "parameters": {"type": "object", "properties": {"exercise": _ex_param("특정 종목만 볼 때")}}}},
    {"type": "function", "function": {
        "name": "suggest_next_weight",
        "description": "다음 세션 작업 중량을 기록과 영상 분석으로 계산한다. '다음엔 몇 kg?', '무게 올려도 돼?', '증량해도 될까?' 에 쓴다.",
        "parameters": {"type": "object", "properties": {"exercise": _ex_param()}, "required": ["exercise"]}}},
    {"type": "function", "function": {
        "name": "get_weekly_summary",
        "description": "이번 주(월요일부터) 운동 횟수, 종목별 세트·볼륨, 부위별 세트 수를 정리한다.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "update_profile",
        "description": "사용자 키·체중·수준·목표를 저장한다.",
        "parameters": {"type": "object", "properties": {
            "height_cm": {"type": "number"}, "body_mass_kg": {"type": "number"},
            "level": {"type": "string", "enum": ["beginner", "intermediate"]},
            "goal": {"type": "string", "enum": ["strength", "hypertrophy", "general"]},
        }}}},
    {"type": "function", "function": {
        "name": "delete_last_log",
        "description": "가장 최근에 기록한 세트를 지운다. '방금 거 취소/잘못 적었어' 에 쓴다.",
        "parameters": {"type": "object", "properties": {}}}},
]
TOOL_NAMES = [t["function"]["name"] for t in TOOL_SPECS]


class CoachTools:
    def __init__(self, store: CoachStore, video_loader: Callable[[], list[dict[str, Any]]] | None = None,
                 today: Callable[[], date] = date.today):
        self.store = store
        self._video_loader = video_loader or (lambda: [])
        self._today = today

    # ------------------------------------------------------------------ 공통
    def video_records(self) -> list[dict[str, Any]]:
        try:
            return list(self._video_loader())
        except Exception:
            return []

    def call(self, name: str, args: dict[str, Any] | None) -> dict[str, Any]:
        args = dict(args or {})
        fn = getattr(self, f"t_{name}", None)
        if fn is None or name not in TOOL_NAMES:
            return {"ok": False, "error": f"알 수 없는 도구: {name}"}
        try:
            return fn(**args)
        except TypeError as e:
            return {"ok": False, "error": f"도구 인자 오류: {e}"}

    def _need_exercise(self, exercise: Any) -> str | dict[str, Any]:
        ex = normalize_exercise(exercise)
        if ex is None:
            return {"ok": False, "error": "종목을 알 수 없어요. 스쿼트·데드리프트·벤치프레스·오버헤드프레스·바벨 로우 중에서 말해 주세요."}
        return ex

    def _prescription(self, exercise: str) -> tuple[int, int] | None:
        """현재 루틴에서 이 종목의 (세트, 반복). 첫 등장 기준."""
        r = self.store.active_routine()
        if r:
            for s in r["sessions"]:
                for it in s["items"]:
                    if it["exercise"] == exercise:
                        return int(it["sets"]), int(it["reps"])
        return None

    def _target_reps(self, exercise: str) -> int:
        p = self._prescription(exercise)
        return p[1] if p else 5

    # ------------------------------------------------------------------ 도구
    def t_log_workout(self, exercise: Any = None, weight_kg: Any = None, reps: Any = None, sets: Any = 1,
                      rpe: Any = None, note: str = "", **_: Any) -> dict[str, Any]:
        ex = self._need_exercise(exercise)
        if isinstance(ex, dict):
            return ex
        w, r, s = _num(weight_kg), _num(reps), _num(sets, 1.0)
        if w is None or r is None or w <= 0 or r <= 0:
            return {"ok": False, "error": "중량(kg)과 반복 수가 필요해요. 예: '스쿼트 100kg 5회 3세트'"}
        rp = _num(rpe)
        r, s = int(r), int(max(1, s or 1))
        swapped = False
        presc = self._prescription(ex)                 # '5x3' 처럼 세트·반복 순서가 애매하면 루틴 처방에 맞춘다
        if presc and (s, r) != presc and (r, s) == presc:
            r, s, swapped = s, r, True
        rec = self.store.add_sets(ex, w, r, s, rp, note or "", self._today().isoformat())
        pr = P.progress_summary(ex, self.store.list_sets(ex, limit=500))
        return {"ok": True, "logged": {**rec, "name": P.EXERCISE_KO[ex]},
                "e1rm_kg": round(P.e1rm(w, r), 1), "swapped_to_prescription": swapped,
                "is_best": pr["best_set"]["weight_kg"] == w and pr["best_set"]["reps"] == r and pr["sessions"] > 1}

    def t_get_today_plan(self, **_: Any) -> dict[str, Any]:
        routine = self.store.active_routine()
        if not routine:
            return {"ok": False, "error": "아직 루틴이 없어요. '주 3회 루틴 짜줘'처럼 먼저 루틴을 만들어 주세요."}
        idx, done_today = P.next_session_index(routine, self.store.training_dates(), self._today().isoformat())
        session = routine["sessions"][idx]
        history = self.store.list_sets(limit=1000)
        today = self._today().isoformat()
        done_rows = [h for h in history if h["date"] == today]
        history = [h for h in history if h["date"] != today]       # 오늘 한 것은 오늘 처방 계산에서 제외
        profile = self.store.get_profile()
        vids = self.video_records()
        items = []
        for it in session["items"]:
            d = P.decide_weight(it["exercise"], int(it["reps"]), history, profile, vids)
            done = [{"weight_kg": h["weight_kg"], "reps": h["reps"], "sets": h["sets"]}
                    for h in done_rows if h["exercise"] == it["exercise"]]
            items.append({**it, "weight_kg": d.weight_kg, "action": d.action, "reasons": d.reasons, "cues": d.cues,
                          "done_today": done})
        return {"ok": True, "routine_title": routine["title"], "session_label": session["label"],
                "session_title": session["title"], "done_today": done_today, "items": items}

    def t_create_routine(self, days_per_week: Any = 3, goal: Any = None, level: Any = None, **_: Any) -> dict[str, Any]:
        profile = self.store.get_profile()
        d = int(_num(days_per_week, 3) or 3)
        goal = goal if goal in P.GOAL_KO else profile.get("goal", "strength")
        level = level if level in P.LEVEL_KO else profile.get("level", "beginner")
        plan = P.build_routine(d, goal, level)
        saved = self.store.save_routine(plan, self._today().isoformat())
        self.store.update_profile(days_per_week=plan["days_per_week"], goal=goal, level=level)
        history = self.store.list_sets(limit=1000)
        vids = self.video_records()
        for s in saved["sessions"]:
            for it in s["items"]:
                it["weight_kg"] = P.decide_weight(it["exercise"], int(it["reps"]), history, profile, vids).weight_kg
        return {"ok": True, "routine": saved}

    def t_get_recent_workouts(self, exercise: Any = None, days: Any = 14, **_: Any) -> dict[str, Any]:
        ex = normalize_exercise(exercise) if exercise else None
        n = int(_num(days, 14) or 14)
        since = (self._today() - timedelta(days=n)).isoformat()
        rows = self.store.list_sets(ex, since=since, limit=60)
        return {"ok": True, "days": n, "exercise": ex,
                "rows": [{"date": r["date"], "exercise": r["exercise"], "name": P.EXERCISE_KO.get(r["exercise"], r["exercise"]),
                          "weight_kg": r["weight_kg"], "reps": r["reps"], "sets": r["sets"], "rpe": r["rpe"]} for r in rows]}

    def t_get_progress(self, exercise: Any = None, **_: Any) -> dict[str, Any]:
        ex = self._need_exercise(exercise)
        if isinstance(ex, dict):
            return ex
        return {"ok": True, **P.progress_summary(ex, self.store.list_sets(ex, limit=1000))}

    def t_get_video_feedback(self, exercise: Any = None, **_: Any) -> dict[str, Any]:
        ex = normalize_exercise(exercise) if exercise else None
        recs = [r for r in self.video_records() if ex is None or r.get("exercise") == ex]
        if not recs:
            return {"ok": False, "error": "저장된 영상 분석이 없어요. 분석 화면에서 영상을 분석한 뒤 '현재 분석 결과 저장'을 누르거나, "
                                          "이 화면의 '방금 분석한 영상 코치에게 보내기'를 눌러 주세요."}
        r = recs[0]
        groups = sorted(r.get("by_group_pct", {}).items(), key=lambda kv: -kv[1])[:4]
        try:
            from core.reporting.simple_summary import GROUP_EASY
        except Exception:
            GROUP_EASY = {}
        return {"ok": True, "date": r.get("date_label", ""), "exercise": r.get("exercise"),
                "name": r.get("exercise_name", P.EXERCISE_KO.get(r.get("exercise", ""), "")),
                "load_kg": r.get("load_kg"), "reps": r.get("reps"),
                "quality_level": r.get("quality_level"), "side_view_score": r.get("side_view_score"),
                "muscle_share_pct": [{"muscle": GROUP_EASY.get(g, g), "pct": v} for g, v in groups],
                "form_check": r.get("form_check", []),
                "has_form_check": "form_check" in r}

    def t_suggest_next_weight(self, exercise: Any = None, **_: Any) -> dict[str, Any]:
        ex = self._need_exercise(exercise)
        if isinstance(ex, dict):
            return ex
        d = P.decide_weight(ex, self._target_reps(ex), self.store.list_sets(limit=1000),
                            self.store.get_profile(), self.video_records())
        return {"ok": True, **d.to_dict()}

    def t_get_weekly_summary(self, **_: Any) -> dict[str, Any]:
        today = self._today()
        monday = today - timedelta(days=today.weekday())
        rows = self.store.list_sets(since=monday.isoformat(), limit=500)
        by_ex: dict[str, dict[str, float]] = {}
        muscles: dict[str, int] = {}
        for r in rows:
            e = by_ex.setdefault(r["exercise"], {"sets": 0, "volume_kg": 0.0})
            e["sets"] += r["sets"]
            e["volume_kg"] += r["weight_kg"] * r["reps"] * r["sets"]
            for m in P.EXERCISE_MUSCLES.get(r["exercise"], []):
                muscles[m] = muscles.get(m, 0) + r["sets"]
        routine = self.store.active_routine()
        planned = routine["days_per_week"] if routine else None
        return {"ok": True, "week_start": monday.isoformat(), "sessions_done": len({r["date"] for r in rows}),
                "sessions_planned": planned,
                "by_exercise": [{"exercise": k, "name": P.EXERCISE_KO.get(k, k), "sets": int(v["sets"]),
                                 "volume_kg": round(v["volume_kg"])} for k, v in by_ex.items()],
                "sets_by_muscle": dict(sorted(muscles.items(), key=lambda kv: -kv[1])),
                "total_volume_kg": round(sum(v["volume_kg"] for v in by_ex.values()))}

    def t_update_profile(self, height_cm: Any = None, body_mass_kg: Any = None, level: Any = None,
                         goal: Any = None, **_: Any) -> dict[str, Any]:
        prof = self.store.update_profile(
            height_cm=_num(height_cm), body_mass_kg=_num(body_mass_kg),
            level=level if level in P.LEVEL_KO else None, goal=goal if goal in P.GOAL_KO else None,
        )
        return {"ok": True, "profile": prof}

    def t_delete_last_log(self, **_: Any) -> dict[str, Any]:
        row = self.store.delete_last_set()
        if row is None:
            return {"ok": False, "error": "지울 기록이 없어요."}
        return {"ok": True, "deleted": {"date": row["date"], "name": P.EXERCISE_KO.get(row["exercise"], row["exercise"]),
                                        "weight_kg": row["weight_kg"], "reps": row["reps"], "sets": row["sets"]}}


# =========================================================================== 한국어 결과 문장
ACTION_KO = {"start": "시작", "increase": "증량", "hold": "유지", "deload": "디로드", "hold_form": "자세 우선 유지"}


def _kg(x: float) -> str:
    return f"{x:g} kg"


def format_ko(name: str, res: dict[str, Any]) -> str:
    if not res.get("ok"):
        return res.get("error", "처리하지 못했어요.")

    if name == "log_workout":
        L = res["logged"]
        s = f"**{L['name']} {_kg(L['weight_kg'])} × {L['reps']}회 × {L['sets']}세트** 기록했어요"
        if L.get("rpe") is not None:
            s += f" (RPE {L['rpe']:g})"
        s += f". 추정 1RM은 **{res['e1rm_kg']:g} kg** 입니다."
        if res.get("swapped_to_prescription"):
            s += " (세트·반복 순서는 루틴 처방에 맞춰 읽었어요. 다르면 '방금 거 취소' 후 다시 말해 주세요.)"
        if res.get("is_best"):
            s += " 지금까지 기록 중 최고 세트예요! 🎉"
        return s

    if name == "get_today_plan":
        head = f"오늘 세션: **{res['session_title']}** ({res['routine_title']})"
        if res.get("done_today"):
            head += " — 오늘 기록이 있어요. 남은 종목을 확인하세요."
        lines = [head]
        for it in res["items"]:
            done = it.get("done_today") or []
            mark = ""
            if done:
                mark = " · ✓ 오늘 완료 (" + ", ".join(f"{d['weight_kg']:g} kg × {d['reps']}회 × {d['sets']}세트" for d in done) + ")"
            lines.append(f"- **{it['name']}** {_kg(it['weight_kg'])} × {it['reps']}회 × {it['sets']}세트 "
                         f"· {ACTION_KO.get(it['action'], it['action'])}{mark}")
            if done:
                continue
            for rsn in it["reasons"]:
                lines.append(f"    - {rsn}")
            for c in it["cues"]:
                lines.append(f"    - 💡 {c}")
        return "\n".join(lines)

    if name == "create_routine":
        r = res["routine"]
        lines = [f"새 루틴을 만들었어요: **{r['title']}** · 요일 예시: {' · '.join(r['schedule'])}"]
        for s in r["sessions"]:
            items = ", ".join(f"{it['name']} {it['sets']}×{it['reps']} ({_kg(it['weight_kg'])})" for it in s["items"])
            lines.append(f"- **{s['title']}**: {items}")
        lines.append("세션은 순서대로 돌아가고, 중량은 기록에 맞춰 자동으로 올라가요.")
        return "\n".join(lines)

    if name == "get_recent_workouts":
        rows = res["rows"]
        if not rows:
            return f"최근 {res['days']}일 동안 기록이 없어요."
        lines = [f"최근 {res['days']}일 기록 ({len(rows)}건)"]
        for r in rows[:12]:
            rpe = f" · RPE {r['rpe']:g}" if r.get("rpe") is not None else ""
            lines.append(f"- {r['date']} {r['name']} {_kg(r['weight_kg'])} × {r['reps']}회 × {r['sets']}세트{rpe}")
        return "\n".join(lines)

    if name == "get_progress":
        if not res.get("sessions"):
            return f"{res['name']} 기록이 아직 없어요."
        b = res["best_set"]
        return (f"**{res['name']}** {res['first_date']} ~ {res['last_date']} ({res['sessions']}세션): "
                f"추정 1RM **{res['e1rm_first_kg']:g} → {res['e1rm_last_kg']:g} kg ({res['e1rm_change_kg']:+g} kg)**. "
                f"최고 세트는 {b['date']} {_kg(b['weight_kg'])} × {b['reps']}회입니다.")

    if name == "get_video_feedback":
        q = {"ok": "좋음", "caution": "주의", "poor": "낮음"}.get(res.get("quality_level") or "", "정보 없음")
        lines = [f"**{res['date']} {res['name']} {res['load_kg']:g} kg · {res['reps']}회 영상 분석** (측정 신뢰도: {q})"]
        if res["muscle_share_pct"]:
            lines.append("- 근육별 부담 비율(힘×시간, 모델 추정): " +", ".join(f"{m['muscle']} {m['pct']:.0f}%" for m in res["muscle_share_pct"]))
        icon = {"good": "✓", "check": "!", "info": "i"}
        for f in res["form_check"]:
            lines.append(f"- {icon.get(f['status'], '·')} **{f['title']}**: {f['value']}")
            if f["status"] == "check":
                lines.append(f"    - 💡 {f['tip']}")
        if not res.get("has_form_check"):
            lines.append("- 이 기록은 자세 체크 저장 기능 이전에 저장돼 자세 항목이 없어요. 영상을 다시 저장하면 함께 보여 드려요.")
        if res.get("quality_level") == "poor":
            lines.append("- 촬영 각도 때문에 근육 비율은 믿기 어려워요. 정측면 90°에서 다시 찍어 주세요.")
        return "\n".join(lines)

    if name == "suggest_next_weight":
        lines = [f"다음 **{res['name']}** 추천: **{_kg(res['weight_kg'])} × {res['target_reps']}회** "
                 f"({ACTION_KO.get(res['action'], res['action'])})"]
        lines += [f"- {r}" for r in res["reasons"]]
        lines += [f"- 💡 {c}" for c in res["cues"]]
        return "\n".join(lines)

    if name == "get_weekly_summary":
        planned = f" / 계획 {res['sessions_planned']}회" if res.get("sessions_planned") else ""
        lines = [f"이번 주({res['week_start']}~) 운동 **{res['sessions_done']}회**{planned}, 총 볼륨 {res['total_volume_kg']:,} kg"]
        for e in res["by_exercise"]:
            lines.append(f"- {e['name']}: {e['sets']}세트 · 볼륨 {e['volume_kg']:,} kg")
        if res["sets_by_muscle"]:
            lines.append("- 부위별 세트(주동근 기준): " + ", ".join(f"{k} {v}" for k, v in res["sets_by_muscle"].items()))
        if not res["by_exercise"]:
            lines.append("- 이번 주 기록이 아직 없어요.")
        return "\n".join(lines)

    if name == "update_profile":
        p = res["profile"]
        return (f"프로필을 저장했어요: 키 {p['height_cm']:g} cm, 체중 {p['body_mass_kg']:g} kg, "
                f"{P.LEVEL_KO.get(p['level'], p['level'])}, 목표 {P.GOAL_KO.get(p['goal'], p['goal'])}.")

    if name == "delete_last_log":
        d = res["deleted"]
        return f"{d['date']} {d['name']} {_kg(d['weight_kg'])} × {d['reps']}회 × {d['sets']}세트 기록을 지웠어요."

    return str(res)
