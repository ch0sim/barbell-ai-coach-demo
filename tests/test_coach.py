"""AI 코치: 규칙 해석, 증량 규칙, 영상 연결, 숫자 가드, 에이전트 안전망."""

from __future__ import annotations

from datetime import date, datetime, timedelta

import pytest

from core.coach import program as P
from core.coach.agent import CoachAgent, unsupported_numbers
from core.coach.demo import seed_demo_logs
from core.coach.rule_agent import parse, parse_log_segment
from core.coach.store import CoachStore
from core.coach.tools import CoachTools, format_ko, normalize_exercise

TODAY = date(2026, 11, 30)          # 월요일


@pytest.fixture
def store(tmp_path):
    return CoachStore(tmp_path / "coach.db")


def make_tools(store, videos=None):
    return CoachTools(store, video_loader=lambda: videos or [], today=lambda: TODAY)


# --------------------------------------------------------------------------- 규칙 해석
@pytest.mark.parametrize("text,expect", [
    ("스쿼트 100kg 5x5 했어", {"exercise": "squat", "weight_kg": 100.0, "sets": 5, "reps": 5}),
    ("벤치 60키로 8회 3세트 rpe 8", {"exercise": "bench", "weight_kg": 60.0, "reps": 8, "sets": 3, "rpe": 8.0}),
    ("오버헤드프레스 40kg 5회", {"exercise": "ohp", "weight_kg": 40.0, "reps": 5, "sets": 1}),
    ("데드 140 3x5", {"exercise": "deadlift", "weight_kg": 140.0, "sets": 3, "reps": 5}),
])
def test_parse_log_segment(text, expect):
    got = parse_log_segment(text)
    for k, v in expect.items():
        assert got[k] == v


def test_parse_multiple_and_intents():
    calls = parse("스쿼트 100kg 5x5, 벤치 60kg 3x8 했어")
    assert [c[0] for c in calls] == ["log_workout", "log_workout"]
    assert calls[1][1]["exercise"] == "bench"
    assert parse("주 4회 근비대 루틴 짜줘") == [("create_routine", {"days_per_week": 4, "goal": "hypertrophy"})]
    assert parse("오늘 뭐 해?")[0][0] == "get_today_plan"
    assert parse("벤치 다음엔 몇 kg?") == [("suggest_next_weight", {"exercise": "bench"})]
    assert parse("방금 영상 자세 어땠어?")[0][0] == "get_video_feedback"
    assert parse("이번 주 정리해줘")[0][0] == "get_weekly_summary"
    assert parse("방금 거 취소해줘")[0][0] == "delete_last_log"
    assert normalize_exercise("밀리터리 프레스") == "ohp"


# --------------------------------------------------------------------------- 증량 규칙
def _log(store, ex, w, reps, sets, day, rpe=None):
    store.add_sets(ex, w, reps, sets, rpe, "", day)


def test_progression_increase_hold_deload(store):
    prof = store.get_profile()
    _log(store, "squat", 80, 5, 3, "2026-11-20")
    d = P.decide_weight("squat", 5, store.list_sets(), prof)
    assert d.action == "increase" and d.weight_kg == 85.0

    _log(store, "squat", 85, 4, 3, "2026-11-23", rpe=9.5)
    d = P.decide_weight("squat", 5, store.list_sets(), prof)
    assert d.action == "hold" and d.weight_kg == 85.0

    _log(store, "squat", 85, 3, 3, "2026-11-26", rpe=10)
    d = P.decide_weight("squat", 5, store.list_sets(), prof)
    assert d.action == "deload" and d.weight_kg == pytest.approx(P.round_plate(85 * 0.9))


def test_rpe_too_high_blocks_increase(store):
    _log(store, "bench", 60, 5, 3, "2026-11-27", rpe=9.5)
    d = P.decide_weight("bench", 5, store.list_sets(), store.get_profile())
    assert d.action == "hold"


def test_start_weight_without_history(store):
    d = P.decide_weight("bench", 5, [], {"level": "beginner", "body_mass_kg": 80.0})
    assert d.action == "start" and 20.0 <= d.weight_kg <= 40.0 and d.weight_kg % 2.5 == 0


def _video(ex, status, quality="ok", days_ago=1):
    ts = datetime.combine(date.today() - timedelta(days=days_ago), datetime.min.time()).isoformat()
    return {"exercise": ex, "timestamp": ts, "date_label": ts[:10], "quality_level": quality,
            "form_check": [{"key": "lean_drift", "title": "후반 자세 변화", "status": status,
                            "value": "상체가 8.0° 더 숙여졌어요.", "tip": "중량을 조금 줄여 보세요."}]}


def test_video_form_check_holds_increase(store):
    _log(store, "squat", 80, 5, 3, date.today().isoformat())
    prof = store.get_profile()
    d = P.decide_weight("squat", 5, store.list_sets(), prof, [_video("squat", "check")])
    assert d.action == "hold_form" and d.weight_kg == 80.0 and d.cues
    d = P.decide_weight("squat", 5, store.list_sets(), prof, [_video("squat", "check", quality="poor")])
    assert d.action == "increase"                       # 신뢰도 낮은 영상은 판단에 안 씀
    d = P.decide_weight("squat", 5, store.list_sets(), prof, [_video("squat", "good")])
    assert d.action == "increase"


# --------------------------------------------------------------------------- 도구·루틴
def test_routine_and_today_plan(store):
    t = make_tools(store)
    assert not t.call("get_today_plan", {})["ok"]
    r = t.call("create_routine", {"days_per_week": 3})
    assert r["ok"] and len(r["routine"]["sessions"]) == 2
    plan = t.call("get_today_plan", {})
    assert plan["ok"] and plan["session_label"] == "A" and not plan["done_today"]
    t.call("log_workout", {"exercise": "스쿼트", "weight_kg": 60, "reps": 5, "sets": 3})
    plan = t.call("get_today_plan", {})
    assert plan["done_today"] and plan["session_label"] == "A"   # 오늘 한 세션은 그대로 표시
    assert "기록했어요" in format_ko("log_workout", t.call("log_workout", {"exercise": "bench", "weight_kg": 40, "reps": 5}))


def test_ambiguous_sets_reps_follow_prescription(store):
    t = make_tools(store)
    t.call("create_routine", {"days_per_week": 3})          # 스쿼트 처방 3세트 × 5회
    r = t.call("log_workout", {"exercise": "squat", "weight_kg": 85, "reps": 3, "sets": 5})   # '5x3'
    assert r["swapped_to_prescription"] and r["logged"]["reps"] == 5 and r["logged"]["sets"] == 3
    plan = t.call("get_today_plan", {})
    sq = next(i for i in plan["items"] if i["exercise"] == "squat")
    assert sq["done_today"] and "오늘 완료" in format_ko("get_today_plan", plan)


def test_pain_message_gets_safety_note(store):
    r = CoachAgent(make_tools(store)).run("허리가 좀 뻐근한데 오늘 데드 해도 돼?")
    assert r.reply.startswith("⚠️") and "상담" in r.reply


def test_bad_tool_args_do_not_crash(store):
    t = make_tools(store)
    assert not t.call("log_workout", {"exercise": "줄넘기", "weight_kg": 10, "reps": 5})["ok"]
    assert not t.call("log_workout", {"exercise": "squat"})["ok"]
    assert not t.call("no_such_tool", {})["ok"]
    assert not t.call("get_progress", {"exercise": "squat", "bogus": 1}) is None


def test_demo_story_deload(store):
    n = seed_demo_logs(store, TODAY)
    assert n > 20
    t = make_tools(store)
    d = t.call("suggest_next_weight", {"exercise": "squat"})
    assert d["action"] == "deload"                        # 95 kg 두 번 막힘 → 디로드
    assert t.call("suggest_next_weight", {"exercise": "bench"})["action"] == "increase"


# --------------------------------------------------------------------------- 숫자 가드·에이전트
def test_number_guard():
    src = ['{"weight_kg": 85.0, "reps": 5, "e1rm_kg": 99.2}']
    assert unsupported_numbers("다음엔 **85 kg × 5회**, 추정 1RM 99 kg", src) == []
    assert unsupported_numbers("다음엔 92.5 kg 으로 올리세요", src) == [92.5]


class FakeLLM:
    def __init__(self, replies):
        self.replies = list(replies)

    def chat(self, messages, tools=None):
        return self.replies.pop(0)


def test_agent_safety_net_logs_when_llm_skips_tool(store):
    agent = CoachAgent(make_tools(store), FakeLLM([{"content": "좋아요! 기록했어요 💪"}]))
    r = agent.run("스쿼트 100kg 5x5 했어")
    assert r.mode == "llm+rule" and store.list_sets()[0]["weight_kg"] == 100.0


def test_agent_tool_call_and_guard(store):
    tools = make_tools(store)
    call = {"content": "", "tool_calls": [{"function": {"name": "log_workout",
                                                         "arguments": {"exercise": "bench", "weight_kg": 60, "reps": 5, "sets": 3}}}]}
    ok = CoachAgent(tools, FakeLLM([call, {"content": "벤치 **60 kg × 5회 × 3세트** 저장했어요."}])).run("벤치 60 5x3")
    assert ok.mode == "llm" and ok.tool_calls[0]["result"]["ok"]
    bad = CoachAgent(tools, FakeLLM([call, {"content": "저장! 다음엔 72.5 kg 하세요."}])).run("벤치 60 5x3")
    assert bad.mode == "llm+rule" and "72.5" in bad.note and "72.5" not in bad.reply


def test_fast_mode_uses_one_llm_call(store):
    call = {"content": "", "tool_calls": [{"function": {"name": "create_routine", "arguments": {"days_per_week": 3}}}]}
    llm = FakeLLM([call])                                    # 두 번째 호출이 있으면 pop 에서 IndexError
    r = CoachAgent(make_tools(store), llm, fast=True).run("주 3회 루틴 짜줘")
    assert r.mode == "llm-fast" and "루틴" in r.reply and not llm.replies


def test_safety_net_for_read_requests_and_help(store):
    seed_demo_logs(store, TODAY)
    r = CoachAgent(make_tools(store), FakeLLM([{"content": "음… 잘 모르겠어요"}])).run("벤치 다음엔 몇 kg?")
    assert r.mode == "llm+rule" and r.tool_calls[0]["name"] == "suggest_next_weight"
    assert parse("안녕! 넌 뭐 할 수 있어?") == []


def test_agent_falls_back_when_llm_errors(store):
    class Boom:
        def chat(self, *a, **k):
            raise ConnectionError("down")
    r = CoachAgent(make_tools(store), Boom()).run("주 3회 루틴 짜줘")
    assert r.mode == "rule" and "실패" in r.note and store.active_routine() is not None
