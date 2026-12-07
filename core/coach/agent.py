"""AI 코치 대화 한 턴 실행.

흐름
1. 로컬 LLM(Ollama)이 켜져 있으면: LLM 이 도구를 골라 부르고(최대 4번), 도구 결과로 답을 쓴다.
2. 숫자 가드: 답변의 숫자가 도구 결과·사용자 메시지에 없는 값이면 LLM 답을 버리고 계산 결과 문장으로 바꾼다.
3. 안전망: LLM 이 기록 같은 '쓰기' 요청에 도구를 안 불렀으면 규칙 기반으로 실제 기록한다
   (작은 모델이 "기록했어요"라고만 말하고 저장은 안 하는 일을 막음).
4. LLM 이 꺼져 있거나 오류면 규칙 기반 코치로 답한다.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from core.coach import program as P
from core.coach import rule_agent
from core.coach.llm import OllamaChat
from core.coach.tools import TOOL_SPECS, CoachTools, format_ko

WRITE_TOOLS = {"log_workout", "create_routine", "delete_last_log", "update_profile"}
MAX_TOOL_ROUNDS = 4
_NUM_RE = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")
PAIN_RE = re.compile(r"아프|아파|통증|뻐근|결리|결림|시큰|저리|찌릿|다쳤|부상|삐끗|담\s*걸")
PAIN_NOTE = ("⚠️ 통증이 있으면 그 부위에 부담이 큰 종목은 오늘 쉬거나 가볍게만 하세요. "
             "날카로운 통증·저림이 있거나 며칠 넘게 계속되면 운동을 멈추고 의사·물리치료사와 상담하세요. "
             "(이 앱은 의학적 판단을 하지 않아요)")


@dataclass
class TurnResult:
    reply: str
    mode: str                                  # llm | rule | llm+rule
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    note: str = ""                             # 가드·오류 안내 (UI 에 작게 표시)


def _numbers(text: str) -> list[float]:
    out = []
    for m in _NUM_RE.findall(text or ""):
        try:
            out.append(float(m.replace(",", "")))
        except ValueError:
            pass
    return out


def unsupported_numbers(reply: str, sources: list[str]) -> list[float]:
    """답변 숫자 중 근거(도구 결과·사용자 메시지·시스템 문맥)에 없는 값."""
    allowed = set()
    for s in sources:
        allowed.update(_numbers(s))
    bad = []
    for x in _numbers(reply):
        if x.is_integer() and 0 <= x <= 10:        # 목록 번호·세트 수 같은 작은 정수는 통과
            continue
        if any(abs(x - a) <= max(0.5, 0.01 * abs(a)) for a in allowed):
            continue
        bad.append(x)
    return bad


def _system_prompt(tools: CoachTools) -> str:
    p = tools.store.get_profile()
    r = tools.store.active_routine()
    routine = r["title"] if r else "아직 없음"
    return (
        "너는 웨이트 트레이닝 초·중급자를 돕는 한국어 AI 코치다.\n"
        f"오늘 날짜: {date.today().isoformat()}. 사용자: 키 {p['height_cm']:g}cm, 체중 {p['body_mass_kg']:g}kg, "
        f"{P.LEVEL_KO.get(p['level'], p['level'])}, 목표 {P.GOAL_KO.get(p['goal'], p['goal'])}. 현재 루틴: {routine}.\n"
        "도구 고르는 법 (말 → 도구):\n"
        "- '스쿼트 100kg 5x5 했어', '벤치 60에 8개 3세트 함' → log_workout (종목마다 한 번씩. 5x5 = 5세트 5회)\n"
        "- '오늘 뭐 해?', '다음 운동' → get_today_plan\n"
        "- '루틴 짜줘', '주 4일 프로그램' → create_routine\n"
        "- '영상 어땠어?', '자세/폼 괜찮아?', '분석 결과' → get_video_feedback\n"
        "- '다음엔 몇 kg?', '무게 올려도 돼?', '증량해도 될까?' → suggest_next_weight\n"
        "- '얼마나 늘었어?', '1RM 추이' → get_progress\n"
        "- '이번 주 정리', '이번 주 몇 번' → get_weekly_summary\n"
        "- '최근 기록', '지난 기록' → get_recent_workouts\n"
        "- '체중 78kg으로', '키 180' → update_profile\n"
        "- '방금 거 지워/취소' → delete_last_log\n"
        "규칙:\n"
        "1. 기록·루틴·중량·영상 분석에 관한 말이면 답하기 전에 반드시 위 도구를 불러라. 기억이나 추측으로 답하지 마라. 운동을 했다고 하면 log_workout 을 불러야 저장된다.\n"
        "2. 숫자(kg, 회, %, 날짜)는 도구 결과에 있는 값만 그대로 써라. 숫자를 지어내거나 새로 계산하지 마라.\n"
        "3. 답은 한국어로 짧게(3~6줄), 친근한 코치 말투로. 핵심 숫자는 **굵게**.\n"
        "4. 진단·치료 같은 의학적 판단은 하지 말고, 통증이 있으면 전문가 상담을 권해라.\n"
        "5. 영상 분석 수치는 근전도가 아닌 모델 추정치라는 점을 필요하면 짧게 덧붙여라."
    )


class CoachAgent:
    def __init__(self, tools: CoachTools, llm: OllamaChat | None = None, fast: bool = False):
        """fast=True: AI 는 말을 알아듣고 도구를 고르는 데만 쓰고, 답은 계산 결과 문장으로 바로 보여 준다
        (AI 호출 1번 → CPU 에서도 빠름, 숫자 오류 원천 차단)."""
        self.tools = tools
        self.llm = llm
        self.fast = fast

    # ------------------------------------------------------------------ 규칙 기반
    def _run_calls(self, calls: list[tuple[str, dict[str, Any]]]) -> list[dict[str, Any]]:
        out = []
        for name, args in calls:
            out.append({"name": name, "args": args, "result": self.tools.call(name, args)})
        return out

    @staticmethod
    def _format(trace: list[dict[str, Any]]) -> str:
        return "\n\n".join(format_ko(t["name"], t["result"]) for t in trace)

    def run_rules(self, text: str) -> TurnResult:
        r = self._run_rules(text)
        if PAIN_RE.search(text):                       # 통증 언급: 안전 안내를 맨 앞에
            r.reply = PAIN_NOTE if not r.tool_calls else PAIN_NOTE + "\n\n" + r.reply
        return r

    def _run_rules(self, text: str) -> TurnResult:
        calls = rule_agent.parse(text)
        if not calls:
            greet = re.search(r"안녕|하이|hello|hi\b|반가", text, re.I)
            head = "안녕하세요! 운동 기록과 루틴을 관리해 드리는 AI 코치예요." if greet else "무슨 뜻인지 정확히 못 알아들었어요."
            return TurnResult(head + "\n\n" + rule_agent.HELP_TEXT, "rule")
        trace = self._run_calls(calls)
        return TurnResult(self._format(trace), "rule", trace)

    # ------------------------------------------------------------------ LLM
    def run(self, text: str, history: list[dict[str, str]] | None = None) -> TurnResult:
        if self.llm is None:
            return self.run_rules(text)
        system = _system_prompt(self.tools)
        messages: list[dict[str, Any]] = [{"role": "system", "content": system}]
        for h in (history or [])[-8:]:
            if h.get("role") in ("user", "assistant") and h.get("content"):
                messages.append({"role": h["role"], "content": h["content"]})
        messages.append({"role": "user", "content": text})

        trace: list[dict[str, Any]] = []
        reply = ""
        try:
            for _ in range(MAX_TOOL_ROUNDS):
                msg = self.llm.chat(messages, TOOL_SPECS)
                calls = msg.get("tool_calls") or []
                if not calls:
                    reply = msg.get("content", "") or ""
                    break
                messages.append({"role": "assistant", "content": msg.get("content", "") or "", "tool_calls": calls})
                for c in calls:
                    fn = c.get("function", {})
                    name, args = fn.get("name", ""), fn.get("arguments") or {}
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except ValueError:
                            args = {}
                    res = self.tools.call(name, args)
                    trace.append({"name": name, "args": args, "result": res})
                    messages.append({"role": "tool", "tool_name": name,
                                     "content": json.dumps(res, ensure_ascii=False, default=str)})
                if self.fast:
                    out = self._format(trace)
                    if PAIN_RE.search(text):
                        out = PAIN_NOTE + "\n\n" + out
                    return TurnResult(out, "llm-fast", trace)
            else:
                reply = ""
        except Exception as e:                      # Ollama 꺼짐·시간 초과 등
            r = self.run_rules(text)
            r.note = f"로컬 AI 응답 실패({type(e).__name__}: {str(e)[:120]}) → 규칙 기반으로 답했어요."
            return r

        reply = re.sub(r"<think>.*?</think>", "", reply, flags=re.S).strip()

        # 안전망: 분명한 요청(기록·조회)인데 AI 가 도구를 안 불렀으면 규칙으로 실제 실행
        if not trace:
            rule_calls = rule_agent.parse(text)
            if rule_calls:
                tr = self._run_calls(rule_calls)
                out = self._format(tr)
                if PAIN_RE.search(text):
                    out = PAIN_NOTE + "\n\n" + out
                wrote = any(n in WRITE_TOOLS for n, _ in rule_calls)
                return TurnResult(out, "llm+rule", tr,
                                  "AI가 저장 도구를 부르지 않아 규칙 기반으로 기록했어요." if wrote
                                  else "AI가 도구를 부르지 않아 규칙 기반으로 찾아 답했어요.")

        if not reply:
            if trace:
                return TurnResult(self._format(trace), "llm+rule", trace, "AI 답변이 비어 계산 결과를 그대로 보여 드려요.")
            return self.run_rules(text)

        # 숫자 가드
        sources = [text, system] + [json.dumps(t["result"], ensure_ascii=False, default=str) for t in trace]
        sources += [json.dumps(t["args"], ensure_ascii=False, default=str) for t in trace]
        bad = unsupported_numbers(reply, sources)
        if bad:
            shown = ", ".join(f"{b:g}" for b in bad[:3])
            if trace:
                return TurnResult(self._format(trace), "llm+rule", trace,
                                  f"AI 답변에 근거 없는 숫자({shown})가 있어 계산 결과로 바꿨어요.")
            r = self.run_rules(text)
            r.mode, r.note = "llm+rule", f"AI 답변에 근거 없는 숫자({shown})가 있어 규칙 기반으로 답했어요."
            return r
        if PAIN_RE.search(text) and "상담" not in reply:
            reply = PAIN_NOTE + "\n\n" + reply
        return TurnResult(reply, "llm", trace)
