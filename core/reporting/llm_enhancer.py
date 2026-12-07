"""(선택) LLM 설명 보강 — 환경변수 ANTHROPIC_API_KEY 가 있고 anthropic 패키지가 설치된 경우에만 동작 (DESIGN §9.3).

- 입력: 이미 계산된 리포트 JSON (숫자를 만들지 않음)
- 숫자 가드: 출력 문장의 모든 숫자를 입력 JSON 의 숫자(반올림 허용)와 대조하고, 근거 없는 숫자가 하나라도
  있으면 결과를 버린다 → 규칙 기반 리포트만 표시.
- 서버 측 거절 폴백(fallbacks="default")을 기본으로 켠다.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any

MODEL = "claude-opus-5-5"
NUM_RE = re.compile(r"[-+]?\d[\d,]*\.?\d*")

SYSTEM = (
    "당신은 스포츠 생체역학 엔지니어입니다. 사용자가 주는 JSON 은 결정론적 역학 계산 결과입니다. "
    "이 결과를 일반인이 이해할 수 있게 한국어로 3~6문장 설명하세요. "
    "JSON 에 없는 숫자는 절대 쓰지 말고, 숫자는 JSON 값을 그대로(또는 반올림만) 인용하세요. "
    "부상 진단이나 '좋다/나쁘다' 판정 대신 기구학적 원인과 역학적 결과의 관계를 설명하세요."
)


def _numbers_in(obj: Any) -> list[float]:
    out: list[float] = []
    if isinstance(obj, dict):
        for v in obj.values():
            out += _numbers_in(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            out += _numbers_in(v)
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        out.append(float(obj))
    elif isinstance(obj, str):
        out += [float(m.replace(",", "")) for m in NUM_RE.findall(obj) if m.replace(",", "").strip("+-.")]
    return out


def numbers_grounded(text: str, source: Any, rel_tol: float = 0.02) -> tuple[bool, list[str]]:
    """text 의 숫자가 모두 source 숫자(반올림/퍼센트 변환 허용)로 설명되는지."""
    allowed = _numbers_in(source)
    allowed += [abs(a) for a in allowed] + [a * 100 for a in allowed] + [a / 1000 for a in allowed]
    bad = []
    for m in NUM_RE.findall(text):
        s = m.replace(",", "")
        if not s.strip("+-."):
            continue
        v = abs(float(s))
        if v <= 10 and float(v).is_integer():     # Rep 번호·순서 같은 작은 정수는 허용
            continue
        if not any(abs(v - abs(a)) <= max(rel_tol * abs(a), 0.51 if abs(a) >= 10 else 0.051) for a in allowed):
            bad.append(m)
    return (len(bad) == 0), bad


def available() -> bool:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        return False
    try:
        import anthropic  # noqa: F401
    except ImportError:
        return False
    return True


def enhance(report_payload: dict) -> tuple[str | None, str]:
    """(설명 문단 또는 None, 상태 메시지)."""
    if not available():
        return None, "LLM 보강 꺼짐 (ANTHROPIC_API_KEY 또는 anthropic 패키지 없음) — 규칙 기반 리포트만 표시"
    import anthropic

    client = anthropic.Anthropic()
    payload = json.dumps(report_payload, ensure_ascii=False)
    try:
        resp = client.beta.messages.create(
            model=MODEL,
            max_tokens=4000,
            output_config={"effort": "medium"},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            system=SYSTEM,
            messages=[{"role": "user", "content": payload}],
        )
    except anthropic.RateLimitError:
        return None, "LLM 호출 한도 초과 — 규칙 기반 리포트만 표시"
    except anthropic.APIStatusError as e:
        return None, f"LLM 호출 실패 ({e.status_code}) — 규칙 기반 리포트만 표시"
    except anthropic.APIConnectionError:
        return None, "LLM 연결 실패 — 규칙 기반 리포트만 표시"
    if resp.stop_reason == "refusal":
        return None, "LLM 이 요청을 거절함 — 규칙 기반 리포트만 표시"
    text = "".join(b.text for b in resp.content if b.type == "text").strip()
    ok, bad = numbers_grounded(text, report_payload)
    if not ok:
        return None, f"LLM 출력에 계산 근거 없는 숫자 {bad[:5]} 가 있어 폐기 — 규칙 기반 리포트만 표시"
    return text, "LLM 보강 적용 (숫자 검증 통과)"
