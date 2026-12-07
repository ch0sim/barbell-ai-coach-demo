"""로컬 Ollama 연결 (http://localhost:11434). 외부 패키지 없이 urllib 만 쓴다.

영상·기록 데이터는 이 PC 밖으로 나가지 않는다.
환경변수 COACH_MODEL 로 모델을, OLLAMA_HOST 로 주소를 바꿀 수 있다.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any

# 6GB VRAM(GTX 1060) 기준 한국어 + tool calling 후보, 앞쪽이 우선 (2026-11 Gemini 조사)
PREFERRED_MODELS = ["qwen3.5:4b", "qwen3:4b", "qwen3.5", "qwen3", "qwen2.5:3b", "qwen2.5"]


def host() -> str:
    h = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
    return h if h.startswith("http") else "http://" + h


def _request(path: str, payload: dict[str, Any] | None = None, timeout: float = 5.0) -> dict[str, Any]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(host() + path, data=data,
                                 headers={"Content-Type": "application/json"},
                                 method="GET" if payload is None else "POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def list_models() -> list[str]:
    try:
        return [m["name"] for m in _request("/api/tags", timeout=2.0).get("models", [])]
    except (urllib.error.URLError, OSError, ValueError, TimeoutError):
        return []


def pick_model(models: list[str] | None = None) -> str | None:
    models = list_models() if models is None else models
    if not models:
        return None
    env = os.environ.get("COACH_MODEL")
    if env and env in models:
        return env
    for pref in PREFERRED_MODELS:
        for m in models:
            if m == pref or m.split(":")[0] == pref:
                return m
    emb = ("embed", "bge", "nomic")
    chat = [m for m in models if not any(e in m for e in emb)]
    return chat[0] if chat else None


class OllamaChat:
    # GPU 실패를 한 번 겪으면 프로세스 동안 CPU 모드 유지 (COACH_CPU=1 이면 처음부터 CPU)
    cpu_only: bool = os.environ.get("COACH_CPU", "") == "1"
    last_stats: dict[str, Any] = {}

    def __init__(self, model: str, num_ctx: int = 4096, temperature: float = 0.2, timeout: float = 180.0):
        self.model = model
        self.num_ctx = num_ctx
        self.temperature = temperature
        self.timeout = timeout

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        """assistant 메시지 dict 를 돌려준다 (content, tool_calls)."""
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "think": False,                       # 생각(thinking) 모드 끄기: 작은 GPU 에서 응답 속도 우선
            "keep_alive": "30m",
            "options": {"num_ctx": self.num_ctx, "temperature": self.temperature},
        }
        if tools:
            payload["tools"] = tools
        if OllamaChat.cpu_only:
            payload["options"]["num_gpu"] = 0
        for _ in range(3):
            try:
                out = _request("/api/chat", payload, timeout=self.timeout)
                self.last_stats = {k: out.get(k) for k in ("prompt_eval_count", "prompt_eval_duration",
                                                           "eval_count", "eval_duration", "total_duration")}
                return out.get("message", {})
            except urllib.error.HTTPError as e:
                body = e.read().decode("utf-8", "ignore")
                if "think" in body and "think" in payload:     # think 옵션을 모르는 모델/버전이면 빼고 다시
                    payload.pop("think", None)
                elif _gpu_failure(body) and not OllamaChat.cpu_only:
                    # GPU 드라이버가 Ollama 의 CUDA 와 안 맞을 때 → 이번 실행 동안 CPU 로만 돌린다
                    OllamaChat.cpu_only = True
                    payload["options"]["num_gpu"] = 0
                else:
                    raise RuntimeError(f"Ollama 오류 {e.code}: {body[:200]}") from e
        raise RuntimeError("Ollama 재시도 실패")


def warm_up(model: str, system: str, tools: list[dict[str, Any]] | None) -> None:
    """모델 로딩 + 시스템 지시문·도구 설명 캐시를 백그라운드에서 미리 만든다 (첫 질문 지연 감소)."""
    import threading

    def _go() -> None:
        try:
            OllamaChat(model).chat([{"role": "system", "content": system}, {"role": "user", "content": "안녕"}], tools)
        except Exception:
            pass

    threading.Thread(target=_go, daemon=True).start()


def _gpu_failure(body: str) -> bool:
    b = body.lower()
    return "cuda" in b or "llama-server process has terminated" in b or "out of memory" in b or "vulkan" in b
