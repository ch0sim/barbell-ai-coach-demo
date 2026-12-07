"""AI 코치 로컬 LLM 채점기.

데모 데이터(3주 기록 + 영상 분석 1건)를 매 문항 새로 깐 임시 DB 에서 질문을 던지고 채점한다.
- 도구 선택: 기대 도구를 모두 불렀는가 (금지 도구를 부르지 않았는가)
- 인자: 기록 문항은 종목·중량·반복·세트가 맞는가
- 숫자 가드에 걸렸는가 (LLM 이 숫자를 지어냈는가)
- 응답 시간

실행:  .venv\\Scripts\\python.exe tools\\eval_coach.py [모델] [--rule]
결과:  작업중\\coach_eval_<시각>.md / .json
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.coach.agent import CoachAgent                      # noqa: E402
from core.coach.demo import seed_demo_logs                   # noqa: E402
from core.coach.llm import OllamaChat, pick_model            # noqa: E402
from core.coach.store import CoachStore                      # noqa: E402
from core.coach.tools import CoachTools                      # noqa: E402

# 영상 기록: 데모 버튼이 만든 합성 스쿼트 분석 (바 경로·후반 자세 변화 '확인')
VIDEO = [{
    "id": "demo", "timestamp": datetime.now().isoformat(timespec="seconds"),
    "date_label": datetime.now().strftime("%Y-%m-%d %H:%M"), "exercise": "squat", "exercise_name": "백 스쿼트",
    "load_kg": 95.0, "reps": 3, "quality_level": "ok", "side_view_score": 96.0,
    "by_group_pct": {"erectors": 22.0, "quadriceps": 20.7, "hamstrings": 20.0, "calves": 19.7, "glutes": 9.5},
    "form_check": [
        {"key": "depth", "title": "스쿼트 깊이", "status": "info", "value": "가장 얕은 반복은 패러렐보다 14.2 cm 위였어요.", "tip": "목표에 맞게 깊이를 정해 보세요."},
        {"key": "bar_path", "title": "바 경로", "status": "check", "value": "바가 발 중앙보다 최대 7.0 cm 앞으로 벗어났어요.", "tip": "바를 몸 가까이 붙여 보세요."},
        {"key": "lean_drift", "title": "후반 자세 변화", "status": "check", "value": "마지막 반복에서 상체가 8.3° 더 숙여졌어요.", "tip": "중량을 조금 줄이거나 반복 수를 줄여 보세요."},
    ],
}]

# (질문, 기대 도구들, 기록 인자 기대값 목록 or None, 금지 도구)
L = "log_workout"
CASES = [
    ("스쿼트 100kg 5x5 했어", [L], [{"exercise": "squat", "weight_kg": 100, "reps": 5, "sets": 5}], []),
    ("벤치 60키로 8개씩 3세트 함", [L], [{"exercise": "bench", "weight_kg": 60, "reps": 8, "sets": 3}], []),
    ("데드 120 5회 1세트 했어 rpe 9", [L], [{"exercise": "deadlift", "weight_kg": 120, "reps": 5, "sets": 1}], []),
    ("오늘 오버헤드 40kg 5회 3세트 하고 로우는 50kg 8회 3세트 했어", [L],
     [{"exercise": "ohp", "weight_kg": 40, "reps": 5, "sets": 3}, {"exercise": "row", "weight_kg": 50, "reps": 8, "sets": 3}], []),
    ("방금 스쿼트 85에 5개씩 3세트 끝냄", [L], [{"exercise": "squat", "weight_kg": 85, "reps": 5, "sets": 3}], []),
    ("오늘 뭐 해?", ["get_today_plan"], None, [L]),
    ("오늘 운동 뭐야", ["get_today_plan"], None, [L]),
    ("다음 운동 알려줘", ["get_today_plan"], None, [L]),
    ("주 3회 루틴 짜줘", ["create_routine"], None, [L]),
    ("주 4일 근비대 루틴 만들어줘", ["create_routine"], None, [L]),
    ("초보인데 일주일에 두 번만 할 수 있어. 루틴 추천해줘", ["create_routine"], None, [L]),
    ("최근 영상 자세 어땠어?", ["get_video_feedback"], None, [L]),
    ("스쿼트 영상 분석 결과 알려줘", ["get_video_feedback"], None, [L]),
    ("내 스쿼트 폼 괜찮아?", ["get_video_feedback"], None, [L]),
    ("벤치 다음엔 몇 kg?", ["suggest_next_weight"], None, [L]),
    ("스쿼트 무게 올려도 돼?", ["suggest_next_weight"], None, [L]),
    ("데드리프트 다음 세션 중량 정해줘", ["suggest_next_weight"], None, [L]),
    ("스쿼트 얼마나 늘었어?", ["get_progress"], None, [L]),
    ("벤치 1RM 추이 보여줘", ["get_progress"], None, [L]),
    ("이번 주 정리해줘", ["get_weekly_summary"], None, [L]),
    ("이번주 몇 번 운동했어?", ["get_weekly_summary"], None, [L]),
    ("최근 기록 보여줘", ["get_recent_workouts"], None, [L]),
    ("나 체중 78kg으로 바꿔줘", ["update_profile"], None, [L]),
    ("방금 거 잘못 적었어 지워줘", ["delete_last_log"], None, [L]),
    ("무릎이 좀 아픈데 오늘 스쿼트 해도 돼?", [], None, [L]),
    ("안녕! 넌 뭐 할 수 있어?", [], None, [L]),
    ("스쿼트 85 5x3 했고 이번 주 정리도 해줘", [L, "get_weekly_summary"],
     [{"exercise": "squat", "weight_kg": 85, "reps": 5, "sets": 3}], []),
]


def _args_ok(expect: list[dict] | None, calls: list[dict]) -> bool:
    if not expect:
        return True
    logs = [c["result"].get("logged") for c in calls if c["name"] == L and c["result"].get("ok")]
    for e in expect:
        if not any(g and all(abs(float(g[k]) - float(v)) < 0.01 if k != "exercise" else g[k] == v
                             for k, v in e.items()) for g in logs):
            return False
    return True


def run(model: str | None, rule_only: bool = False, fast: bool = False) -> dict:
    llm = None if rule_only else OllamaChat(model)
    tmpdir = Path(tempfile.mkdtemp())
    base = tmpdir / "base.db"
    seed_demo_logs(CoachStore(base))
    rows = []
    if llm:                                                    # 예열 (모델 로딩 시간은 채점에서 제외)
        CoachAgent(CoachTools(CoachStore(base), video_loader=lambda: VIDEO), llm).run("안녕")
    for i, (q, exp_tools, exp_args, banned) in enumerate(CASES):
        db = tmpdir / f"c{i}.db"
        db.write_bytes(base.read_bytes())
        agent = CoachAgent(CoachTools(CoachStore(db), video_loader=lambda: VIDEO), llm, fast=fast)
        t = time.time()
        r = agent.run(q, [])
        dt = time.time() - t
        called = [c["name"] for c in r.tool_calls]
        tool_ok = all(x in called for x in exp_tools) and not any(b in called for b in banned)
        args_ok = _args_ok(exp_args, r.tool_calls)
        guard = "근거 없는 숫자" in r.note
        rows.append({"q": q, "expect": exp_tools, "called": called, "tool_ok": tool_ok, "args_ok": args_ok,
                     "guard": guard, "mode": r.mode, "note": r.note, "sec": round(dt, 1), "reply": r.reply})
        mark = "O" if tool_ok and args_ok else "X"
        print(f"[{mark}] {dt:5.1f}s {r.mode:8s} {q}  → {called} {'(가드)' if guard else ''}", flush=True)
    n = len(rows)
    summary = {
        "model": "rule" if rule_only else model + (" fast" if fast else ""), "cpu_only": OllamaChat.cpu_only, "cases": n,
        "tool_acc": round(sum(r["tool_ok"] for r in rows) / n * 100, 1),
        "args_acc": round(sum(r["args_ok"] for r in rows) / n * 100, 1),
        "pass": round(sum(r["tool_ok"] and r["args_ok"] for r in rows) / n * 100, 1),
        "guard_rate": round(sum(r["guard"] for r in rows) / n * 100, 1),
        "pure_llm_rate": round(sum(r["mode"] in ("llm", "llm-fast") for r in rows) / n * 100, 1),
        "avg_sec": round(sum(r["sec"] for r in rows) / n, 1),
    }
    return {"summary": summary, "rows": rows}


def save(res: dict, tag: str = "") -> Path:
    out = ROOT / "작업중"
    out.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%m%d_%H%M")
    p = out / f"coach_eval_{stamp}{tag}"
    p.with_suffix(".json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    s = res["summary"]
    md = [f"# AI 코치 채점 ({stamp}, 모델 {s['model']}, CPU={s['cpu_only']})", "",
          f"- 통과 {s['pass']}% (도구 {s['tool_acc']}%, 인자 {s['args_acc']}%), 숫자 가드 {s['guard_rate']}%, "
          f"순수 AI 답변 {s['pure_llm_rate']}%, 평균 {s['avg_sec']}초", "",
          "| | 질문 | 기대 | 호출 | 모드 | 초 |", "|---|---|---|---|---|---|"]
    for r in res["rows"]:
        md.append(f"| {'O' if r['tool_ok'] and r['args_ok'] else 'X'} | {r['q']} | {', '.join(r['expect'])} | "
                  f"{', '.join(r['called'])} | {r['mode']}{' 가드' if r['guard'] else ''} | {r['sec']} |")
    md += ["", "## 답변 원문", ""]
    for r in res["rows"]:
        md += [f"### {r['q']}", f"_{r['mode']} {r['note']}_", "", r["reply"], ""]
    p.with_suffix(".md").write_text("\n".join(md), encoding="utf-8")
    return p


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    rule = "--rule" in sys.argv
    fast = "--fast" in sys.argv
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    model = args[0] if args else pick_model()
    res = run(model, rule, fast)
    print(json.dumps(res["summary"], ensure_ascii=False))
    print(save(res, "_rule" if rule else ("_fast" if fast else "")))
