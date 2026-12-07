"""시연용 데모 데이터: 3주치 운동 기록 + 합성 영상 분석 1건.

세트 기록은 '초급자가 3주 동안 선형 증량을 하다가 스쿼트에서 한 번 막힌' 가상의 예시이며 source='demo' 로 표시한다.
영상 분석은 실제 사람 영상이 아니라 앱의 합성 측면 영상(후반 상체 숙임 패턴)을 실제 분석 파이프라인에 넣어 계산한 결과다.
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

from core.coach import program as P
from core.coach.store import CoachStore

DEMO_PROFILE = {"height_cm": 175.0, "body_mass_kg": 75.0, "level": "beginner", "goal": "strength", "days_per_week": 3}


def seed_demo_logs(store: CoachStore, today: date | None = None) -> int:
    """3주(9세션) 기록을 넣는다. 반환값 = 넣은 줄 수."""
    today = today or date.today()
    store.reset()
    store.update_profile(**DEMO_PROFILE)
    # 3주 전 월요일 시작, 월·수·금
    start = today - timedelta(days=today.weekday()) - timedelta(weeks=3)
    days = [start + timedelta(days=w * 7 + d) for w in range(3) for d in (0, 2, 4)]
    days = [d for d in days if d < today]
    plan = P.build_routine(3, "strength", "beginner")
    store.save_routine(plan, start.isoformat())

    w = {"squat": 60.0, "bench": 45.0, "row": 40.0, "ohp": 30.0, "deadlift": 70.0}
    squat_reps = [5, 5, 5, 5, 5, 5, 5, 4, 4]       # 마지막 두 스쿼트 세션(95 kg)에서 막힘 → 디로드 시연
    n = 0
    si = 0
    for i, d in enumerate(days):
        sess = plan["sessions"][i % 2]
        for it in sess["items"]:
            ex = it["exercise"]
            reps, rpe = it["reps"], 8.0
            if ex == "squat":
                reps = squat_reps[si] if si < len(squat_reps) else 5
                rpe = 9.5 if reps < it["reps"] else 8.5
                si += 1
            store.add_sets(ex, w[ex], reps, it["sets"], rpe, "", d.isoformat(), source="demo")
            n += 1
            if reps >= it["reps"]:
                w[ex] += 5.0 if ex in P.LOWER else 2.5
    return n


def seed_demo_video(work_dir: Path, history_path: Path | None = None) -> dict:
    """합성 스쿼트 영상(세트 후반 상체 숙임)을 실제 파이프라인으로 분석해 영상 기록에 저장한다."""
    from core.pipeline import AnalysisOptions
    from core.reporting.history import DEFAULT_HISTORY_PATH, save_workout_record
    from core.run import analyze_video
    from core.synthetic.render_video import make_demo_video

    work_dir.mkdir(parents=True, exist_ok=True)
    path = make_demo_video("squat", work_dir, height_m=1.75, lean_drift_per_rep_deg=4.0, load_kg=95.0)
    va = analyze_video(path, "squat", 1.75, 75.0, 95.0, "high_bar", 0.45, "ground_truth", {"noise_px": 1.0},
                       AnalysisOptions(), with_what_if=False)
    return save_workout_record(va.result, "squat", memo="AI 코치 데모 (합성 영상)",
                               path=history_path or DEFAULT_HISTORY_PATH)
