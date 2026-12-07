"""초·중급자용 자세 체크 카드 (core/reporting/form_check.py)."""

from __future__ import annotations

from core.pipeline import analyze
from core.reporting.analyzer import build_report
from core.reporting.form_check import STATUS_LABEL, build_form_check
from core.synthetic.generator import synthetic_series, to_motion


def _run(ex: str, load: float, **kw):
    lm, bar, _ = synthetic_series(ex, load_kg=load, n_reps=3, **kw)
    mot = to_motion(None, ex, 1.75, 80.0, load, landmarks_t=lm, bar_t=bar, fps=30.0,
                    bar_position="high_bar" if ex == "squat" else "hands")
    res = analyze(mot)
    build_report(res, mot, with_what_if=False)
    return res


def test_squat_cards_and_fatigue_drift():
    items = {i.key: i for i in build_form_check(_run("squat", 100.0, lean_drift_per_rep_deg=4.0), "squat")}
    assert {"depth", "bar_path", "lean_drift", "tempo"} <= set(items)
    assert items["lean_drift"].status == "check"          # 반복마다 4° 씩 → 마지막 +8°
    assert all(i.status in STATUS_LABEL and i.value and i.tip for i in items.values())


def test_squat_without_drift_is_good_and_depth_tracks_knee_angle():
    shallow = {i.key: i for i in build_form_check(_run("squat", 100.0), "squat")}
    assert shallow["lean_drift"].status == "good"
    assert shallow["depth"].status == "info"               # 합성 스쿼트 무릎 100° → 패러렐 위
    deep = {i.key: i for i in build_form_check(_run("squat", 100.0, knee_flex_bottom_deg=125), "squat")}
    assert deep["depth"].status == "good"                  # 무릎 125° → 패러렐 이상


def test_bench_and_ohp_cards():
    bench = {i.key for i in build_form_check(_run("bench", 60.0), "bench")}
    assert "forearm" in bench
    ohp = {i.key: i for i in build_form_check(_run("ohp", 40.0), "ohp")}
    assert ohp["ohp_lean"].status == "good"                # 합성 OHP 젖힘 3°
