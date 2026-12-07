"""일반인용 쉬운 요약 리포트 및 프레임별 작용 힘 스냅샷 테스트."""

from __future__ import annotations

import numpy as np

from core.pipeline import AnalysisOptions, analyze
from core.reporting.analyzer import build_report
from core.reporting.history import (compare_with_record, delete_workout_record, load_workout_history,
                                    save_workout_record)
from core.reporting.posture_compare import compare_posture, get_posture_presets
from core.reporting.simple_summary import (build_phase_comparison, build_rep_breakdown, build_simple_summary,
                                           snapshot_at_frame)
from core.synthetic.generator import synthetic_series, to_motion


def test_simple_summary_matches_distribution():
    lm, bar, _ = synthetic_series("squat", load_kg=100.0, n_reps=1, knee_flex_bottom_deg=110)
    mot = to_motion(None, "squat", 1.75, 80.0, 100.0, landmarks_t=lm, bar_t=bar, fps=30.0, bar_position="high_bar")
    res = analyze(mot)
    build_report(res, mot, with_what_if=False)
    s = build_simple_summary(res, "squat")
    d = res.distribution("torque_impulse", "set").by_role_pct
    assert s.target_pct == d["target"]
    assert s.synergist_pct == d["synergist"]
    assert s.compensator_pct == d["compensator"]
    assert abs((s.target_pct + s.synergist_pct + s.compensator_pct + s.other_pct) - 100.0) < 1e-6
    assert "가장 많이 일한 근육" in s.headline
    assert len(s.bullets) >= 2
    assert s.quality_badge
    # 초보자 요약: 움직임을 만든 근육은 기계적 일 기준, 스쿼트 1위는 앞허벅지
    w = res.distribution("mechanical_work", "set").by_group_pct
    assert s.movers_method == "mechanical_work"
    assert s.movers[0][0] == max(w, key=w.get) == "quadriceps"
    assert abs(sum(v for _, _, v in s.movers) - 100.0) < 5.0
    # 자세를 버틴 근육: 스쿼트의 안정근(척추기립근) 포함
    assert any(g == "erectors" for g, _, _ in s.stabilizers)
    # 관절 최대 압축력은 요약 문장이 아니라 상세 표로
    assert s.joint_peaks and not any("체중의" in b for b in s.bullets)


def test_snapshot_at_frame_reports_forces_and_muscles():
    lm, bar, _ = synthetic_series("bench", load_kg=60.0, n_reps=1)
    mot = to_motion(None, "bench", 1.75, 80.0, 60.0, landmarks_t=lm, bar_t=bar, fps=30.0, bar_position="hands")
    res = analyze(mot)
    build_report(res, mot, with_what_if=False)
    bf = res.reps[0].bottom_idx
    snap = snapshot_at_frame(res, bf)
    assert snap.frame_idx == bf
    assert snap.time_s == float(res.time_s[bf])
    assert snap.joints and all("돌리는 힘 (Nm)" in row and "누르는 힘 (N)" in row for row in snap.joints)
    assert snap.muscles and snap.muscles[0]["당기는 힘 (N)"] >= snap.muscles[-1]["당기는 힘 (N)"]
    assert snap.bar_force_n is not None and snap.bar_force_n > 300.0
    assert f"{snap.time_s:.2f}초" in snap.summary_line


def test_portrait_overlay_draws_without_error():
    from core.vision.overlay import _prepare_overlay_arrays, draw_frame_overlay
    from core.vision.pose_extractor import PixelTransform

    lm, bar, _ = synthetic_series("squat", load_kg=80.0, n_reps=1)
    mot = to_motion(None, "squat", 1.75, 80.0, 80.0, landmarks_t=lm, bar_t=bar, fps=30.0, bar_position="high_bar")
    res = analyze(mot)
    tf = PixelTransform(scale_m_per_px=0.003, u0=240.0, v0=760.0, facing=1.0)
    lm_px, bar_px, a_bar_y, peaks, load, _ = _prepare_overlay_arrays(res, tf)
    frame = np.full((848, 480, 3), 200, np.uint8)
    out = draw_frame_overlay(frame, 10, res, lm_px, bar_px, a_bar_y, peaks, load, show_hud=True)
    assert out.shape == frame.shape


def test_phase_comparison_bench_and_squat():
    lm, bar, _ = synthetic_series("bench", load_kg=60.0, n_reps=2)
    mot = to_motion(None, "bench", 1.75, 80.0, 60.0, landmarks_t=lm, bar_t=bar, fps=30.0, bar_position="hands")
    res = analyze(mot)
    build_report(res, mot, with_what_if=False)
    ph = build_phase_comparison(res, "bench")
    assert ph.available is True
    assert ph.ecc_duration_s > 0 and ph.con_duration_s > 0
    assert len(ph.muscles) >= 2
    assert len(ph.groups) >= 2
    assert len(ph.joints) >= 2
    assert any("내릴 때" in b and "올릴 때" in b for b in ph.bullets)
    assert not any("이완" in b for b in ph.bullets)     # 내릴 때 근육은 '이완'하지 않는다(신장성)


def test_rep_breakdown_tracks_multi_rep_drift():
    lm, bar, _ = synthetic_series("squat", load_kg=100.0, n_reps=3, lean_drift_per_rep_deg=5.0)
    mot = to_motion(None, "squat", 1.75, 80.0, 100.0, landmarks_t=lm, bar_t=bar, fps=30.0, bar_position="high_bar")
    res = analyze(mot)
    build_report(res, mot, with_what_if=False)
    rep_info = build_rep_breakdown(res, "squat")
    assert len(rep_info["rows"]) == len(res.reps) == 3
    assert "핵심 시점 상체 숙임 (°)" in rep_info["rows"][0]
    assert rep_info["rows"][-1]["핵심 시점 상체 숙임 (°)"] > rep_info["rows"][0]["핵심 시점 상체 숙임 (°)"]
    assert rep_info["bullets"]


def test_posture_compare_bench_flare_and_squat_lean():
    # 벤치프레스: 팔꿈치 벌림 각도 25° vs 75° 변화
    lm_b, bar_b, _ = synthetic_series("bench", load_kg=60.0, n_reps=1)
    mot_b = to_motion(None, "bench", 1.75, 80.0, 60.0, landmarks_t=lm_b, bar_t=bar_b, fps=30.0, bar_position="hands")
    opts_b = AnalysisOptions(shoulder_flare_deg=25.0)
    res_b = analyze(mot_b, opts_b)
    mid_preset = [p for p in get_posture_presets("bench") if p.key == "bench_mid"][0]
    cmp_b = compare_posture(mot_b, res_b, opts_b, mid_preset, base_label="현재(25°)")
    assert "단정하는 것이 아니라" in cmp_b.disclaimer
    assert cmp_b.group_rows and cmp_b.muscle_rows
    pec_row = next(r for r in cmp_b.group_rows if r["_group"] == "pectorals")
    # 팔꿈치를 붙인 25° → 표준 45°: 그립 폭 방향 수평내전 모멘트가 커져 대흉근 기여 추정치 증가
    assert pec_row["변화 (%p)"] > 0

    # 스쿼트: 상체 10° 더 숙임 -> 허리(척추기립근) 비중 증가, 앞허벅지 비중 감소
    lm_s, bar_s, _ = synthetic_series("squat", load_kg=100.0, n_reps=1)
    mot_s = to_motion(None, "squat", 1.75, 80.0, 100.0, landmarks_t=lm_s, bar_t=bar_s, fps=30.0, bar_position="high_bar")
    opts_s = AnalysisOptions()
    res_s = analyze(mot_s, opts_s)
    lean_preset = [p for p in get_posture_presets("squat") if p.key == "squat_lean"][0]
    cmp_s = compare_posture(mot_s, res_s, opts_s, lean_preset)
    er_row = next(r for r in cmp_s.group_rows if r["_group"] == "erectors")
    assert er_row["변화 (%p)"] > 0


def test_workout_history_save_compare_delete(tmp_path):
    hist_path = tmp_path / "workout_history.json"
    lm, bar, _ = synthetic_series("squat", load_kg=80.0, n_reps=1)
    mot1 = to_motion(None, "squat", 1.75, 80.0, 80.0, landmarks_t=lm, bar_t=bar, fps=30.0, bar_position="high_bar")
    res1 = analyze(mot1)
    rec = save_workout_record(res1, "squat", memo="하이바 80kg 테스트", path=hist_path)
    loaded = load_workout_history(hist_path)
    assert len(loaded) == 1 and loaded[0]["id"] == rec["id"]
    assert loaded[0]["memo"] == "하이바 80kg 테스트"

    mot2 = to_motion(None, "squat", 1.75, 80.0, 100.0, landmarks_t=lm, bar_t=bar, fps=30.0, bar_position="high_bar")
    res2 = analyze(mot2)
    diff = compare_with_record(res2, "squat", loaded[0])
    assert diff["load_delta_kg"] == 20.0
    assert diff["role_rows"] and diff["group_rows"] and diff["bullets"]

    assert delete_workout_record(rec["id"], hist_path) is True
    assert load_workout_history(hist_path) == []


def test_pose_extractor_handles_cropped_feet_without_nan():
    from core.vision.pose_backends import RawPose
    from core.vision.pose_extractor import INTERNAL, extract_motion

    n = 30
    t = np.arange(n) / 30.0
    kp = {}
    base_coords = {
        "ear": (300.0, 120.0), "shoulder": (300.0, 180.0), "elbow": (340.0, 260.0),
        "wrist": (370.0, 320.0), "index": (380.0, 330.0), "hip": (300.0, 340.0),
        "knee": (310.0, 480.0), "ankle": (300.0, 620.0), "heel": (290.0, 650.0), "foot_index": (330.0, 650.0),
    }
    kp["nose"] = np.column_stack([np.full(n, 325.0), np.full(n, 125.0), np.full(n, 0.95)])
    for side in ("left", "right"):
        for mp_name, (x, y) in base_coords.items():
            vis = 0.0 if mp_name in ("heel", "foot_index") else 0.95
            val_x = np.nan if vis == 0.0 else x
            val_y = np.nan if vis == 0.0 else y
            kp[f"{side}_{mp_name}"] = np.column_stack([np.full(n, val_x), np.full(n, val_y), np.full(n, vis)])

    raw = RawPose(t=t, fps=30.0, width=640, height=720, keypoints=kp, backend="synthetic")
    motion, tf, _ = extract_motion(raw, "bench", 1.75, 80.0, 60.0, use_plate=False)
    assert np.isfinite(tf.u0) and np.isfinite(tf.v0)
    assert np.all(np.isfinite(motion.landmarks_m["shoulder"]))
    assert any("발 키포인트" in w for w in motion.quality.warnings)
