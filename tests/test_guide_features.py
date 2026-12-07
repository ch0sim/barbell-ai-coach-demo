"""전 종목(스쿼트·데드리프트·벤치·OHP) 가이드 기능 심화 테스트 및 예외 케이스 검증."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest

from core.pipeline import AnalysisOptions, analyze
from core.reporting.analyzer import build_report
from core.reporting.history import (compare_with_record, delete_workout_record, load_workout_history,
                                    save_workout_record)
from core.reporting.posture_compare import compare_posture, get_posture_presets
from core.reporting.simple_summary import (build_phase_comparison, build_rep_breakdown, build_simple_summary,
                                           snapshot_at_frame)
from core.run import analyze_video
from core.synthetic.generator import synthetic_series, to_motion
from core.synthetic.render_video import make_demo_video
from core.vision.overlay import render_frame_at
from core.vision.plate_detector import PlateTrack
from core.vision.pose_backends import RawPose
from core.vision.pose_extractor import extract_motion


@pytest.mark.parametrize("exercise,load_kg,bar_pos", [
    ("squat", 100.0, "high_bar"),
    ("deadlift", 120.0, "hands"),
    ("bench", 60.0, "hands"),
    ("ohp", 40.0, "hands"),
])
def test_all_four_exercises_full_guide_pipeline(exercise, load_kg, bar_pos):
    lm, bar, _ = synthetic_series(exercise, load_kg=load_kg, n_reps=2)
    mot = to_motion(None, exercise, 1.75, 80.0, load_kg, landmarks_t=lm, bar_t=bar, fps=30.0, bar_position=bar_pos)
    opts = AnalysisOptions()
    res = analyze(mot, opts)
    build_report(res, mot, with_what_if=False)

    # 1. 요약
    summ = build_simple_summary(res, exercise)
    total_pct = summ.target_pct + summ.synergist_pct + summ.compensator_pct + summ.other_pct
    assert abs(total_pct - 100.0) < 1e-5
    assert summ.headline and len(summ.bullets) >= 2

    # 2. 이완 vs 수축 구간 분석
    ph = build_phase_comparison(res, exercise)
    assert ph.available is True
    assert ph.ecc_duration_s > 0 and ph.con_duration_s > 0
    assert ph.muscles and ph.groups and ph.joints and ph.bullets
    assert abs(sum(r["내릴 때 (%)"] for r in ph.groups) - 100.0) < 3.0
    assert abs(sum(r["올릴 때 (%)"] for r in ph.groups) - 100.0) < 3.0

    # 3. 시점별 스냅샷 (시작 / 최저·최고점 / 끝)
    for idx in (0, res.reps[0].bottom_idx, len(res.time_s) - 1):
        snap = snapshot_at_frame(res, idx)
        assert np.isfinite(snap.time_s)
        assert snap.joints
        assert snap.summary_line

    # 4. 반복별 분석
    rep_info = build_rep_breakdown(res, exercise)
    assert len(rep_info["rows"]) == len(res.reps) == 2
    assert rep_info["bullets"]

    # 5. 모든 자세 프리셋 시뮬레이션
    presets = get_posture_presets(exercise)
    assert len(presets) == 3
    for preset in presets:
        cmp_res = compare_posture(mot, res, opts, preset)
        assert "단정하는 것이 아니라" in cmp_res.disclaimer
        assert cmp_res.group_rows and cmp_res.joint_rows and cmp_res.bullets


def test_bench_flare_sweep_monotonic_pectorals():
    lm, bar, _ = synthetic_series("bench", load_kg=60.0, n_reps=1)
    mot = to_motion(None, "bench", 1.75, 80.0, 60.0, landmarks_t=lm, bar_t=bar, fps=30.0, bar_position="hands")
    pec = {}
    for flare in (15.0, 45.0, 75.0):
        res = analyze(mot, AnalysisOptions(shoulder_flare_deg=flare))
        d = res.distribution("torque_impulse", "set").by_group_pct
        pec[flare] = float(d.get("pectorals", 0.0))
    # 팔꿈치를 붙이면(15°) 수평내전 모멘트(좌우 거리 ∝ sin f)가 작아 대흉근 비중이 가장 작다.
    # 벌릴수록 수평내전은 커지지만 굴곡축 모멘트 암은 줄어 45° 부근에서 최대가 된다(단조 증가 아님, 2026-11-29 물리 수정).
    assert pec[45.0] > pec[15.0] and pec[75.0] > pec[15.0], f"unexpected pec shares: {pec}"


def test_deadlift_and_ohp_posture_directions():
    # 데드리프트(60 kg 비포화 중량): 상체 세움(-8°) vs 상체 숙임(+8°) -> 허리(L5/S1) 토크 및 압축력 증가
    lm_d, bar_d, _ = synthetic_series("deadlift", load_kg=60.0, n_reps=1)
    mot_d = to_motion(None, "deadlift", 1.75, 80.0, 60.0, landmarks_t=lm_d, bar_t=bar_d, fps=30.0, bar_position="hands")
    opts = AnalysisOptions()
    res_d = analyze(mot_d, opts)
    presets_d = {p.key: p for p in get_posture_presets("deadlift")}
    cmp_up = compare_posture(mot_d, res_d, opts, presets_d["dl_upright"])
    cmp_hinge = compare_posture(mot_d, res_d, opts, presets_d["dl_hinge"])
    row_up = next(r for r in cmp_up.joint_rows if "허리" in r["관절"])
    row_hinge = next(r for r in cmp_hinge.joint_rows if "허리" in r["관절"])
    assert row_hinge["비교 자세 최대 토크 (Nm)"] > row_up["비교 자세 최대 토크 (Nm)"]
    assert row_hinge["비교 자세 최대 압축력 (N)"] > row_up["비교 자세 최대 압축력 (N)"]

    # OHP: 바를 몸에 가깝게(-5cm) vs 앞으로 쏠림(+5cm) -> 앞으로 쏠리면 허리 토크 증가
    lm_o, bar_o, _ = synthetic_series("ohp", load_kg=40.0, n_reps=1)
    mot_o = to_motion(None, "ohp", 1.75, 80.0, 40.0, landmarks_t=lm_o, bar_t=bar_o, fps=30.0, bar_position="hands")
    res_o = analyze(mot_o, opts)
    presets_o = {p.key: p for p in get_posture_presets("ohp")}
    cmp_close = compare_posture(mot_o, res_o, opts, presets_o["ohp_close"])
    cmp_fwd = compare_posture(mot_o, res_o, opts, presets_o["ohp_fwd"])
    l5_close = next(r for r in cmp_close.joint_rows if "허리" in r["관절"])["비교 자세 최대 토크 (Nm)"]
    l5_fwd = next(r for r in cmp_fwd.joint_rows if "허리" in r["관절"])["비교 자세 최대 토크 (Nm)"]
    assert l5_fwd > l5_close


def test_zero_rep_and_bodyweight_edge_cases():
    # 정지 자세 (0회 반복)
    lm, bar, _ = synthetic_series("squat", load_kg=60.0, n_reps=1)
    static_lm = {k: np.repeat(v[15:16], 30, axis=0) for k, v in lm.items()}
    static_bar = np.repeat(bar[15:16], 30, axis=0)
    mot0 = to_motion(None, "squat", 1.75, 80.0, 60.0, landmarks_t=static_lm, bar_t=static_bar, fps=30.0, bar_position="high_bar")
    res0 = analyze(mot0)
    build_report(res0, mot0, with_what_if=False)
    assert len(res0.reps) == 0
    ph0 = build_phase_comparison(res0, "squat")
    assert ph0.available is False and ph0.note
    rep0 = build_rep_breakdown(res0, "squat")
    assert rep0["rows"] == []
    snap0 = snapshot_at_frame(res0, 10)
    assert snap0.rep_index is None

    # 맨몸 스쿼트 (load_kg = 0)
    lm_bw, bar_bw, _ = synthetic_series("squat", load_kg=0.0, n_reps=1)
    mot_bw = to_motion(None, "squat", 1.75, 70.0, 0.0, landmarks_t=lm_bw, bar_t=bar_bw, fps=30.0, bar_position="high_bar")
    res_bw = analyze(mot_bw)
    build_report(res_bw, mot_bw, with_what_if=False)
    summ_bw = build_simple_summary(res_bw, "squat")
    assert summ_bw.target_pct > 0
    snap_bw = snapshot_at_frame(res_bw, res_bw.reps[0].bottom_idx)
    assert snap_bw.bar_force_n is None


def test_corrupted_history_recovers_and_multi_exercise(tmp_path):
    hp = tmp_path / "broken.json"
    hp.write_text("{not valid json!!!", encoding="utf-8")
    assert load_workout_history(hp) == []

    lm_s, bar_s, _ = synthetic_series("squat", load_kg=80.0, n_reps=1)
    res_s = analyze(to_motion(None, "squat", 1.75, 80.0, 80.0, landmarks_t=lm_s, bar_t=bar_s, fps=30.0, bar_position="high_bar"))
    lm_b, bar_b, _ = synthetic_series("bench", load_kg=60.0, n_reps=1)
    res_b = analyze(to_motion(None, "bench", 1.75, 80.0, 60.0, landmarks_t=lm_b, bar_t=bar_b, fps=30.0, bar_position="hands"))

    r1 = save_workout_record(res_s, "squat", memo="스쿼트 1", path=hp)
    r2 = save_workout_record(res_b, "bench", memo="벤치 1", path=hp)
    all_recs = load_workout_history(hp)
    assert [r["id"] for r in all_recs] == [r2["id"], r1["id"]]
    diff = compare_with_record(res_b, "bench", r2)
    assert diff["load_delta_kg"] == 0.0
    assert delete_workout_record("nonexistent", hp) is False
    assert delete_workout_record(r1["id"], hp) is True
    assert len(load_workout_history(hp)) == 1


def test_unstable_plate_cv_falls_back_to_height_scale():
    n = 30
    t = np.arange(n) / 30.0
    base_coords = {
        "ear": (300.0, 120.0), "shoulder": (300.0, 180.0), "elbow": (320.0, 260.0),
        "wrist": (340.0, 320.0), "index": (345.0, 330.0), "hip": (300.0, 340.0),
        "knee": (310.0, 480.0), "ankle": (300.0, 620.0), "heel": (290.0, 650.0), "foot_index": (330.0, 650.0),
    }
    kp = {"nose": np.column_stack([np.full(n, 325.0), np.full(n, 125.0), np.full(n, 0.95)])}
    for side in ("left", "right"):
        for mp_name, (x, y) in base_coords.items():
            kp[f"{side}_{mp_name}"] = np.column_stack([np.full(n, x), np.full(n, y), np.full(n, 0.95)])
    raw = RawPose(t=t, fps=30.0, width=640, height=720, keypoints=kp, backend="synthetic")

    # 지름이 심하게 흔들리는(CV > 0.15) 가짜 원판 트랙 주입
    noisy_diam = np.where(np.arange(n) % 2 == 0, 120.0, 180.0)
    fake_plate = PlateTrack(
        center_px=np.column_stack([np.full(n, 300.0), np.full(n, 180.0)]),
        diameter_px=noisy_diam,
        axis_ratio=np.full(n, 0.98),
        detect_frac=1.0,
    )
    with patch("core.vision.pose_extractor.track_plate", return_value=fake_plate):
        motion, _, _ = extract_motion(raw, "squat", 1.75, 80.0, 100.0, video_path="dummy.mp4", use_plate=True)
    assert motion.quality.calibration_method == "height"
    assert any("흔들려" in w for w in motion.quality.warnings)


@pytest.mark.parametrize("exercise,load_kg", [
    ("squat", 100.0),
    ("deadlift", 120.0),
    ("bench", 60.0),
    ("ohp", 40.0),
])
def test_all_four_exercises_demo_video_e2e(tmp_path, exercise, load_kg):
    mp4 = make_demo_video(exercise, tmp_path, height_m=1.75, load_kg=load_kg, n_reps=1)
    bar_pos = "high_bar" if exercise == "squat" else "hands"
    va = analyze_video(mp4, exercise, 1.75, 80.0, load_kg, bar_position=bar_pos, backend="ground_truth")
    ph = build_phase_comparison(va.result, exercise)
    assert ph.available is True
    idx = va.result.reps[0].bottom_idx
    rgb = render_frame_at(mp4, idx, va.result, va.transform, show_hud=False)
    assert rgb is not None and rgb.ndim == 3 and rgb.shape[2] == 3
