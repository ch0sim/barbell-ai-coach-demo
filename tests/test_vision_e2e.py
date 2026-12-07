"""3단계: 합성 영상 E2E (DESIGN §12).

합성 막대 인형 영상(H.264)을 실제로 디코딩하고, 원판 검출·캘리브레이션·필터·역동역학·정적 최적화·리포트까지
실제 경로를 탄다. 포즈 키포인트만 GroundTruthBackend(사이드카 정답 + 노이즈)로 대체한다 —
막대 인형은 MediaPipe 가 사람으로 인식하지 못하기 때문 (MediaPipe 자체는 test_mediapipe_smoke 에서 로드만 확인).
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from core.pipeline import AnalysisOptions, analyze
from core.reporting.export import result_to_json
from core.run import analyze_video
from core.synthetic.generator import EXERCISE_DEFAULTS, synthetic_series, to_motion
from core.synthetic.render_video import make_demo_video
from core.vision.pose_backends import GroundTruthBackend
from core.vision.pose_extractor import extract_motion

H, BM = 1.75, 80.0
BAR = {"squat": "high_bar", "deadlift": "hands", "bench": "hands", "ohp": "hands"}


@pytest.fixture(scope="module")
def vids(tmp_path_factory):
    d = tmp_path_factory.mktemp("vids")
    out = {ex: make_demo_video(ex, d) for ex in ("squat", "deadlift", "bench")}
    out["squat_mirror"] = make_demo_video("squat", d, mirror=True)
    out["squat_drift"] = make_demo_video("squat", d, lean_drift_per_rep_deg=4.0)
    for yaw in (15, 30):
        out[f"squat_yaw{yaw}"] = make_demo_video("squat", d, yaw_deg=yaw)
    return out


def _truth(ex: str):
    lm, bar, t = synthetic_series(ex, fps=30)
    return analyze(to_motion(None, ex, H, BM, EXERCISE_DEFAULTS[ex]["load"], fps=30, landmarks_t=lm, bar_t=bar))


def _video(path, ex, noise=1.0, dropout=0.0):
    raw = GroundTruthBackend(noise_px=noise, dropout=dropout, seed=3).extract(path)
    m, tf, info = extract_motion(raw, ex, H, BM, EXERCISE_DEFAULTS[ex]["load"], BAR[ex], video_path=str(path))
    return m, tf, info, raw


@pytest.mark.parametrize("ex,joints", [("squat", ["knee", "hip", "l5s1"]), ("deadlift", ["hip", "l5s1"]),
                                       ("bench", ["shoulder"])])
def test_video_path_matches_ground_truth_peaks(vids, ex, joints):
    m, tf, info, raw = _video(vids[ex], ex)
    rv, rt = analyze(m), _truth(ex)
    assert len(rv.reps) == 3 == len(rt.reps)
    for j in joints:
        a, b = rt.joint(j).peaks["moment_nm"].value, rv.joint(j).peaks["moment_nm"].value
        assert abs(b - a) / abs(a) < 0.05, (ex, j, a, b)


def test_calibration_recovers_scale(vids):
    m, tf, info, raw = _video(vids["squat"], "squat", noise=0.0)
    true_s = raw.extra["sidecar"]["scale_m_per_px"]
    assert m.quality.calibration_method == "plate+height"
    assert abs(tf.scale_m_per_px - true_s) / true_s < 0.02
    assert info["plate"].detect_frac > 0.9
    bar_err = np.linalg.norm(info["bar_px"] - raw.extra["bar_px"], axis=1)
    assert np.median(bar_err) < 1.5                                      # 원판 중심 = 바 축 (px)


def test_side_view_score_tracks_yaw(vids):
    scores, yaws = [], []
    for key, yaw in (("squat", 0), ("squat_yaw15", 15), ("squat_yaw30", 30)):
        m, *_ = _video(vids[key], "squat", noise=0.0)
        scores.append(m.quality.side_view_score)
        yaws.append(m.quality.yaw_deviation_deg)
        assert abs(m.quality.yaw_deviation_deg - yaw) < 3.0, (yaw, m.quality.yaw_deviation_deg)
    assert scores[0] > scores[1] > scores[2]
    m30, *_ = _video(vids["squat_yaw30"], "squat")
    assert m30.quality.accuracy_tier == "D" and m30.quality.warnings


def test_mirrored_video_gives_same_result(vids):
    # 반전 처리 자체를 검증하므로 노이즈 없이 비교 (같은 시드 노이즈도 반전 좌표에선 다르게 얹힘)
    a, tfa, *_ = _video(vids["squat"], "squat", noise=0.0)
    b, tfb, *_ = _video(vids["squat_mirror"], "squat", noise=0.0)
    assert tfa.facing == 1.0 and tfb.facing == -1.0
    ra, rb = analyze(a), analyze(b)
    for j in ("ankle", "knee", "hip", "l5s1"):
        pa, pb = ra.joint(j).peaks["moment_nm"].value, rb.joint(j).peaks["moment_nm"].value
        assert abs(pa - pb) / abs(pa) < 0.02, (j, pa, pb)


def test_dropouts_are_tolerated(vids):
    m, *_ = _video(vids["squat"], "squat", dropout=0.05)
    r = analyze(m)
    assert len(r.reps) == 3


def test_full_report_and_json(vids, tmp_path):
    va = analyze_video(vids["squat_drift"], "squat", H, BM, 100.0, "high_bar", backend="ground_truth",
                       backend_kwargs={"noise_px": 1.0})
    f = va.result.report.findings
    assert any(s.startswith("[부하 분배·토크 충격량 기준]") for s in f)
    assert any(s.startswith("[반복 간 변화]") for s in f)                # 반복마다 4° 더 숙임
    assert any(s.startswith("[민감도·정적 근사]") for s in f)
    per = va.result.report.metrics["per_rep"]
    assert per[-1]["trunk_lean_deg"] - per[0]["trunk_lean_deg"] > 5.0
    assert per[-1]["group_pct"]["erectors"] > per[0]["group_pct"]["erectors"]
    wi = va.result.report.sensitivity["trunk_lean_what_if"]["change"]
    assert wi["l5s1_moment_nm"] > 0 and wi["erectors_pct"] > 0
    d = json.loads(result_to_json(va.result))
    assert d["joints"] and d["muscles"] and d["report"]["findings"]
    small = json.loads(result_to_json(va.result, include_series=False))
    assert "net_moment_nm" not in small["joints"][0]
    assert len(result_to_json(va.result, include_series=False)) < 0.5 * len(result_to_json(va.result))


def test_overlay_video_is_written(vids):
    from core.vision.overlay import render_overlay
    from core.vision.video_io import probe
    va = analyze_video(vids["bench"], "bench", H, BM, 60.0, backend="ground_truth", with_what_if=False)
    out = render_overlay(vids["bench"], vids["bench"].with_name("bench_overlay.mp4"), va.result, va.transform)
    info = probe(out)
    assert info.n_frames >= len(va.result.time_s) - 2


def test_llm_number_guard():
    from core.reporting.llm_enhancer import numbers_grounded
    src = {"findings": ["피크 L5/S1 압축 9,390 N"], "pct": 22.2}
    assert numbers_grounded("압축력은 약 9,390 N 이고 비율은 22.2% 입니다.", src)[0]
    ok, bad = numbers_grounded("압축력은 약 12,000 N 입니다.", src)
    assert not ok and bad


def test_mediapipe_backend_loads_model():
    """MediaPipe Tasks 모델 파일이 있으면 랜드마커 생성까지 확인 (실제 사람 영상 정확도는 별도 검증 필요)."""
    from core.vision.pose_backends import MODELS_DIR, MediaPipeBackend
    if not (MODELS_DIR / "pose_landmarker_full.task").exists():
        pytest.skip("모델 파일 없음")
    import mediapipe as mp
    from mediapipe.tasks.python import vision
    b = MediaPipeBackend()
    opts = vision.PoseLandmarkerOptions(base_options=b.base_options(), running_mode=vision.RunningMode.IMAGE)
    with vision.PoseLandmarker.create_from_options(opts) as lm:
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.zeros((256, 256, 3), np.uint8))
        res = lm.detect(img)
        assert res.pose_landmarks == []           # 빈 화면 → 사람 없음
