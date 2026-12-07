"""실제 영상 회귀 테스트 (느림: MediaPipe 실행). 기본은 건너뛴다.

    $env:RUN_REAL_VIDEOS='1'; .\\.venv\\Scripts\\python.exe -m pytest tests\\test_real_videos.py -v

samples/real/SOURCES.json 의 expected(사람이 영상을 보고 적은 정답)와 비교한다.
  side_view: 측면 영상이면 경고가 없어야 하고, 사선이면 경고가 떠야 한다.
  reps_approx: 반복 수가 ±2 이내.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
REAL = ROOT / "samples" / "real"
META = json.loads((REAL / "SOURCES.json").read_text(encoding="utf-8")) if (REAL / "SOURCES.json").exists() else {}
CASES = [k for k, v in META.items() if not v.get("skip") and (REAL / k).exists()]

pytestmark = pytest.mark.skipif(os.environ.get("RUN_REAL_VIDEOS") != "1" or not CASES,
                                reason="RUN_REAL_VIDEOS=1 일 때만 실행 (samples/real 영상 필요)")


@pytest.mark.parametrize("name", CASES)
def test_real_video(name):
    import sys
    sys.path.insert(0, str(ROOT / "tools"))
    from run_real_videos import run_one     # noqa: PLC0415

    row = run_one(REAL / name, META[name])
    assert row["status"] == "ok", row.get("trace", row["status"])
    assert row["reps"] >= 1
    exp = META[name].get("expected", {})
    if "side_view" in exp:
        assert row["checks"]["side_view_detect"], (name, row["side_view_score"], row["yaw_deg"])
    if "reps_approx" in exp:
        assert abs(row["reps"] - exp["reps_approx"]) <= 2, (name, row["reps"], exp["reps_approx"])
