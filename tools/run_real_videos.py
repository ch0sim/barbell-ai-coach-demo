"""samples/real/ 의 실제 영상들을 전체 파이프라인(MediaPipe → 역학 → 리포트)으로 돌려 회귀 표를 만든다.

    .venv\\Scripts\\python.exe tools\\run_real_videos.py            # 전부
    .venv\\Scripts\\python.exe tools\\run_real_videos.py squat      # 파일 이름에 'squat' 포함된 것만

samples/real/SOURCES.json 의 exercise 와 (있으면) expected 값을 쓴다.
expected 예: {"reps": 5, "side_view": false}  — 사람이 영상을 보고 적은 정답. 결과를 tools/real_video_report.json 에 쓴다.
"""

from __future__ import annotations

import json
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.exercises import list_exercises  # noqa: E402
from core.reporting.form_check import build_form_check  # noqa: E402
from core.reporting.simple_summary import build_simple_summary  # noqa: E402
from core.run import analyze_video  # noqa: E402

REAL = ROOT / "samples" / "real"


def run_one(path: Path, meta: dict) -> dict:
    ex = meta["exercise"]
    out = {"file": path.name, "exercise": ex, "license": meta.get("license", ""), "expected": meta.get("expected", {})}
    if ex not in list_exercises():
        out["status"] = f"skipped: 지원하지 않는 종목 '{ex}'"
        return out
    t0 = time.time()
    try:
        va = analyze_video(path, ex, meta.get("height_m", 1.75), meta.get("mass_kg", 75.0), meta.get("load_kg", 60.0),
                           meta.get("bar_position", "high_bar" if ex == "squat" else "hands"), 0.45, "mediapipe", {}, None)
    except Exception as e:  # noqa: BLE001
        out["status"] = f"error: {type(e).__name__}: {e}"
        out["trace"] = traceback.format_exc()[-1500:]
        return out
    r = va.result
    q = r.quality
    s = build_simple_summary(r, ex)
    out.update({
        "status": "ok", "seconds": round(time.time() - t0, 1), "frames": len(r.time_s),
        "side_view_score": q.side_view_score, "yaw_deg": q.yaw_deviation_deg, "tier": str(q.accuracy_tier),
        "calibration": q.calibration_method, "calib_conf": q.calibration_confidence,
        "keypoint_conf": q.mean_keypoint_confidence, "reps": len(r.reps),
        "reserve_max": round(100 * max(r.reserve_usage.values()), 1) if r.reserve_usage else None,
        "quality_badge": s.quality_badge, "movers": [(lab, round(v, 1)) for _, lab, v in s.movers[:4]],
        "form": [(i.title, i.status) for i in build_form_check(r, ex)], "warnings": q.warnings,
    })
    exp = out["expected"]
    checks = {}
    if "reps" in exp:
        checks["reps"] = out["reps"] == exp["reps"]
    if "side_view" in exp and q.side_view_score is not None:
        # 측면이 아니면 경고(점수 < 60 또는 yaw ≥ 20°)가 떠야 한다
        warned = q.side_view_score < 60 or (q.yaw_deviation_deg or 0) >= 20
        checks["side_view_detect"] = (not warned) if exp["side_view"] else warned
    out["checks"] = checks
    return out


def main() -> None:
    meta_all = json.loads((REAL / "SOURCES.json").read_text(encoding="utf-8"))
    filt = sys.argv[1] if len(sys.argv) > 1 else ""
    rows = []
    for name, meta in meta_all.items():
        if filt and filt not in name:
            continue
        if meta.get("skip"):
            rows.append({"file": name, "status": f"skipped: {meta['skip']}"})
            continue
        print(f"... {name}", flush=True)
        row = run_one(REAL / name, meta)
        rows.append(row)
        print(json.dumps({k: v for k, v in row.items() if k != "trace"}, ensure_ascii=False), flush=True)
    rep = ROOT / "tools" / "real_video_report.json"
    old = json.loads(rep.read_text(encoding="utf-8")) if (rep.exists() and filt) else {}
    old.update({r["file"]: r for r in rows})
    rep.write_text(json.dumps(old, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
