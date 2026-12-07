"""근육 파라미터 교체 전후 비교용: 합성 데모 4종의 reserve·관절 피크·부하 비율을 JSON 으로 출력.

    .venv\\Scripts\\python.exe tools\\compare_reserves.py > before.json
    (data/anatomy_params.json 교체)
    .venv\\Scripts\\python.exe tools\\compare_reserves.py > after.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from core.pipeline import analyze  # noqa: E402
from core.synthetic.generator import synthetic_series, to_motion  # noqa: E402

CASES = [("squat", 100, dict(knee_flex_bottom_deg=110)), ("deadlift", 140, {}), ("bench", 60, {}), ("ohp", 40, {})]


def main() -> None:
    out = {}
    for ex, load, kw in CASES:
        lm, bar, _ = synthetic_series(ex, load_kg=load, n_reps=1, **kw)
        mot = to_motion(None, ex, 1.75, 80.0, load, landmarks_t=lm, bar_t=bar, fps=30.0,
                        bar_position="high_bar" if ex == "squat" else "hands")
        r = analyze(mot)
        d = {"reserve": {k: round(v, 3) for k, v in r.reserve_usage.items()}}
        for j in r.joints:
            d[j.joint] = dict(M=round(float(np.max(np.abs(j.net_moment_nm))), 0),
                              C=round(float(np.max(j.contact_compression_n)), 0),
                              S=round(float(j.contact_shear_n[np.argmax(np.abs(j.contact_shear_n))]), 0))
        dist = [x for x in r.distributions if x.scope == "set" and x.method == "torque_impulse"]
        if dist:
            d["groups"] = {k: round(v, 1) for k, v in dist[0].by_group_pct.items()}
            d["roles"] = {k: round(v, 1) for k, v in dist[0].by_role_pct.items()}
        d["peak_act"] = {m.muscle: round(float(np.max(m.activation)), 2) for m in r.muscles}
        out[f"{ex}{load}"] = d
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
