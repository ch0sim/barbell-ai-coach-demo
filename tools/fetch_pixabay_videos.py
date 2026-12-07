"""Pixabay(무료 라이선스) 테스트 영상을 samples/real/ 로 받고 SOURCES.json 에 출처를 기록한다.

    .venv\\Scripts\\python.exe tools\\fetch_pixabay_videos.py

CDN 의 작은 해상도(_small → _medium → _large 순)를 받는다. Pixabay Content License: 무료·출처 표기 불필요.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "samples" / "real"
UA = {"User-Agent": "Mozilla/5.0 (biomech-load-analyzer local test)"}

# (CDN 경로 접두, 로컬 이름, 종목, 페이지, 카메라 메모)
FILES = [
    ("https://cdn.pixabay.com/video/2021/03/05/67000-521238829", "pixabay_deadlift_67000.mp4", "deadlift",
     "https://pixabay.com/videos/crossfit-gym-workout-training-67000/", "뒤-사선"),
    ("https://cdn.pixabay.com/video/2021/03/05/66999-521238821", "pixabay_bench_66999.mp4", "bench",
     "https://pixabay.com/videos/crossfit-gym-workout-training-66999/", "발 쪽 사선"),
    ("https://cdn.pixabay.com/video/2019/12/20/30417-381526052", "pixabay_row_30417.mp4", "row",
     "https://pixabay.com/videos/training-crossfit-fitness-sport-30417/", "앞-사선, 벤트오버 바벨"),
]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    meta_path = OUT / "SOURCES.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    for prefix, local, ex, page, cam in FILES:
        dst = OUT / local
        used = None
        for size in ("small", "medium", "large"):
            url = f"{prefix}_{size}.mp4"
            if dst.exists():
                used = meta.get(local, {}).get("url", url)
                break
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
                    dst.write_bytes(r.read())
                used = url
                break
            except urllib.error.HTTPError:
                continue
        if used is None:
            print("실패:", local)
            continue
        meta[local] = {"exercise": ex, "url": used, "page": page, "license": "Pixabay Content License",
                       "size_mb": round(dst.stat().st_size / 1e6, 2), "camera": cam,
                       "expected": {"side_view": False}}
        print(f"받음: {local} {meta[local]['size_mb']} MB ({used.rsplit('_', 1)[-1]})")
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
