"""Wikimedia Commons 의 공개 라이선스 운동 영상(테스트용)을 samples/real/ 로 받고 출처·라이선스를 기록한다.

    .venv\\Scripts\\python.exe tools\\fetch_commons_videos.py

받는 파일 목록은 FILES 에 고정. CC BY / CC BY-SA 는 저작자 표시가 필요하므로 SOURCES.json 에 저작자·라이선스·원본 URL 을 남긴다.
"""

from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "samples" / "real"
UA = {"User-Agent": "biomech-load-analyzer-test/0.1 (local testing)"}
API = "https://commons.wikimedia.org/w/api.php"

# (Commons 파일 이름, 로컬 이름, 종목, 메모)
FILES = [
    ("File:Deadlift - exercise demonstration video.webm", "commons_deadlift_demo.webm", "deadlift", ""),
    ("File:Bench press - exercise demonstration video.webm", "commons_bench_demo.webm", "bench", ""),
    ("File:Bent-over row - exercise demonstration video.webm", "commons_row_demo.webm", "row", ""),
    ("File:Shoulder press - exercise demonstration video.webm", "commons_ohp_demo.webm", "ohp", ""),
    ("File:Barbell back squat exercise demonstration.webm", "commons_squat_demo.webm", "squat", "세로 영상"),
    ("File:PesoMuerto.webm", "commons_deadlift_pesomuerto.webm", "deadlift", ""),
    ("File:Muscle Strengthening at the Gym - Overhead Press.webm", "commons_ohp_gym.webm", "ohp", "저해상도 320x240"),
    ("File:Goldenberg bench press world record 156kg 2020.webm", "commons_bench_goldenberg.webm", "bench", "대회 영상"),
]
MAX_MB = 30


def info(title: str) -> dict:
    q = {"action": "query", "format": "json", "titles": title, "prop": "imageinfo",
         "iiprop": "url|size|mime|extmetadata", "iiextmetadatafilter": "LicenseShortName|Artist|LicenseUrl"}
    with urllib.request.urlopen(urllib.request.Request(API + "?" + urllib.parse.urlencode(q), headers=UA), timeout=30) as r:
        pages = json.load(r)["query"]["pages"]
    return next(iter(pages.values()))["imageinfo"][0]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    meta_path = OUT / "SOURCES.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    for title, local, ex, note in FILES:
        ii = info(title)
        mb = ii["size"] / 1e6
        if mb > MAX_MB:
            print(f"건너뜀 (너무 큼 {mb:.1f} MB): {title}")
            continue
        dst = OUT / local
        if not dst.exists():
            for attempt in range(4):                      # 429(요청 과다)이면 기다렸다 다시
                try:
                    with urllib.request.urlopen(urllib.request.Request(ii["url"], headers=UA), timeout=120) as r:
                        dst.write_bytes(r.read())
                    break
                except urllib.error.HTTPError as e:
                    if e.code != 429 or attempt == 3:
                        raise
                    time.sleep(20 * (attempt + 1))
            time.sleep(3)
        em = ii.get("extmetadata", {})
        meta[local] = {"exercise": ex, "commons_title": title, "url": ii["url"],
                       "page": "https://commons.wikimedia.org/wiki/" + urllib.parse.quote(title.replace(" ", "_")),
                       "license": em.get("LicenseShortName", {}).get("value", ""),
                       "artist_html": em.get("Artist", {}).get("value", ""),
                       "size_mb": round(mb, 2), "resolution": f"{ii.get('width')}x{ii.get('height')}", "note": note}
        print(f"받음: {local}  {mb:.2f} MB  {meta[local]['license']}")
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
