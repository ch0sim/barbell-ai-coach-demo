"""합성 2D 영상(MP4, H.264) + 정답 키포인트 사이드카(JSON) 렌더러 (DESIGN §11).

막대 인형은 MediaPipe 가 사람으로 인식하지 못하므로, E2E 테스트는 사이드카를 읽는
GroundTruthBackend 로 '영상 디코딩 → 원판 검출 → 필터 → 물리 → 리포트' 전 구간을 검증한다.

yaw_deg: 정측면에서 카메라가 돌아간 각도(촬영 각도 진단 테스트용). 좌/우 랜드마크가 내외측(z)으로
떨어져 있어 yaw 가 있으면 이미지에서 좌우가 벌어지고, 시상면 거리는 cos(yaw) 만큼 줄어든다.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

# 내외측 반폭 (신장 대비, 우측 +). 어깨·골반은 Drillis & Contini 너비의 1/2, 나머지는 합성용 근사
ML_HALF = {"shoulder": 0.259 / 2, "elbow": 0.259 / 2 + 0.01, "wrist": 0.12, "knuckle": 0.12, "hip": 0.191 / 2,
           "knee": 0.06, "ankle": 0.06, "heel": 0.06, "toe": 0.07, "ear": 0.04}
MP_NAMES = {"ear": "ear", "shoulder": "shoulder", "elbow": "elbow", "wrist": "wrist", "knuckle": "index",
            "hip": "hip", "knee": "knee", "ankle": "ankle", "heel": "heel", "toe": "foot_index"}
BONES = [("ear", "shoulder"), ("shoulder", "elbow"), ("elbow", "wrist"), ("wrist", "knuckle"), ("shoulder", "hip"),
         ("hip", "knee"), ("knee", "ankle"), ("ankle", "heel"), ("heel", "toe"), ("ankle", "toe")]


def _anterior(lm_frame: dict[str, np.ndarray]) -> np.ndarray:
    ax = lm_frame["shoulder"] - lm_frame["hip"]
    ax = ax / max(np.linalg.norm(ax), 1e-9)
    return np.array([ax[1], -ax[0]])     # R(-90°)


def project(lm_t: dict[str, np.ndarray], bar_t: np.ndarray, height_m: float, yaw_deg: float = 0.0
            ) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """세계(m) → 카메라 평면(m). 반환: {'right_<name>'|'left_<name>'|'nose': (N,2)}, bar (N,2)."""
    c, s = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
    out: dict[str, np.ndarray] = {}
    for name, xy in lm_t.items():
        half = ML_HALF.get(name, 0.0) * height_m
        for side, z in (("right", +half), ("left", -half)):
            out[f"{side}_{name}"] = np.stack([xy[:, 0] * c + z * s, xy[:, 1]], axis=1)
    n = len(bar_t)
    nose = np.stack([lm_t["ear"][i] + 0.09 * _anterior({k: v[i] for k, v in lm_t.items()}) for i in range(n)])
    out["nose"] = np.stack([nose[:, 0] * c, nose[:, 1]], axis=1)
    bar = np.stack([bar_t[:, 0] * c, bar_t[:, 1]], axis=1)  # 바 축 중심(z=0) — 근측 원판 중심과 같은 시상면 위치
    return out, bar


def render(lm_t: dict[str, np.ndarray], bar_t: np.ndarray, fps: float, out_path: str | Path, height_m: float = 1.75,
           yaw_deg: float = 0.0, mirror: bool = False, plate_diameter_m: float = 0.45, size: tuple[int, int] = (960, 720),
           meta: dict | None = None) -> dict:
    """MP4 + 사이드카 JSON 저장. 반환: 사이드카 dict."""
    import imageio_ffmpeg

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    W, Hh = size
    proj, bar = project(lm_t, bar_t, height_m, yaw_deg)
    scale = 2.4 / Hh                                  # m/px
    allx = np.concatenate([v[:, 0] for v in proj.values()])
    cx = 0.5 * (allx.min() + allx.max())
    sign = -1.0 if mirror else 1.0
    u0, v0 = W / 2 - sign * cx / scale, Hh - 40

    def px(p: np.ndarray) -> np.ndarray:
        return np.stack([u0 + sign * p[..., 0] / scale, v0 - p[..., 1] / scale], axis=-1)

    P = {k: px(v) for k, v in proj.items()}
    B = px(bar)
    plate_r = plate_diameter_m / 2 / scale
    plate_rx = plate_r * abs(np.cos(np.radians(yaw_deg)))
    n = len(bar_t)

    writer = imageio_ffmpeg.write_frames(str(out_path), (W, Hh), fps=fps, codec="libx264", pix_fmt_out="yuv420p",
                                         quality=8, macro_block_size=8)
    writer.send(None)
    frames_json = []
    for i in range(n):
        img = np.full((Hh, W, 3), 245, np.uint8)
        cv2.line(img, (0, int(v0)), (W, int(v0)), (120, 120, 120), 2)
        for side, col, th in (("left", (170, 170, 200), 5), ("right", (30, 60, 200), 9)):
            for a, b in BONES:
                pa, pb = P[f"{side}_{a}"][i], P[f"{side}_{b}"][i]
                cv2.line(img, tuple(np.round(pa).astype(int)), tuple(np.round(pb).astype(int)), col, th, cv2.LINE_AA)
        head = P["right_ear"][i]
        cv2.circle(img, tuple(np.round(head).astype(int)), int(0.06 * height_m / scale), (130, 130, 130), 3, cv2.LINE_AA)
        bc = tuple(np.round(B[i]).astype(int))
        # 바깥 지름 = 실제 원판 지름 (테두리는 안쪽에 그림)
        cv2.ellipse(img, bc, (int(round(plate_rx)), int(round(plate_r))), 0, 0, 360, (40, 40, 40), -1, cv2.LINE_AA)
        cv2.ellipse(img, bc, (max(1, int(round(plate_rx - 2))), int(round(plate_r - 2))), 0, 0, 360, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.circle(img, bc, max(3, int(0.025 / scale)), (200, 200, 200), -1, cv2.LINE_AA)
        writer.send(cv2.cvtColor(img, cv2.COLOR_BGR2RGB).tobytes())
        fr = {"nose": [float(P["nose"][i][0]), float(P["nose"][i][1]), 1.0]}
        for side in ("left", "right"):
            for name, mp in MP_NAMES.items():
                p = P[f"{side}_{name}"][i]
                fr[f"{side}_{mp}"] = [float(p[0]), float(p[1]), 0.99 if side == "right" else 0.6]
        frames_json.append(fr)
    writer.close()

    side = {
        "fps": fps, "width": W, "height": Hh, "n_frames": n, "scale_m_per_px": scale, "yaw_deg": yaw_deg,
        "mirror": mirror, "plate_diameter_m": plate_diameter_m,
        "bar_px": B.tolist(), "frames": frames_json, "meta": meta or {},
    }
    out_path.with_suffix(".json").write_text(json.dumps(side), encoding="utf-8")
    return side


def make_demo_video(exercise: str, out_dir: str | Path, height_m: float = 1.75, fps: float = 30.0, yaw_deg: float = 0.0,
                    mirror: bool = False, n_reps: int = 3, lean_drift_per_rep_deg: float = 0.0,
                    load_kg: float | None = None) -> Path:
    from core.synthetic.generator import EXERCISE_DEFAULTS, synthetic_series

    load_kg = EXERCISE_DEFAULTS[exercise]["load"] if load_kg is None else load_kg
    lm_t, bar_t, t = synthetic_series(exercise, height_m, n_reps=n_reps, fps=fps,
                                      lean_drift_per_rep_deg=lean_drift_per_rep_deg, load_kg=load_kg)
    suffix = (f"_yaw{int(yaw_deg)}" if yaw_deg else "") + ("_mirror" if mirror else "") \
        + (f"_drift{lean_drift_per_rep_deg:g}" if lean_drift_per_rep_deg else "") + f"_{load_kg:g}kg_{int(round(height_m * 100))}cm"
    path = Path(out_dir) / f"demo_{exercise}{suffix}.mp4"
    render(lm_t, bar_t, fps, path, height_m, yaw_deg, mirror,
           meta={"exercise": exercise, "height_m": height_m, "body_mass_kg": 80.0, "suggested_load_kg": load_kg})
    return path
