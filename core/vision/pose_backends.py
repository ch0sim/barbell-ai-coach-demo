"""포즈 백엔드 (DESIGN §5.1).

- MediaPipeBackend: mediapipe Tasks API PoseLandmarker (VIDEO 모드). 레거시 mp.solutions 는 1.x 에서 제거됨.
- GroundTruthBackend: 합성 영상 사이드카 JSON 의 정답 키포인트 (+ 노이즈/결측 주입).
출력 키포인트 이름: nose, {left,right}_{ear,shoulder,elbow,wrist,index,hip,knee,ankle,heel,foot_index}
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from core.vision.video_io import iter_frames, probe

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
MP_INDEX = {
    "nose": 0, "left_ear": 7, "right_ear": 8, "left_shoulder": 11, "right_shoulder": 12, "left_elbow": 13,
    "right_elbow": 14, "left_wrist": 15, "right_wrist": 16, "left_index": 19, "right_index": 20, "left_hip": 23,
    "right_hip": 24, "left_knee": 25, "right_knee": 26, "left_ankle": 27, "right_ankle": 28, "left_heel": 29,
    "right_heel": 30, "left_foot_index": 31, "right_foot_index": 32,
}


@dataclass
class RawPose:
    t: np.ndarray                                  # (N,) [s]
    keypoints: dict[str, np.ndarray]               # name → (N,3) [u px, v px, visibility 0~1]
    width: int
    height: int
    fps: float
    backend: str
    extra: dict = field(default_factory=dict)      # world landmarks 등


class MediaPipeBackend:
    name = "mediapipe"

    def __init__(self, model: str = "full", min_conf: float = 0.5):
        self.model_path = MODELS_DIR / f"pose_landmarker_{model}.task"
        if not self.model_path.exists():
            raise FileNotFoundError(f"MediaPipe 모델 파일이 없습니다: {self.model_path} (README 의 모델 다운로드 안내 참고)")
        self.min_conf = min_conf

    def base_options(self):
        """모델을 바이트로 넘긴다. MediaPipe C 라이브러리는 한글 등 비ASCII 경로의 파일을 열지 못한다
        (실측: 'Unable to open file at ...\\클로드\\...', errno=-1)."""
        from mediapipe.tasks import python as mp_python
        return mp_python.BaseOptions(model_asset_buffer=self.model_path.read_bytes())

    def extract(self, video_path: str | Path, max_frames: int | None = None) -> RawPose:
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        info = probe(video_path)
        opts = vision.PoseLandmarkerOptions(
            base_options=self.base_options(),
            running_mode=vision.RunningMode.VIDEO, num_poses=1,
            min_pose_detection_confidence=self.min_conf, min_tracking_confidence=self.min_conf,
        )
        ts, rows, world_z = [], [], []
        last_ms = -1
        with vision.PoseLandmarker.create_from_options(opts) as lm:
            for i, t, frame in iter_frames(video_path, max_frames):
                import cv2
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                ms = max(int(round(t * 1000)), last_ms + 1)   # 단조 증가 타임스탬프 필수
                last_ms = ms
                res = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ms)
                ts.append(t)
                if res.pose_landmarks:
                    pts = res.pose_landmarks[0]
                    rows.append([[p.x * info.width, p.y * info.height, getattr(p, "visibility", 1.0) or 0.0] for p in pts])
                    wz = res.pose_world_landmarks[0] if res.pose_world_landmarks else None
                    world_z.append([p.z for p in wz] if wz else [np.nan] * 33)
                else:
                    rows.append([[np.nan, np.nan, 0.0]] * 33)
                    world_z.append([np.nan] * 33)
        arr = np.asarray(rows, float)
        kp = {name: arr[:, idx, :] for name, idx in MP_INDEX.items()}
        wz = np.asarray(world_z, float)
        return RawPose(np.asarray(ts), kp, info.width, info.height, info.fps, self.name,
                       extra={"world_z": {name: wz[:, idx] for name, idx in MP_INDEX.items()}})


class GroundTruthBackend:
    """합성 영상의 사이드카 JSON 을 읽는다. 영상 디코딩은 실제로 수행해 프레임 수·시간을 확인한다."""

    name = "ground_truth"

    def __init__(self, noise_px: float = 0.0, dropout: float = 0.0, seed: int = 0):
        self.noise_px, self.dropout, self.seed = noise_px, dropout, seed

    def extract(self, video_path: str | Path, max_frames: int | None = None) -> RawPose:
        side = json.loads(Path(video_path).with_suffix(".json").read_text(encoding="utf-8"))
        ts = [t for _, t, _ in iter_frames(video_path, max_frames)]
        n = min(len(ts), side["n_frames"])
        if n == 0:
            raise IOError("영상 프레임을 읽지 못했습니다")
        rng = np.random.default_rng(self.seed)
        names = side["frames"][0].keys()
        kp = {}
        for name in names:
            a = np.asarray([side["frames"][i][name] for i in range(n)], float)
            if self.noise_px:
                a[:, :2] += rng.normal(0, self.noise_px, (n, 2))
            if self.dropout:
                drop = rng.random(n) < self.dropout
                a[drop, 2] = 0.0
            kp[name] = a
        fps = float(side["fps"])
        t = np.arange(n) / fps                 # 사이드카는 등간격으로 렌더됨
        return RawPose(t, kp, side["width"], side["height"], fps, self.name,
                       extra={"sidecar": {k: side[k] for k in ("scale_m_per_px", "yaw_deg", "mirror", "plate_diameter_m")},
                              "bar_px": np.asarray(side["bar_px"][:n], float)})


def get_backend(name: str, **kw):
    if name == "mediapipe":
        return MediaPipeBackend(**kw)
    if name == "ground_truth":
        return GroundTruthBackend(**kw)
    if name == "yolo":
        raise NotImplementedError("YOLO-Pose 백엔드는 선택 의존성(ultralytics) 설치 후 사용하도록 예약되어 있습니다")
    raise ValueError(name)
