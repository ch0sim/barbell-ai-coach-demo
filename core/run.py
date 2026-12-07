"""상위 진입점: 영상(Mode A) / OpenSim 파일(Mode B) → 결과 + 리포트."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core.pipeline import AnalysisOptions, analyze
from core.reporting.analyzer import build_report
from core.schemas import BiomechanicsResult, MotionSequence


@dataclass
class VideoAnalysis:
    motion: MotionSequence
    result: BiomechanicsResult
    transform: Any
    info: dict


def analyze_video(video_path: str | Path, exercise: str, height_m: float, body_mass_kg: float, load_kg: float,
                  bar_position: str = "hands", plate_diameter_m: float = 0.45, backend: str = "mediapipe",
                  backend_kwargs: dict | None = None, opts: AnalysisOptions | None = None,
                  with_what_if: bool = True) -> VideoAnalysis:
    from core.vision.pose_backends import get_backend
    from core.vision.pose_extractor import extract_motion

    raw = get_backend(backend, **(backend_kwargs or {})).extract(video_path)
    motion, tf, info = extract_motion(raw, exercise, height_m, body_mass_kg, load_kg, bar_position, plate_diameter_m,
                                      video_path=str(video_path))
    result = analyze(motion, opts)
    build_report(result, motion, with_what_if=with_what_if)
    return VideoAnalysis(motion, result, tf, info)


def analyze_motion(motion: MotionSequence, opts: AnalysisOptions | None = None, with_what_if: bool = True) -> BiomechanicsResult:
    result = analyze(motion, opts)
    build_report(result, motion, with_what_if=with_what_if)
    return result
