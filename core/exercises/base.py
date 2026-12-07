"""운동 플러그인 (DESIGN §8).

새 운동 = data/exercises/<id>.json + core/biomechanics/chains.CHAINS[<id>] (+ 필요하면 metrics 를 덮어쓰는 서브클래스).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from core.biomechanics.chains import CHAINS, Chain

EX_DIR = Path(__file__).resolve().parents[2] / "data" / "exercises"


@dataclass
class ExercisePlugin:
    id: str
    display_name: str
    load_point: str
    default_bar_position: str
    rep_signal: str
    first_phase: str
    dofs: list[str]
    key_joints: list[str]
    group_roles: dict[str, str]
    report_groups: list[str]
    default_shoulder_flare_deg: float = 0.0
    config: dict[str, Any] = field(default_factory=dict)

    @property
    def chain(self) -> Chain:
        return CHAINS[self.id]

    def metrics(self, landmarks: dict[str, np.ndarray], angles: dict[str, np.ndarray], bar: np.ndarray) -> dict[str, Any]:
        """운동별 기구학 지표 (서브클래스에서 확장). 기본: 상체 전경각, 바-발중앙 수평 편차."""
        out: dict[str, Any] = {}
        if "trunk_lean" in angles:
            out["trunk_lean_deg"] = angles["trunk_lean"]
        if "heel" in landmarks and "toe" in landmarks:
            midfoot_x = 0.5 * (landmarks["heel"][:, 0] + landmarks["toe"][:, 0])
            out["bar_to_midfoot_x_m"] = bar[:, 0] - midfoot_x
        return out


_REGISTRY: dict[str, Callable[[dict], ExercisePlugin]] = {}


def register(ex_id: str):
    def deco(cls):
        _REGISTRY[ex_id] = cls
        return cls
    return deco


def _load(ex_id: str) -> dict:
    with open(EX_DIR / f"{ex_id}.json", encoding="utf-8") as f:
        return json.load(f)


def get_exercise(ex_id: str) -> ExercisePlugin:
    ex_id = str(ex_id)
    cfg = _load(ex_id)
    cls = _REGISTRY.get(ex_id, ExercisePlugin)
    keys = {k: cfg[k] for k in ("id", "display_name", "load_point", "default_bar_position", "rep_signal", "first_phase",
                                "dofs", "key_joints", "group_roles", "report_groups")}
    return cls(**keys, default_shoulder_flare_deg=float(cfg.get("default_shoulder_flare_deg", 0.0)), config=cfg)


def list_exercises() -> list[str]:
    return sorted(p.stem for p in EX_DIR.glob("*.json"))
