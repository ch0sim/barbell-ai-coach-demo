"""BiomechanicsResult → JSON (numpy 재귀 변환, 큰 내부 시계열 제외)."""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np

from core.schemas import BiomechanicsResult

INTERNAL_KEYS = {"landmarks_filtered", "bar_filtered"}


def to_jsonable(x: Any, decimals: int = 4) -> Any:
    if isinstance(x, np.ndarray):
        return to_jsonable(x.tolist(), decimals)
    if isinstance(x, (np.floating, float)):
        v = float(x)
        return None if not math.isfinite(v) else round(v, decimals)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, dict):
        return {str(k): to_jsonable(v, decimals) for k, v in x.items() if k not in INTERNAL_KEYS}
    if isinstance(x, (list, tuple)):
        return [to_jsonable(v, decimals) for v in x]
    return x


JOINT_SERIES = {"angle_deg", "net_moment_nm", "net_axial_n", "net_shear_n", "contact_compression_n", "contact_shear_n",
                "joint_power_w"}
MUSCLE_SERIES = {"force_n", "activation", "stress_kpa"}


def result_to_dict(result: BiomechanicsResult, include_series: bool = True) -> dict:
    d = result.model_dump(mode="python")
    if not include_series:
        d.pop("time_s", None)
        for j in d.get("joints", []):
            for k in JOINT_SERIES:
                j.pop(k, None)
        for m in d.get("muscles", []):
            for k in MUSCLE_SERIES:
                m.pop(k, None)
        d.pop("estimated_grf_n", None)
        d.pop("estimated_cop_x_m", None)
        d.get("report", {}).get("metrics", {}).pop("kinematics", None)
        d.get("report", {}).get("metrics", {}).pop("l5s1_lever_m", None)
        d.get("report", {}).get("sensitivity", {}).pop("l5s1_shear_per_disc_deg_n", None)
    return to_jsonable(d)


def result_to_json(result: BiomechanicsResult, include_series: bool = True) -> str:
    return json.dumps(result_to_dict(result, include_series), ensure_ascii=False, indent=1)
