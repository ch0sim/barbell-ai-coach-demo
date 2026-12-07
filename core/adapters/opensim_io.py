"""순수 Python OpenSim 파일 입출력 (DESIGN §7.1). opensim 패키지 불필요.

.trc : 3D 마커 궤적 (5행 헤더 + 선택적 빈 줄, 마커 하나당 X/Y/Z 3열, Units m|mm)
.mot / .sto : 시계열 표 (endheader 이전 key=value, 'inDegrees', 다음 줄 열 이름, 첫 열 time)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class TrcData:
    time: np.ndarray                         # (N,)
    markers: dict[str, np.ndarray]           # name → (N,3) [m]
    data_rate: float
    units_original: str
    header: dict = field(default_factory=dict)


@dataclass
class StoData:
    time: np.ndarray
    columns: dict[str, np.ndarray]
    in_degrees: bool | None                  # None = 헤더에 없음
    header: dict = field(default_factory=dict)
    name: str = ""


def _split(line: str) -> list[str]:
    return line.rstrip("\r\n").split("\t")


def read_trc(path: str | Path) -> TrcData:
    lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    if not lines or not lines[0].startswith("PathFileType"):
        raise ValueError(f".trc 형식이 아닙니다: {path}")
    keys, vals = _split(lines[1]), _split(lines[2])
    header = {k.strip(): v.strip() for k, v in zip(keys, vals) if k.strip()}
    names_row = _split(lines[3])
    marker_names = []
    for i in range(2, len(names_row), 3):
        nm = names_row[i].strip()
        if nm:
            marker_names.append(nm)
    # 데이터 시작: 5행(X1 Y1 Z1 …) 다음, 빈 줄은 건너뜀
    data_lines = [ln for ln in lines[5:] if ln.strip()]
    rows = []
    for ln in data_lines:
        parts = _split(ln)
        rows.append([float(p) if p.strip() not in ("", "nan", "NaN") else np.nan for p in parts])
    width = 2 + 3 * len(marker_names)
    arr = np.full((len(rows), width), np.nan)
    for i, r in enumerate(rows):
        arr[i, :min(width, len(r))] = r[:width]
    units = header.get("Units", "m").lower()
    scale = 0.001 if units == "mm" else (0.01 if units == "cm" else 1.0)
    markers = {nm: arr[:, 2 + 3 * k: 5 + 3 * k] * scale for k, nm in enumerate(marker_names)}
    rate = float(header.get("DataRate", 0) or 0) or (1.0 / np.median(np.diff(arr[:, 1])))
    return TrcData(arr[:, 1], markers, rate, units, header)


def write_trc(path: str | Path, time: np.ndarray, markers: dict[str, np.ndarray], units: str = "m",
              blank_line: bool = True) -> None:
    names = list(markers)
    n = len(time)
    rate = 1.0 / float(np.median(np.diff(time)))
    scale = 1000.0 if units == "mm" else 1.0
    out = [f"PathFileType\t4\t(X/Y/Z)\t{Path(path).name}",
           "DataRate\tCameraRate\tNumFrames\tNumMarkers\tUnits\tOrigDataRate\tOrigDataStartFrame\tOrigNumFrames",
           f"{rate:.2f}\t{rate:.2f}\t{n}\t{len(names)}\t{units}\t{rate:.2f}\t1\t{n}",
           "Frame#\tTime\t" + "\t".join(f"{nm}\t\t" for nm in names),
           "\t\t" + "\t".join(f"X{k + 1}\tY{k + 1}\tZ{k + 1}" for k in range(len(names)))]
    if blank_line:
        out.append("")
    for i in range(n):
        vals = [f"{i + 1}", f"{time[i]:.6f}"]
        for nm in names:
            vals += [f"{v * scale:.6f}" if np.isfinite(v) else "" for v in markers[nm][i]]
        out.append("\t".join(vals))
    Path(path).write_text("\n".join(out) + "\n", encoding="utf-8")


def read_sto(path: str | Path) -> StoData:
    """.mot / .sto 공통 (OpenSim 형식과 SIMM 형식 헤더 모두)."""
    lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    try:
        end = next(i for i, ln in enumerate(lines) if ln.strip().lower() == "endheader")
    except StopIteration:
        raise ValueError(f"endheader 가 없습니다: {path}")
    header: dict[str, str] = {}
    name = lines[0].strip() if lines else ""
    for ln in lines[:end]:
        m = re.match(r"\s*([A-Za-z_]+)\s*=\s*(.*)", ln)
        if m:
            header[m.group(1)] = m.group(2).strip()
        else:
            parts = ln.split()
            if len(parts) >= 2 and parts[0] in ("name", "datacolumns", "datarows", "range"):
                header[parts[0]] = " ".join(parts[1:])
    cols = [c.strip() for c in re.split(r"\t|\s{2,}", lines[end + 1].strip()) if c.strip()]
    if len(cols) <= 1:
        cols = lines[end + 1].split()
    data = []
    for ln in lines[end + 2:]:
        if ln.strip():
            data.append([float(v) for v in ln.split()])
    arr = np.asarray(data, float)
    in_deg = header.get("inDegrees")
    in_degrees = None if in_deg is None else in_deg.strip().lower() in ("yes", "true", "1")
    columns = {c: arr[:, i] for i, c in enumerate(cols) if i < arr.shape[1]}
    tkey = next((c for c in cols if c.lower() == "time"), cols[0])
    return StoData(columns.pop(tkey), columns, in_degrees, header, name)


def write_sto(path: str | Path, time: np.ndarray, columns: dict[str, np.ndarray], in_degrees: bool = True,
              name: str = "Coordinates", version: bool = False) -> None:
    names = list(columns)
    out = [name]
    if version:
        out.append("version=1")
    out += [f"nRows={len(time)}", f"nColumns={len(names) + 1}", f"inDegrees={'yes' if in_degrees else 'no'}", "endheader",
            "time\t" + "\t".join(names)]
    for i in range(len(time)):
        out.append("\t".join([f"{time[i]:.6f}"] + [f"{columns[c][i]:.8f}" for c in names]))
    Path(path).write_text("\n".join(out) + "\n", encoding="utf-8")


def classify_sto(data: StoData, filename: str = "") -> str:
    """'kinematics' | 'inverse_dynamics' | 'joint_reaction' | 'muscle_force' | 'activation' | 'unknown'."""
    cols = list(data.columns)
    tag = (filename + " " + data.name).lower()
    if any(c.endswith("_moment") for c in cols):
        return "inverse_dynamics"
    if any(re.search(r"_on_.+_in_.+_(fx|fy|fz)$", c) for c in cols):
        return "joint_reaction"
    if any(c in ("hip_flexion_r", "knee_angle_r", "pelvis_tilt") for c in cols):
        return "kinematics"
    if "activation" in tag:
        return "activation"
    if "force" in tag or any(re.match(r"(glmax|vas|recfem|bflh|semimem|semiten|gas|soleus|tibant)", c) for c in cols):
        return "muscle_force"
    return "unknown"
