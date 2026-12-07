"""OpenCap / OpenSim 어댑터 (DESIGN §7). opensim 패키지 없이 동작.

파일 묶음(.trc + .mot + 선택 .sto) → MotionSequence(mode=opensim_3d) → pipeline_3d.analyze_3d.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from core.adapters.opensim_io import StoData, classify_sto, read_sto, read_trc, write_sto, write_trc
from core.biomechanics.calibration import load_json
from core.schemas import (AccuracyTier, AnalysisMode, CaptureQuality, ExerciseId, LoadInfo, MotionSequence,
                          PrecomputedKinetics, SubjectInfo)

SIDES = ("r", "l")
# Harrington et al. (2007) 고관절 중심 회귀식 [mm], 골반 프레임(원점 ASIS 중점, x 전방, y 위, z 우측)
# x = −0.24·PD − 9.9, y = −0.30·PW − 10.9, z = ±(0.33·PW + 7.3)   (PW = ASIS 간 거리, PD = ASIS-PSIS 깊이)
# 상태: 계수는 문헌 기억값, 원문 대조 필요 (data 가 아닌 코드 상수 — 출처 주석 유지)
HARRINGTON = {"x": (-0.24, -0.0099), "y": (-0.30, -0.0109), "z": (0.33, 0.0073)}


def norm_name(s: str) -> str:
    return s.strip().lower().replace(".", "_")


def find_markers(markers: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], list[str]]:
    """원본 마커 → 내부 이름 ('knee_lat_r', 'bar' …). 반환: (매핑된 마커, 매핑 안 된 원본 이름)."""
    aliases = load_json("marker_aliases.json")
    by_norm = {norm_name(k): k for k in markers}
    out: dict[str, np.ndarray] = {}
    used = set()
    for key, cands in aliases["sided"].items():
        for s in SIDES:
            for c in cands:
                nm = c.format(s=s)
                if nm in by_norm:
                    out[f"{key}_{s}"] = markers[by_norm[nm]]
                    used.add(by_norm[nm])
                    break
    for key, cands in aliases["single"].items():
        for c in cands:
            if c in by_norm and key not in out:
                out[key] = markers[by_norm[c]]
                used.add(by_norm[c])
                break
    return out, [k for k in markers if k not in used]


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def harrington_hjc(asis_r, asis_l, psis_r, psis_l) -> dict[str, np.ndarray]:
    o = 0.5 * (asis_r + asis_l)
    z = _unit(asis_r - asis_l)
    a = o - 0.5 * (psis_r + psis_l)
    x = _unit(a - np.sum(a * z, 1, keepdims=True) * z)
    y = np.cross(z, x)
    pw = np.linalg.norm(asis_r - asis_l, axis=1, keepdims=True)
    pd = np.sum(a * x, 1, keepdims=True)
    hx = HARRINGTON["x"][0] * pd + HARRINGTON["x"][1]
    hy = HARRINGTON["y"][0] * pw + HARRINGTON["y"][1]
    hz = HARRINGTON["z"][0] * pw + HARRINGTON["z"][1]
    return {"r": o + hx * x + hy * y + hz * z, "l": o + hx * x + hy * y - hz * z}


def joint_centers(m: dict[str, np.ndarray], height_m: float, warnings: list[str]) -> dict[str, np.ndarray]:
    lengths = load_json("segment_lengths.json")
    approx = lengths["approximations"]
    hand_len = lengths["lengths"]["hand"] * height_m
    lm: dict[str, np.ndarray] = {}

    def mid_or(key: str, s: str) -> np.ndarray | None:
        lat, med, kp = m.get(f"{key}_lat_{s}"), m.get(f"{key}_med_{s}"), m.get(f"{key}_{s}")
        if lat is not None and med is not None:
            return 0.5 * (lat + med)
        if kp is not None:
            return kp
        if lat is not None:
            warnings.append(f"{key}_{s}: 내측 마커가 없어 외측 마커를 관절 중심으로 사용")
            return lat
        return None

    if all(k in m for k in ("asis_r", "asis_l", "psis_r", "psis_l")):
        h = harrington_hjc(m["asis_r"], m["asis_l"], m["psis_r"], m["psis_l"])
        lm["hip_r"], lm["hip_l"] = h["r"], h["l"]
    elif "hip_r" in m and "hip_l" in m:
        lm["hip_r"], lm["hip_l"] = m["hip_r"], m["hip_l"]
        warnings.append("ASIS/PSIS 마커가 없어 비디오 키포인트 고관절 위치를 사용")
    else:
        raise ValueError("고관절 중심을 만들 마커(ASIS/PSIS 또는 RHip/LHip)가 없습니다")
    for s in SIDES:
        for key in ("knee", "ankle", "elbow", "wrist"):
            v = mid_or(key, s)
            if v is not None:
                lm[f"{key}_{s}"] = v
        for key in ("heel", "toe", "shoulder"):
            if f"{key}_{s}" in m:
                lm[f"{key}_{s}"] = m[f"{key}_{s}"]
        if f"wrist_{s}" in lm and f"elbow_{s}" in lm:
            d = _unit(lm[f"wrist_{s}"] - lm[f"elbow_{s}"])
            lm[f"knuckle_{s}"] = lm[f"wrist_{s}"] + approx["knuckle_frac_of_hand_length"] * hand_len * d
    need = [f"{k}_{s}" for k in ("knee", "ankle", "heel", "toe", "shoulder") for s in SIDES]
    missing = [k for k in need if k not in lm]
    if missing:
        raise ValueError(f"필수 관절 마커가 없습니다: {missing}")
    hip_mid = 0.5 * (lm["hip_r"] + lm["hip_l"])
    sh_mid = 0.5 * (lm["shoulder_r"] + lm["shoulder_l"])
    frac = lengths["l5s1_location"]["fraction_hip_to_shoulder"]
    lm["l5s1"] = hip_mid + frac * (sh_mid - hip_mid)
    if "ear_r" in m and "ear_l" in m:
        lm["ear"] = 0.5 * (m["ear_r"] + m["ear_l"])
    else:
        lm["ear"] = sh_mid + approx["head_com_above_shoulder_frac_H"] * height_m * _unit(sh_mid - hip_mid)
        warnings.append("머리 마커가 없어 머리 COM 을 어깨 중점 위 고정 거리로 근사")
    return lm


def bar_trajectory(m: dict, lm: dict, exercise: str, bar_position: str, height_m: float, warnings: list[str]) -> np.ndarray:
    if "bar_r" in m and "bar_l" in m:
        return 0.5 * (m["bar_r"] + m["bar_l"])
    if "bar" in m:
        return m["bar"]
    approx = load_json("segment_lengths.json")["approximations"]
    hand_len = load_json("segment_lengths.json")["lengths"]["hand"] * height_m
    if exercise == "squat":
        offs = load_json("exercises/squat.json")["bar_offset_from_shoulder_m"][bar_position if bar_position in ("high_bar", "low_bar") else "high_bar"]
        hip_mid = 0.5 * (lm["hip_r"] + lm["hip_l"])
        sh_mid = 0.5 * (lm["shoulder_r"] + lm["shoulder_l"])
        up = _unit(sh_mid - hip_mid)
        z = _unit(lm["hip_r"] - lm["hip_l"])
        fwd = _unit(np.cross(up, z))
        warnings.append("바벨 마커가 없어 어깨 기준 바 위치 오프셋(근사)을 사용")
        return sh_mid + offs[0] * fwd + offs[1] * up
    warnings.append("바벨 마커가 없어 양손 손바닥 중점을 바 위치로 사용")
    pts = []
    for s in SIDES:
        d = _unit(lm[f"wrist_{s}"] - lm[f"elbow_{s}"])
        pts.append(lm[f"wrist_{s}"] + approx["bar_in_palm_frac_of_hand_length"] * hand_len * d)
    return 0.5 * (pts[0] + pts[1])


def _resample(t_src: np.ndarray, v: np.ndarray, t_dst: np.ndarray) -> np.ndarray:
    v = np.asarray(v, float)
    if v.ndim == 1:
        return np.interp(t_dst, t_src, v)
    return np.stack([np.interp(t_dst, t_src, v[:, j]) for j in range(v.shape[1])], axis=1)


def _templated(maps: dict) -> dict[str, tuple[str, dict]]:
    """'{s}' 템플릿을 좌우로 펼친다 → 실제 열 이름 → (내부 dof, 항목)."""
    out = {}
    for k, v in maps.items():
        if k.startswith("_") or k == "status" or not isinstance(v, dict):
            continue
        if "{s}" in k:
            for s in SIDES:
                out[k.format(s=s)] = (f"{v['joint']}_{s}", v)
        else:
            out[k] = (v["joint"], v)
    return out


def map_kinematics(sto: StoData, t: np.ndarray) -> dict[str, np.ndarray]:
    maps = _templated(load_json("opensim_maps.json")["coordinates"])
    deg = sto.in_degrees if sto.in_degrees is not None else False
    out = {}
    for col, (dof, info) in maps.items():
        if col in sto.columns:
            v = sto.columns[col] * (1.0 if deg else 180.0 / np.pi) * info["sign"]
            out[dof] = _resample(sto.time, v, t)
    return out


def map_id_moments(sto: StoData, t: np.ndarray) -> dict[str, np.ndarray]:
    maps = _templated(load_json("opensim_maps.json")["id_moments"])
    return {dof: _resample(sto.time, sto.columns[col] * info["sign"], t) for col, (dof, info) in maps.items() if col in sto.columns}


def map_joint_reactions(sto: StoData, t: np.ndarray) -> dict[str, np.ndarray]:
    jr = load_json("opensim_maps.json")["joint_reactions"]
    out = {}
    for jname, internal in jr.items():
        if jname.startswith("_") or jname == "status":
            continue
        for s in (SIDES if "{s}" in jname else (None,)):
            j = jname.format(s=s) if s else jname
            cols = [c for c in sto.columns if re.match(rf"{re.escape(j)}_on_(.+)_in_\1_f[xyz]$", c)]
            if len(cols) == 3:
                cols = sorted(cols)
                arr = np.stack([sto.columns[c] for c in cols], axis=1)
                out[f"{internal}_{s}" if s else internal] = _resample(sto.time, arr, t)
    return out


def map_muscle_forces(sto: StoData, t: np.ndarray) -> dict[str, np.ndarray]:
    mm = load_json("opensim_maps.json")["muscles"]
    out = {}
    for internal, fibers in mm.items():
        if internal.startswith("_") or internal == "status":
            continue
        for s in SIDES:
            cols = [f.format(s=s) for f in fibers if f.format(s=s) in sto.columns]
            if cols:
                out[f"{internal}_{s}"] = _resample(sto.time, sum(sto.columns[c] for c in cols), t)
    return out


def load_motion_3d(paths: list[str | Path], exercise: str, height_m: float, body_mass_kg: float, load_kg: float,
                   bar_position: str = "hands", sto_includes_bar_load: bool = False, fps: float | None = None
                   ) -> MotionSequence:
    paths = [Path(p) for p in paths]
    trcs = [p for p in paths if p.suffix.lower() == ".trc"]
    if not trcs:
        raise ValueError(".trc 파일이 필요합니다 (3D 마커 궤적)")
    trc = read_trc(trcs[0])
    warnings: list[str] = []
    mk, unmapped = find_markers(trc.markers)
    if unmapped:
        warnings.append(f"내부 이름으로 매핑하지 못한 마커 {len(unmapped)}개: {', '.join(unmapped[:8])}{' …' if len(unmapped) > 8 else ''}")
    lm = joint_centers(mk, height_m, warnings)
    bar = bar_trajectory(mk, lm, exercise, bar_position, height_m, warnings)

    # 등간격 시간축
    t0 = trc.time - trc.time[0]
    rate = fps or trc.data_rate
    dt0 = np.diff(t0)
    if fps is None and np.ptp(dt0) < 1e-3 * np.mean(dt0):
        rate = 1.0 / float(np.mean(dt0))
        t = np.arange(len(t0)) / rate                  # 이미 등간격: 프레임 수 유지 (반올림된 시간 표기 보정)
    else:
        t = np.arange(int(round(t0[-1] * rate)) + 1) / rate
    lm = {k: _resample(t0, v, t) for k, v in lm.items()}
    bar = _resample(t0, bar, t)
    for k, v in list(lm.items()) + [("bar", bar)]:
        if not np.all(np.isfinite(v)):
            warnings.append(f"{k}: 결측 프레임이 있어 선형 보간 결과를 신뢰하기 어렵습니다")

    angles, pre = None, PrecomputedKinetics(includes_external_load=sto_includes_bar_load)
    kinds = {}
    for p in paths:
        if p.suffix.lower() not in (".mot", ".sto"):
            continue
        sto = read_sto(p)
        sto.time = sto.time - trc.time[0]
        kind = classify_sto(sto, p.name)
        kinds[p.name] = kind
        if kind == "kinematics":
            angles = map_kinematics(sto, t)
        elif kind == "inverse_dynamics":
            pre.joint_moments_nm.update(map_id_moments(sto, t))
        elif kind == "joint_reaction":
            pre.joint_reactions_n.update(map_joint_reactions(sto, t))
        elif kind == "muscle_force":
            pre.muscle_forces_n.update(map_muscle_forces(sto, t))
    has_pre = bool(pre.joint_moments_nm or pre.joint_reactions_n or pre.muscle_forces_n)
    if has_pre and not sto_includes_bar_load:
        warnings.append("OpenSim 역학 결과 파일이 있지만 바벨 하중 포함 여부가 '아니오'라서 참고로만 두고 내장 3D 역동역학으로 계산합니다.")
    return MotionSequence(
        mode=AnalysisMode.OPENSIM_3D, exercise=ExerciseId(exercise),
        subject=SubjectInfo(height_m=height_m, body_mass_kg=body_mass_kg),
        load=LoadInfo(external_mass_kg=load_kg, bar_position=bar_position),
        time_s=t, landmarks_m=lm, bar_position_m=bar, joint_angles_deg=angles,
        precomputed=pre if has_pre else None,
        quality=CaptureQuality(calibration_method="trc_units", calibration_confidence=1.0, fps=float(rate),
                               warnings=warnings, accuracy_tier=AccuracyTier.B),
        source_meta={"files": [p.name for p in paths], "sto_kinds": kinds, "trc_units": trc.units_original,
                     "markers_mapped": sorted(mk), "markers_unmapped": unmapped},
    )


def analyze_opensim_files(paths, exercise: str, height_m: float, body_mass_kg: float, load_kg: float,
                          bar_position: str = "hands", sto_includes_bar_load: bool = False, opts=None, with_what_if: bool = True):
    from core.pipeline_3d import analyze_3d
    from core.reporting.analyzer import build_report

    motion = load_motion_3d(paths, exercise, height_m, body_mass_kg, load_kg, bar_position, sto_includes_bar_load)
    result = analyze_3d(motion, opts)
    build_report(result, motion, with_what_if=with_what_if)
    return motion, result


# --------------------------------------------------------------------------- 합성 OpenCap 픽스처
HJC_HALF_M = 0.0865          # 합성용 고관절 중심 반폭 (PW 0.24 m 일 때 Harrington z)
SYN_PW, SYN_PD = 0.24, 0.16
# 팔(어깨·팔꿈치·손목)은 같은 좌우 평면에 둔다 (평면 동작 교차검증이 정확하도록)
ML_HALF_3D = {"knee": 0.06, "ankle": 0.06, "heel": 0.06, "toe": 0.07, "shoulder": 0.259 / 2, "elbow": 0.259 / 2,
              "wrist": 0.259 / 2, "knuckle": 0.259 / 2}


def synthetic_markers(lm2: dict[str, np.ndarray], bar2: np.ndarray, height_m: float, asym_shift_m: float = 0.0
                      ) -> dict[str, np.ndarray]:
    """2D 합성 시계열 → OpenCap 스타일 3D 마커. asym_shift_m: 몸통·바를 오른쪽(+z)으로 옮겨 좌우 비대칭 생성."""
    n = len(bar2)
    to3 = lambda p, z: np.hstack([p, np.full((n, 1), z)])
    mk: dict[str, np.ndarray] = {}
    up = _unit(lm2["shoulder"] - lm2["hip"])
    x3 = np.hstack([np.stack([up[:, 1], -up[:, 0]], 1), np.zeros((n, 1))])       # 골반 x(전방) = 몸통축 R(−90°)
    y3 = np.hstack([up, np.zeros((n, 1))])
    hx = HARRINGTON["x"][0] * SYN_PD + HARRINGTON["x"][1]
    hy = HARRINGTON["y"][0] * SYN_PW + HARRINGTON["y"][1]
    hip_c = to3(lm2["hip"], 0.0)
    o = hip_c - hx * x3 - hy * y3                                                  # ASIS 중점 (역 Harrington)
    zhat = np.array([0.0, 0.0, 1.0])
    sh = asym_shift_m
    mk["r.ASIS_study"], mk["L.ASIS_study"] = o + (SYN_PW / 2 + sh) * zhat, o + (-SYN_PW / 2 + sh) * zhat
    psis = o - SYN_PD * x3
    mk["r.PSIS_study"], mk["L.PSIS_study"] = psis + (0.045 + sh) * zhat, psis + (-0.045 + sh) * zhat
    pairs = {"knee": ("knee_study", "mknee_study", 0.05), "ankle": ("ankle_study", "mankle_study", 0.035),
             "elbow": ("lelbow_study", "melbow_study", 0.03), "wrist": ("lwrist_study", "mwrist_study", 0.025)}
    upper = {"elbow", "wrist", "shoulder", "knuckle"}
    for s, sg, pre in (("r", 1.0, "r_"), ("l", -1.0, "L_")):
        for k, (lat, med, w) in pairs.items():
            c = to3(lm2[k], sg * height_m * ML_HALF_3D[k] + (sh if k in upper else 0.0))
            mk[pre + lat] = c + sg * w * zhat
            mk[pre + med] = c - sg * w * zhat
        mk[pre + "calc_study"] = to3(lm2["heel"], sg * height_m * ML_HALF_3D["heel"])
        mk[pre + "toe_study"] = to3(lm2["toe"], sg * height_m * ML_HALF_3D["toe"])
        mk[pre + "shoulder_study"] = to3(lm2["shoulder"], sg * height_m * ML_HALF_3D["shoulder"] + sh)
        cap = "R" if s == "r" else "L"
        mk[cap + "Hip"] = to3(lm2["hip"], sg * HJC_HALF_M + sh)
        mk[cap + "Knee"] = to3(lm2["knee"], sg * height_m * ML_HALF_3D["knee"])
    mk["bar_r"], mk["bar_l"] = to3(bar2, 0.6 + sh), to3(bar2, -0.6 + sh)
    mk["Neck"] = to3(lm2["shoulder"], sh)
    return mk


def synthetic_mot_columns(lm2: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    from core.biomechanics.kinematics import anatomical_angles_deg, segment_angles_rad
    p = dict(lm2)
    f = load_json("segment_lengths.json")["l5s1_location"]["fraction_hip_to_shoulder"]
    p["l5s1"] = p["hip"] + f * (p["shoulder"] - p["hip"])
    a = anatomical_angles_deg(segment_angles_rad(p))
    cols = {"pelvis_tilt": -a["trunk_lean"], "pelvis_tx": lm2["hip"][:, 0], "pelvis_ty": lm2["hip"][:, 1]}
    for s in SIDES:
        cols[f"hip_flexion_{s}"] = a["hip"]
        cols[f"knee_angle_{s}"] = a["knee"]
        cols[f"ankle_angle_{s}"] = a["ankle"]
        cols[f"arm_flex_{s}"] = a["shoulder"]
        cols[f"elbow_flex_{s}"] = a["elbow"]
    cols["lumbar_extension"] = -a["l5s1"]
    return cols


def make_demo_bundle(exercise: str, out_dir: str | Path, height_m: float = 1.75, load_kg: float | None = None,
                     fps: float = 60.0, asym_shift_m: float = 0.0, units: str = "m") -> list[Path]:
    from core.synthetic.generator import EXERCISE_DEFAULTS, synthetic_series

    load_kg = EXERCISE_DEFAULTS[exercise]["load"] if load_kg is None else load_kg
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    lm2, bar2, t = synthetic_series(exercise, height_m, fps=fps, load_kg=load_kg)
    stem = f"{exercise}_{load_kg:g}kg{'_asym' if asym_shift_m else ''}"
    trc = out / "MarkerData" / f"{stem}.trc"
    mot = out / "OpenSimData" / "Kinematics" / f"{stem}.mot"
    trc.parent.mkdir(parents=True, exist_ok=True)
    mot.parent.mkdir(parents=True, exist_ok=True)
    write_trc(trc, t, synthetic_markers(lm2, bar2, height_m, asym_shift_m), units=units)
    write_sto(mot, t, synthetic_mot_columns(lm2), in_degrees=True, name="Coordinates")
    return [trc, mot]


# --------------------------------------------------------------------------- 3D 뷰어
VIEW_BONES = [("ankle", "knee"), ("knee", "hip"), ("ankle", "heel"), ("heel", "toe"), ("ankle", "toe"),
              ("shoulder", "elbow"), ("elbow", "wrist"), ("wrist", "knuckle")]


def skeleton_figure(motion: MotionSequence, frame: int):
    import plotly.graph_objects as go

    lm = motion.landmarks_m
    side_color = {"r": "#2a78d6", "l": "#eb6834"}
    fig = go.Figure()

    def xyz(p):   # OpenSim (X 전방, Y 위, Z 우측) → 화면 (x=Z 우측, y=X 전방, z=Y 위)
        return p[..., 2], p[..., 0], p[..., 1]

    for s in SIDES:
        xs, ys, zs = [], [], []
        for a, b in VIEW_BONES:
            ka, kb = f"{a}_{s}", f"{b}_{s}"
            if ka in lm and kb in lm:
                for p in (lm[ka][frame], lm[kb][frame]):
                    x, y, z = xyz(p)
                    xs.append(x), ys.append(y), zs.append(z)
                xs.append(None), ys.append(None), zs.append(None)
        fig.add_scatter3d(x=xs, y=ys, z=zs, mode="lines+markers", name="오른쪽" if s == "r" else "왼쪽",
                          line=dict(color=side_color[s], width=6), marker=dict(size=3, color=side_color[s]))
    core_pts = [lm["hip_r"][frame], lm["hip_l"][frame], lm["l5s1"][frame],
                0.5 * (lm["shoulder_r"][frame] + lm["shoulder_l"][frame]), lm["ear"][frame]]
    c = np.array(core_pts)
    x, y, z = xyz(c[[0, 1]])
    fig.add_scatter3d(x=x, y=y, z=z, mode="lines", line=dict(color="#898781", width=6), showlegend=False, hoverinfo="skip")
    x, y, z = xyz(np.array([0.5 * (c[0] + c[1]), c[2], c[3], c[4]]))
    fig.add_scatter3d(x=x, y=y, z=z, mode="lines+markers", name="몸통", line=dict(color="#898781", width=6), marker=dict(size=3))
    x, y, z = xyz(np.array([lm["shoulder_r"][frame], lm["shoulder_l"][frame]]))
    fig.add_scatter3d(x=x, y=y, z=z, mode="lines", line=dict(color="#898781", width=6), showlegend=False, hoverinfo="skip")
    bx, by, bz = xyz(motion.bar_position_m)
    fig.add_scatter3d(x=bx, y=by, z=bz, mode="lines", name="바벨 궤적", line=dict(color="#1baf7a", width=3))
    fx, fy, fz = xyz(motion.bar_position_m[frame][None, :])
    fig.add_scatter3d(x=fx, y=fy, z=fz, mode="markers", name="바벨", marker=dict(size=8, color="#1baf7a"))
    allp = np.concatenate([v.reshape(-1, 3) for v in lm.values()] + [motion.bar_position_m])
    lo, hi = np.nanmin(allp, 0), np.nanmax(allp, 0)
    ctr, half = 0.5 * (lo + hi), 0.5 * float(np.max(hi - lo)) + 0.1
    rng = lambda i: [ctr[i] - half, ctr[i] + half]
    fig.update_layout(height=560, margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h", y=-0.02),
                      scene=dict(aspectmode="cube", xaxis=dict(title="좌우 (m)", range=rng(2)),
                                 yaxis=dict(title="전후 (m)", range=rng(0)), zaxis=dict(title="수직 (m)", range=rng(1)),
                                 camera=dict(eye=dict(x=1.7, y=0.9, z=0.5), up=dict(x=0, y=0, z=1))))
    return fig
