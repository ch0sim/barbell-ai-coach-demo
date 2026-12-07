"""규칙 기반 공학 리포트 (DESIGN §9).

'좋다/나쁘다' 대신 원인 → 기구학 → 역학 → 부하 분배 순서의 문장을 만든다.
문장에 들어가는 숫자는 전부 BiomechanicsResult 의 계산값이다 (여기서 새 물리량을 만들지 않음).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from core.biomechanics.calibration import load_json
from core.exercises import get_exercise
from core.schemas import BiomechanicsResult, MotionSequence

GROUP_KO = {
    "quadriceps": "대퇴사두근", "glutes": "둔근", "hamstrings": "햄스트링", "adductors": "내전근",
    "erectors": "척추기립근", "abdominals": "복근", "hip_flexors": "고관절 굴곡근", "calves": "종아리(하퇴삼두)",
    "dorsiflexors": "전경골근", "pectorals": "대흉근", "anterior_deltoid": "전면삼각근", "lateral_deltoid": "중간삼각근",
    "lats": "광배근", "triceps": "삼두근", "elbow_flexors": "팔꿈치 굴곡근", "posterior_deltoid": "후면삼각근",
}
ROLE_KO = {"target": "주동근", "synergist": "보조근", "compensator": "안정근", "antagonist": "길항근", "other": "기타"}
JOINT_KO = {"ankle": "발목", "knee": "무릎", "hip": "고관절", "l5s1": "요추 L5/S1", "shoulder": "어깨", "elbow": "팔꿈치"}


def _f(x: float, nd: int = 0) -> str:
    return f"{x:,.{nd}f}"


def _key_frame(result: BiomechanicsResult, rep, joint: str) -> int:
    """반복 안에서 핵심 관절 |모멘트| 최대 프레임."""
    m = np.abs(result.joint(joint).net_moment_nm[rep.start_idx: rep.end_idx + 1])
    return int(rep.start_idx + np.nanargmax(m))


def build_report(result: BiomechanicsResult, motion: MotionSequence, with_what_if: bool = True) -> None:
    """result.report 를 채운다 (metrics, findings, sensitivity)."""
    ex = get_exercise(motion.exercise)
    is3d = str(motion.mode) == "opensim_3d"
    limits = load_json("anatomy_params.json")["reference_limits"]
    series = result.report.metrics
    kin = series.get("kinematics", {})
    lever = series.get("l5s1_lever_m")
    bw = motion.subject.body_mass_kg * 9.80665
    joints = {j.joint for j in result.joints}
    key_joint = next((j for j in ex.key_joints if j in joints), result.joints[0].joint)
    target_groups = [g for g, r in ex.group_roles.items() if r == "target"]
    findings: list[str] = []
    metrics: dict[str, Any] = {"per_rep": [], "set": {}}

    # ---- 반복별 지표
    for rep in result.reps:
        k = _key_frame(result, rep, key_joint)
        sl = slice(rep.start_idx, rep.end_idx + 1)
        d = result.distribution("torque_impulse", "rep", rep.index)
        row: dict[str, Any] = {"rep": rep.index, "key_frame": k, "key_time_s": float(result.time_s[k]),
                               "group_pct": d.by_group_pct, "role_pct": d.by_role_pct}
        if "trunk_lean_deg" in kin:
            row["trunk_lean_deg"] = float(kin["trunk_lean_deg"][k])
        if lever is not None:
            row["l5s1_lever_m"] = float(lever[k])
        if "bar_to_midfoot_x_m" in kin:
            dev = kin["bar_to_midfoot_x_m"][sl]
            row["bar_midfoot_max_dev_m"] = float(dev[np.nanargmax(np.abs(dev))])
        if "knee_past_toe_m" in kin:
            row["knee_past_toe_m"] = float(kin["knee_past_toe_m"][k])
        for j in result.joints:
            row[f"{j.joint}_peak_moment_nm"] = float(j.net_moment_nm[sl][np.nanargmax(np.abs(j.net_moment_nm[sl]))])
            row[f"{j.joint}_peak_compression_n"] = float(np.nanmax(j.contact_compression_n[sl]))
            row[f"{j.joint}_peak_shear_n"] = float(j.contact_shear_n[sl][np.nanargmax(np.abs(j.contact_shear_n[sl]))])
        if "hip" in joints and "knee" in joints:
            mk = result.joint("knee").net_moment_nm[k]
            row["hip_to_knee_moment_ratio"] = float(result.joint("hip").net_moment_nm[k] / mk) if abs(mk) > 1 else None
        metrics["per_rep"].append(row)

    # ---- 세트 요약 문장
    dset = result.distribution("torque_impulse", "set")
    if dset.by_role_pct:
        roles = ", ".join(f"{ROLE_KO.get(r, r)} {_f(v, 1)}%" for r, v in sorted(dset.by_role_pct.items(), key=lambda x: -x[1]) if v >= 0.5)
        groups = ", ".join(f"{GROUP_KO.get(g, g)} {_f(dset.by_group_pct.get(g, 0.0), 1)}%" for g in ex.report_groups)
        findings.append(f"[부하 분배·토크 충격량 기준] {roles}. 주요 근육군: {groups}.")
    dwork = result.distribution("mechanical_work", "set")
    if dwork.defined:
        groups = ", ".join(f"{GROUP_KO.get(g, g)} {_f(dwork.by_group_pct.get(g, 0.0), 1)}%" for g in ex.report_groups
                           if g in dwork.by_group_pct)
        note = ""
        if "erectors" in ex.report_groups and dwork.by_group_pct.get("erectors", 0.0) < 0.05:
            note = (" (요추 각도 변화가 입력에 없어 척추기립근이 등척성으로 계산되어 일 기준에서 빠집니다)" if is3d
                    else " (2D 에서 척추기립근은 등척성으로 계산되어 일 기준에서 빠집니다)")
        findings.append(f"[부하 분배·기계적 일 기준] {groups}{note}.")

    # ---- 관절 피크
    for jn in ex.key_joints:
        if jn not in joints:
            continue
        j = result.joint(jn)
        if is3d and jn != "l5s1":       # 3D: 좌우 중 피크 압축이 큰 쪽
            cands = [x for x in result.joints if x.joint == jn]
            j = max(cands, key=lambda x: x.peaks["contact_compression_n"].value)
        pc, ps, pm = j.peaks["contact_compression_n"], j.peaks["contact_shear_n"], j.peaks["moment_nm"]
        side = "" if jn == "l5s1" else (f" ({'오른쪽' if j.side == 'R' else '왼쪽'}, 좌우 중 큰 쪽)" if is3d else " (한쪽 기준)")
        findings.append(
            f"[{JOINT_KO[jn]}{side}] 피크 순수 모멘트 {_f(pm.value)} Nm({j.moment_label}), 근력 포함 접촉 압축력 약 {_f(pc.value)} N"
            f"(체중의 {_f(pc.value / bw, 1)}배, Rep {pc.rep_index or '-'}), 전단 하중 {_f(ps.value)} N({j.shear_label}).")
    if "l5s1" in joints:
        j = result.joint("l5s1")
        pc, ps = j.peaks["contact_compression_n"].value, j.peaks["contact_shear_n"].value
        al, mpl = limits["l5s1_compression_action_limit_n"]["value"], limits["l5s1_compression_max_permissible_n"]["value"]
        sh_o = limits["l5s1_shear_occasional_n"]["value"]
        findings.append(f"[참고선] L5/S1 압축 {_f(pc)} N 은 NIOSH 참고선 {al:,} N / {mpl:,} N 대비 {_f(100 * pc / mpl)}%, "
                        f"전단 {_f(abs(ps))} N 은 간헐 작업 권고 {sh_o:,} N 대비 {_f(100 * abs(ps) / sh_o)}% 입니다(작업장 기준선이며 운동 판정 기준이 아님).")
        slope = result.report.sensitivity.get("l5s1_shear_per_disc_deg_n")
        if slope is not None:
            k = int(np.nanargmax(np.abs(j.contact_shear_n)))
            metrics["set"]["l5s1_shear_per_disc_deg_n_at_peak"] = float(slope[k])
            findings.append(f"[불확실성] 몸통선 모델은 요추 곡률을 모르므로 L5/S1 전단은 디스크 경사 가정에 민감합니다: "
                            f"경사 1°당 약 ±{_f(abs(slope[k]))} N.")

    # ---- 반복 간 변화 (피로 등)
    pr = metrics["per_rep"]
    if len(pr) >= 2 and "trunk_lean_deg" in pr[0]:
        a, b = pr[0], pr[-1]
        dlean = b["trunk_lean_deg"] - a["trunk_lean_deg"]
        metrics["set"]["trunk_lean_change_deg"] = dlean
        if abs(dlean) >= 3.0:
            ga, gb = a["group_pct"], b["group_pct"]
            tg = target_groups[0] if target_groups else ex.report_groups[0]
            s = (f"[반복 간 변화] Rep {b['rep']}의 핵심 시점 상체 전경각이 Rep {a['rep']}보다 {_f(abs(dlean), 1)}° "
                 f"{'커져' if dlean > 0 else '작아져'}({_f(a['trunk_lean_deg'], 1)}° → {_f(b['trunk_lean_deg'], 1)}°)")
            if "l5s1_lever_m" in a:
                s += f", L5/S1 하중 모멘트 암이 {_f(a['l5s1_lever_m'], 3)} m → {_f(b['l5s1_lever_m'], 3)} m 로 바뀌었습니다"
            s += (f". 그 결과 척추기립근 부하 비율 {_f(ga.get('erectors', 0), 1)}% → {_f(gb.get('erectors', 0), 1)}%, "
                  f"{GROUP_KO.get(tg, tg)} 비율 {_f(ga.get(tg, 0), 1)}% → {_f(gb.get(tg, 0), 1)}%")
            if "l5s1_peak_shear_n" in b:
                s += f", Rep {b['rep']} 피크 L5/S1 전단 하중 추정치 {_f(b['l5s1_peak_shear_n'])} N"
            findings.append(s + ".")

    # ---- 바 경로 / 무릎 위치
    devs = [(row["rep"], row["bar_midfoot_max_dev_m"]) for row in pr if row.get("bar_midfoot_max_dev_m") is not None
            and abs(row["bar_midfoot_max_dev_m"]) > 0.05]
    if devs:
        parts = ", ".join(f"Rep {r} {_f(abs(d) * 100, 1)} cm {'앞쪽' if d > 0 else '뒤쪽'}" for r, d in devs)
        findings.append(f"[바 경로] 바가 발 중앙에서 5 cm 넘게 벗어난 반복: {parts}. "
                        f"벗어난 거리만큼 바 하중의 발목·L5/S1 모멘트 암이 늘어납니다.")
    if pr and "knee_past_toe_m" in pr[0]:
        kpt = pr[0]["knee_past_toe_m"]
        findings.append(f"[무릎 위치] Rep 1 핵심 시점에 무릎이 발끝보다 {_f(abs(kpt) * 100, 1)} cm {'앞' if kpt > 0 else '뒤'}에 있고, "
                        f"고관절/무릎 모멘트 비는 {_f(pr[0].get('hip_to_knee_moment_ratio') or float('nan'), 2)} 입니다.")

    # ---- 신뢰도 경고
    for d, v in result.reserve_usage.items():
        if v > 0.05:
            findings.append(f"[신뢰도] {JOINT_KO.get(d, d)} 모멘트의 {_f(100 * v)}% 를 근육 모델이 감당하지 못해 잔여 액추에이터가 채웠습니다. "
                            f"근육 파라미터(PCSA·모멘트 암) 한계, 수동 구조물(인대·관절 잠김) 기여, 또는 키포인트 오류 가능성이 있습니다.")
    cop = result.estimated_cop_x_m
    if cop is not None and "heel" in motion.landmarks_m:
        lmf = series.get("landmarks_filtered", {})
        heel = lmf.get("heel", motion.landmarks_m["heel"][:, :2])[:, 0]
        toe = lmf.get("toe", motion.landmarks_m["toe"][:, :2])[:, 0]
        out = (cop < np.minimum(heel, toe) - 0.03) | (cop > np.maximum(heel, toe) + 0.03)
        frac = float(np.nanmean(out))
        metrics["set"]["cop_outside_foot_frac"] = frac
        if frac > 0.1:
            findings.append(f"[물리 타당성] 추정 압력중심이 {_f(100 * frac)}% 프레임에서 발 범위를 벗어났습니다. "
                            f"키포인트 오류·스케일 오류·촬영 각도 문제를 의심할 수 있습니다.")

    # ---- what-if
    if with_what_if and result.reps and "l5s1" in joints and "landmarks_filtered" in series:
        from core.reporting.sensitivity import trunk_lean_what_if
        rep1 = result.reps[0]
        frame = _key_frame(result, rep1, key_joint)
        wi = trunk_lean_what_if(motion, series["landmarks_filtered"], series["bar_filtered"], frame, target_groups)
        if wi:
            result.report.sensitivity["trunk_lean_what_if"] = wi
            c = wi["change"]
            tg = "·".join(GROUP_KO.get(g, g) for g in target_groups)
            findings.append(
                f"[민감도·정적 근사] Rep 1 핵심 자세에서 상체를 {wi['delta_deg']:.0f}° 더 숙이면(바 수평 위치 유지) "
                f"L5/S1 모멘트 {c.get('l5s1_moment_nm', 0):+.0f} Nm, L5/S1 전단 {c.get('l5s1_shear_n', 0):+.0f} N, "
                f"척추기립근 비율 {c.get('erectors_pct', 0):+.1f}%p, {tg} 비율 {c.get('target_pct', 0):+.1f}%p 로 계산됩니다.")

    q = result.quality
    if q.warnings:
        findings.extend(f"[{'입력' if is3d else '촬영'}] {w}" for w in q.warnings)
    result.report.findings = findings
    result.report.metrics.update({"per_rep": metrics["per_rep"], "set": metrics["set"]})
