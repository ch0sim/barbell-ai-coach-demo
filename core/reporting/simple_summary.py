"""일반 사용자용 쉬운 한글 요약 리포트 및 프레임별 작용 힘 스냅샷.

모든 수치는 BiomechanicsResult 의 결정론적 계산값만 사용한다(숫자 생성 금지).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from core.exercises import get_exercise
from core.schemas import BiomechanicsResult

GROUP_EASY = {
    "quadriceps": "앞허벅지(대퇴사두근)",
    "glutes": "엉덩이(둔근)",
    "hamstrings": "뒤허벅지(햄스트링)",
    "adductors": "허벅지 안쪽(내전근)",
    "erectors": "허리·척추기립근",
    "abdominals": "복근",
    "hip_flexors": "고관절 앞(장요근)",
    "calves": "종아리",
    "dorsiflexors": "정강이 앞",
    "pectorals": "가슴(대흉근)",
    "anterior_deltoid": "앞어깨(전면삼각근)",
    "lateral_deltoid": "옆어깨(중간삼각근)",
    "posterior_deltoid": "뒤어깨(후면삼각근)",
    "lats": "등(광배근)",
    "triceps": "팔 뒤(삼두근)",
    "elbow_flexors": "팔 앞(이두·상완근)",
}

MUSCLE_EASY = {
    "vasti": "앞허벅지(광근)",
    "rectus_femoris": "앞허벅지(대퇴직근)",
    "gluteus_maximus": "엉덩이(대둔근)",
    "hamstrings": "뒤허벅지(햄스트링)",
    "biceps_femoris_short": "뒤허벅지(대퇴이두 단두)",
    "adductor_magnus": "허벅지 안쪽(대내전근)",
    "adductor_longus_brevis": "허벅지 안쪽(장·단내전근)",
    "iliopsoas": "고관절 앞(장요근)",
    "gastrocnemius": "종아리(비복근)",
    "soleus": "종아리(가자미근)",
    "tibialis_anterior": "정강이 앞(전경골근)",
    "erector_spinae": "허리·척추기립근",
    "rectus_abdominis": "복직근",
    "pectoralis_major": "가슴(대흉근)",
    "anterior_deltoid": "앞어깨(전면삼각근)",
    "middle_deltoid": "옆어깨(중간삼각근)",
    "posterior_deltoid": "뒤어깨(후면삼각근)",
    "pectoralis_major_clavicular": "가슴 윗부분(대흉근 쇄골두)",
    "pectoralis_major_sternal": "가슴(대흉근 흉골두)",
    "latissimus_dorsi": "등(광배근)",
    "triceps": "팔 뒤(삼두근)",
    "biceps": "팔 앞(이두근)",
    "brachialis": "팔 앞(상완근)",
}

JOINT_EASY = {
    "ankle": "발목",
    "knee": "무릎",
    "hip": "엉덩이(고관절)",
    "l5s1": "허리(요추 L5/S1)",
    "shoulder": "어깨",
    "elbow": "팔꿈치",
}

ROLE_EASY = {
    "target": "주동근",
    "synergist": "보조근",
    "compensator": "안정근",
    "antagonist": "길항근",
    "other": "기타",
}

PHASE_EASY = {
    "eccentric": "내리는 중 (버티며 늘어남)",
    "bottom": "가장 낮은 지점(최저점)",
    "concentric": "올리는 중 (줄어들며 들어 올림)",
    "lockout": "완전히 편 지점(락아웃)",
    "top": "가장 높은 지점",
}

PHASE_PAIR_KO = {
    "bench": ("내릴 때 (가슴으로)", "올릴 때 (위로 밀기)"),
    "squat": ("내릴 때 (앉기)", "올릴 때 (일어서기)"),
    "deadlift": ("내릴 때 (바닥으로)", "올릴 때 (들어 올리기)"),
    "ohp": ("내릴 때 (어깨로)", "올릴 때 (머리 위로 밀기)"),
}

# 관절 모멘트 부호 → 일반인용 작용 방향 설명 (+ 일 때, − 일 때)
MOMENT_ACTION_EASY = {
    "ankle": ("발바닥을 미는 힘", "발등을 당기는 힘"),
    "knee": ("무릎을 펴는 힘", "무릎을 굽히는 힘"),
    "hip": ("엉덩이를 펴는 힘", "고관절을 접는 힘"),
    "l5s1": ("허리를 꼿꼿이 세우는 힘", "상체를 앞으로 굽히는 힘"),
    "shoulder": ("팔을 앞으로/위로 미는 힘", "팔을 뒤로/아래로 당기는 힘"),
    "elbow": ("팔꿈치를 펴는 힘", "팔꿈치를 굽히는 힘"),
}


RESERVE_POOR = 0.25      # 근육 모델이 관절 모멘트의 25% 넘게 못 채우면 근육 비율을 믿지 않는다 (실제 영상 테스트로 정함)


@dataclass
class SimpleSummary:
    target_pct: float
    synergist_pct: float
    compensator_pct: float
    other_pct: float
    target_label: str
    synergist_label: str
    compensator_label: str
    headline: str
    bullets: list[str] = field(default_factory=list)
    quality_badge: str = ""
    quality_note: str = ""
    # 초·중급자용 두 가지 관점
    movers: list[tuple[str, str, float]] = field(default_factory=list)       # (그룹, 쉬운 이름, %) — 움직임을 만든 근육
    movers_method: str = "mechanical_work"
    stabilizers: list[tuple[str, str, float]] = field(default_factory=list)  # (그룹, 쉬운 이름, %) — 자세를 버틴 근육
    joint_peaks: list[dict[str, Any]] = field(default_factory=list)           # 관절 최대 압축력 (상세 패널용)
    quality_level: str = "ok"                                                 # ok | caution | poor


@dataclass
class FrameSnapshot:
    frame_idx: int
    time_s: float
    rep_index: int | None
    phase_ko: str
    bar_force_n: float | None
    joints: list[dict[str, Any]]
    muscles: list[dict[str, Any]]
    summary_line: str


def _muscle_ko(name: str) -> str:
    if name.endswith("_r"):
        return MUSCLE_EASY.get(name[:-2], name[:-2]) + " (오른쪽)"
    if name.endswith("_l"):
        return MUSCLE_EASY.get(name[:-2], name[:-2]) + " (왼쪽)"
    return MUSCLE_EASY.get(name, name)


def _group_names_for_role(ex_roles: dict[str, str], role: str, group_pct: dict[str, float]) -> str:
    gs = [g for g, r in ex_roles.items() if r == role and group_pct.get(g, 0.0) >= 0.5]
    if not gs:
        gs = [g for g, r in ex_roles.items() if r == role]
    gs.sort(key=lambda g: -group_pct.get(g, 0.0))
    return " · ".join(GROUP_EASY.get(g, g) for g in gs[:3]) if gs else "—"


def build_simple_summary(result: BiomechanicsResult, exercise_id: str,
                         dist_method: str = "torque_impulse") -> SimpleSummary:
    ex = get_exercise(exercise_id)
    d = result.distribution(dist_method, "set")
    if not d.defined:
        d = result.distribution("torque_impulse", "set")

    rp = d.by_role_pct
    gp = d.by_group_pct
    t_pct = float(rp.get("target", 0.0))
    s_pct = float(rp.get("synergist", 0.0))
    c_pct = float(rp.get("compensator", 0.0))
    o_pct = max(0.0, 100.0 - t_pct - s_pct - c_pct)

    t_lab = _group_names_for_role(ex.group_roles, "target", gp)
    s_lab = _group_names_for_role(ex.group_roles, "synergist", gp)
    c_lab = _group_names_for_role(ex.group_roles, "compensator", gp)

    # 움직임을 만든 근육: 기계적 일(늘어나며 버틴 일 + 줄어들며 들어 올린 일) 기준.
    # 토크 충격량은 '움직이지 않고 버틴 시간'까지 세서 척추기립근·종아리가 크게 잡히므로 초보자 요약에는 쓰지 않는다.
    dw = result.distribution("mechanical_work", "set")
    mv_src, mv_method = (dw, "mechanical_work") if dw.defined else (result.distribution("torque_impulse", "set"), "torque_impulse")
    movers = [(g, GROUP_EASY.get(g, g), float(v)) for g, v in sorted(mv_src.by_group_pct.items(), key=lambda x: -x[1])
              if v >= 1.0]
    # 자세를 버틴 근육: 이 운동에서 '안정근'으로 정의된 그룹의 토크 충격량 비율
    dti = result.distribution("torque_impulse", "set")
    stabilizers = [(g, GROUP_EASY.get(g, g), float(dti.by_group_pct.get(g, 0.0)))
                   for g, r in ex.group_roles.items() if r == "compensator" and dti.by_group_pct.get(g, 0.0) >= 1.0]
    stabilizers.sort(key=lambda x: -x[2])

    if movers:
        first = movers[0][1]
        second = f", 다음은 **{movers[1][1]}**" if len(movers) > 1 else ""
        headline = f"**{ex.display_name}**에서 가장 많이 일한 근육은 **{first}**{second}입니다."
    else:
        headline = (f"**{ex.display_name}** 한 세트에서 주동근 {t_pct:.1f}%, 보조근 {s_pct:.1f}% 비율로 "
                    "부담이 분배된 것으로 추정됩니다.")

    bullets: list[str] = []

    # 1) 움직임을 만든 근육 TOP 3
    if movers:
        top_txt = ", ".join(f"**{lab} {v:.0f}%**" for _, lab, v in movers[:3])
        bullets.append(f"**힘을 내서 바벨을 움직인 근육**: {top_txt}")
    # 2) 자세를 버틴 근육
    if stabilizers:
        st_txt = ", ".join(f"**{lab}**" for _, lab, _ in stabilizers[:2])
        st_pct = sum(v for _, _, v in stabilizers)
        bullets.append(f"**자세를 버틴 근육**: {st_txt}이(가) 움직이지 않고 버티는 일로 전체 근육 부담의 약 **{st_pct:.0f}%**를 맡았습니다.")

    # 3) 가장 힘든 순간: 근육 사용률(최대 근력 대비)이 가장 높았던 시점과 근육
    if result.muscles:
        top = max(result.muscles, key=lambda m: float(np.nanmax(m.activation)))
        k = int(np.nanargmax(top.activation))
        act = float(top.activation[k]) * 100.0
        phase_txt = ""
        for r in result.reps:
            if r.start_idx <= k <= r.end_idx:
                ph = next((p.name for p in r.phases if p.start_idx <= k <= p.end_idx), None)
                phase_txt = {"eccentric": " (내리는 중)", "bottom": " (최저점)", "concentric": " (올리는 중)",
                             "lockout": " (다 편 자세)"}.get(ph or "", "")
                break
        if act >= 5.0:
            bullets.append(f"**가장 힘든 순간**: 약 **{float(result.time_s[k]):.1f}초**{phase_txt} — "
                           f"이때 **{_muscle_ko(top.muscle)}**이(가) 최대 근력의 약 **{min(act, 100.0):.0f}%**를 썼습니다.")

    # 관절 최대 압축력(체중 배수) — 상세 패널용. 요약 문장에서는 빼서 겁주지 않는다.
    bm = float(result.inputs.get("body_mass_kg", 80.0))
    bw = max(1.0, bm * 9.80665)
    joint_peaks: list[dict[str, Any]] = []
    seen: set[str] = set()
    for j in result.joints:
        if j.joint in seen or j.joint not in ex.key_joints:
            continue
        seen.add(j.joint)
        c_peak = float(np.nanmax(j.contact_compression_n))
        joint_peaks.append({"관절": JOINT_EASY.get(j.joint, j.joint), "최대 누르는 힘 (N)": round(c_peak),
                            "체중 배수": round(c_peak / bw, 1),
                            "시점 (초)": round(float(j.peaks["contact_compression_n"].time_s), 2)})

    # 3) 반복 간 자세 변화 (있을 때만)
    pr = result.report.metrics.get("per_rep", [])
    dlean = result.report.metrics.get("set", {}).get("trunk_lean_change_deg")
    if dlean is not None and abs(dlean) >= 3.0 and len(pr) >= 2:
        a, b = pr[0], pr[-1]
        er_diff = b["group_pct"].get("erectors", 0.0) - a["group_pct"].get("erectors", 0.0)
        if dlean > 0:
            bullets.append(
                f"**후반부 자세 변화**: 마지막 반복({b['rep']}회)에서 상체가 처음보다 **{abs(dlean):.1f}° 더 숙여져**, "
                f"허리 부담 비율이 **{er_diff:+.1f}%p** 바뀌었습니다."
            )
        else:
            bullets.append(
                f"**후반부 자세 변화**: 마지막 반복({b['rep']}회)에서 상체가 처음보다 **{abs(dlean):.1f}° 더 세워졌습니다**."
            )

    # 4) 촬영 품질·신뢰도 한 줄 안내
    q = result.quality
    # 신뢰도 판정은 전체 합 reserve (모멘트가 작은 관절의 비율이 튀는 것 방지). 없으면 관절별 최댓값.
    worst_res = result.report.metrics.get("reserve_overall")
    if worst_res is None:
        worst_res = max(result.reserve_usage.values()) if result.reserve_usage else 0.0
    worst_res = float(worst_res)
    if q.side_view_score is not None:
        if q.yaw_deviation_deg is not None and q.yaw_deviation_deg >= 20.0:
            q_badge, q_level = "촬영 각도 주의", "poor"
            q_note = f"카메라가 정측면에서 약 {q.yaw_deviation_deg:.0f}° 벗어나 정확도가 떨어집니다. 정측면 90°에서 다시 찍으면 훨씬 정확해요."
        elif worst_res > RESERVE_POOR:
            q_badge, q_level = "근육 계산 신뢰 낮음", "poor"
            q_note = (f"영상에서 읽은 자세로 계산한 관절 힘의 {100 * worst_res:.0f}%를 근육 모델이 설명하지 못했어요. "
                      "관절 위치가 잘못 잡혔거나(가려짐·사선 촬영) 모델 범위를 벗어난 동작일 수 있으니 근육 비율은 참고하지 마세요.")
        elif worst_res > 0.05:
            q_badge, q_level = "참고용 (고중량·모델 한계)", "caution"
            q_note = (f"촬영 각도는 양호하지만(측면 점수 {q.side_view_score:.0f}/100), 평균 성인 근력 모델로는 이 중량의 "
                      f"{100 * worst_res:.1f}%를 설명하지 못해 일부 수치는 참고치로 보세요.")
        elif q.side_view_score >= 75:
            q_badge, q_level = "분석 신뢰도 양호", "ok"
            q_note = f"정측면 촬영 상태가 좋고(측면 점수 {q.side_view_score:.0f}/100, 편차 {q.yaw_deviation_deg:.1f}°) 근육 계산도 안정적입니다."
        else:
            q_badge, q_level = "분석 신뢰도 보통", "caution"
            q_note = f"측면 점수 {q.side_view_score:.0f}/100(편차 {q.yaw_deviation_deg:.1f}°)입니다. 카메라를 조금 더 옆에 두면 더 정확해집니다."
    else:
        q_level = "ok" if worst_res <= 0.05 else "caution"
        q_badge = "3D 정밀 분석" if worst_res <= 0.05 else "3D 분석 (일부 고부하 참고)"
        q_note = f"3D 데이터 기반 분석이며 근육 모델 초과율은 {100 * worst_res:.1f}%입니다."

    return SimpleSummary(
        target_pct=t_pct, synergist_pct=s_pct, compensator_pct=c_pct, other_pct=o_pct,
        target_label=t_lab, synergist_label=s_lab, compensator_label=c_lab,
        headline=headline, bullets=bullets, quality_badge=q_badge, quality_note=q_note,
        movers=movers, movers_method=mv_method, stabilizers=stabilizers, joint_peaks=joint_peaks,
        quality_level=q_level,
    )


def snapshot_at_frame(result: BiomechanicsResult, frame_idx: int, g: float = 9.80665) -> FrameSnapshot:
    """지정 프레임(시점)에서 각 관절·근육에 실제로 작용하고 있는 힘을 읽기 쉬운 표로 반환한다."""
    n = len(result.time_s)
    i = max(0, min(int(frame_idx), n - 1))
    t_s = float(result.time_s[i])

    rep_idx: int | None = None
    phase_ko = "준비 / 정지"
    for r in result.reps:
        if r.start_idx <= i <= r.end_idx:
            rep_idx = r.index
            for ph in r.phases:
                if ph.start_idx <= i <= ph.end_idx:
                    phase_ko = PHASE_EASY.get(ph.name, ph.name)
                    break
            break

    # 바벨 순간 수직 하중 m(g + a_y)
    bar_force_n: float | None = None
    bar = result.report.metrics.get("bar_filtered")
    load = float(result.inputs.get("external_mass_kg", 0.0))
    if bar is not None and load > 0 and n >= 3:
        dt = float(result.time_s[1] - result.time_s[0])
        a_y = np.gradient(np.gradient(bar[:, 1], dt), dt)
        bar_force_n = float(load * (g + a_y[i]))

    bm = float(result.inputs.get("body_mass_kg", 80.0))
    bw = max(1.0, bm * g)

    joint_rows: list[dict[str, Any]] = []
    side_tag = {"R": " (오른쪽)", "L": " (왼쪽)", "per_limb": "", "bilateral": ""}
    for j in result.joints:
        m_val = float(j.net_moment_nm[i])
        c_val = float(j.contact_compression_n[i])
        s_val = float(j.contact_shear_n[i])
        pos_txt, neg_txt = MOMENT_ACTION_EASY.get(j.joint, ("+", "−"))
        action = "거의 없음" if abs(m_val) < 3.0 else (pos_txt if m_val >= 0 else neg_txt)
        joint_rows.append({
            "관절": JOINT_EASY.get(j.joint, j.joint) + side_tag.get(j.side, ""),
            "각도 (°)": round(float(j.angle_deg[i]), 1),
            "작용 방향": action,
            "돌리는 힘 (Nm)": round(abs(m_val), 1),
            "누르는 힘 (N)": round(c_val),
            "체중 배수": round(c_val / bw, 1),
            "밀리는 힘 (N)": round(s_val),
        })

    muscle_rows: list[dict[str, Any]] = []
    for m in result.muscles:
        f_val = float(m.force_n[i])
        act = float(m.activation[i])
        if f_val < 5.0 and act < 0.01:
            continue
        muscle_rows.append({
            "근육": _muscle_ko(m.muscle),
            "역할": ROLE_EASY.get(m.role, m.role),
            "당기는 힘 (N)": round(f_val),
            "근육 사용률 (%)": round(100.0 * act, 1),
            "근육 응력 (kPa)": round(float(m.stress_kpa[i])),
            "_role": m.role,
        })
    muscle_rows.sort(key=lambda r: -r["당기는 힘 (N)"])

    if muscle_rows:
        top_m = muscle_rows[0]
        summary_line = (
            f"**{t_s:.2f}초 ({phase_ko})**: 지금 가장 강하게 일하는 근육은 **{top_m['근육']}** "
            f"(약 **{top_m['당기는 힘 (N)']:,} N**, 최대 근력의 **{top_m['근육 사용률 (%)']:.0f}%**)입니다."
        )
    else:
        summary_line = f"**{t_s:.2f}초 ({phase_ko})**: 현재 큰 근력이 걸리지 않는 구간입니다."

    return FrameSnapshot(
        frame_idx=i, time_s=t_s, rep_index=rep_idx, phase_ko=phase_ko,
        bar_force_n=bar_force_n, joints=joint_rows, muscles=muscle_rows, summary_line=summary_line,
    )


@dataclass
class PhaseComparison:
    available: bool
    ecc_label: str
    con_label: str
    ecc_duration_s: float
    con_duration_s: float
    muscles: list[dict[str, Any]] = field(default_factory=list)
    groups: list[dict[str, Any]] = field(default_factory=list)
    joints: list[dict[str, Any]] = field(default_factory=list)
    bullets: list[str] = field(default_factory=list)
    note: str = ""


def build_phase_comparison(result: BiomechanicsResult, exercise_id: str) -> PhaseComparison:
    """내릴 때(신장성) vs 올릴 때(단축성) 근육·관절 힘 추정치 비교.
    내릴 때도 근육은 쉬는 것이 아니라 늘어나면서 버틴다(신장성 수축) — '이완'이라고 부르지 않는다."""
    ex = get_exercise(exercise_id)
    ecc_label, con_label = PHASE_PAIR_KO.get(exercise_id, ("내릴 때", "올릴 때"))
    t = np.asarray(result.time_s, float)
    n = len(t)
    dt = float(t[1] - t[0]) if n >= 2 else 1.0 / 30.0

    ecc_mask = np.zeros(n, dtype=bool)
    con_mask = np.zeros(n, dtype=bool)
    ecc_durs: list[float] = []
    con_durs: list[float] = []
    for r in result.reps:
        for ph in r.phases:
            s_idx = max(0, min(ph.start_idx, n - 1))
            e_idx = max(s_idx, min(ph.end_idx, n - 1))
            if ph.name == "eccentric":
                ecc_mask[s_idx: e_idx + 1] = True
                ecc_durs.append(float(t[e_idx] - t[s_idx]))
            elif ph.name == "concentric":
                con_mask[s_idx: e_idx + 1] = True
                con_durs.append(float(t[e_idx] - t[s_idx]))

    if not ecc_mask.any() or not con_mask.any():
        return PhaseComparison(
            available=False,
            ecc_label=ecc_label,
            con_label=con_label,
            ecc_duration_s=0.0,
            con_duration_s=0.0,
            note="내렸다 올리는 반복이 1회 이상 온전히 잡히지 않아 내릴 때/올릴 때 비교를 표시할 수 없습니다.",
        )

    ecc_dur = float(np.mean(ecc_durs)) if ecc_durs else 0.0
    con_dur = float(np.mean(con_durs)) if con_durs else 0.0

    muscle_rows: list[dict[str, Any]] = []
    ecc_group_imp: dict[str, float] = {}
    con_group_imp: dict[str, float] = {}

    for m in result.muscles:
        f = np.asarray(m.force_n, float)
        act = np.asarray(m.activation, float)
        ef_mean = float(np.nanmean(f[ecc_mask]))
        cf_mean = float(np.nanmean(f[con_mask]))
        ef_peak = float(np.nanmax(f[ecc_mask]))
        cf_peak = float(np.nanmax(f[con_mask]))
        ea_mean = float(100.0 * np.nanmean(act[ecc_mask]))
        ca_mean = float(100.0 * np.nanmean(act[con_mask]))

        ecc_group_imp[m.group] = ecc_group_imp.get(m.group, 0.0) + float(np.nansum(np.maximum(f[ecc_mask], 0.0)) * dt)
        con_group_imp[m.group] = con_group_imp.get(m.group, 0.0) + float(np.nansum(np.maximum(f[con_mask], 0.0)) * dt)

        if max(ef_mean, cf_mean) < 10.0 and max(ef_peak, cf_peak) < 25.0:
            continue
        muscle_rows.append({
            "근육": _muscle_ko(m.muscle),
            "부위": GROUP_EASY.get(m.group, m.group),
            "역할": ROLE_EASY.get(m.role, m.role),
            "내릴 때 평균 힘 (N)": round(ef_mean),
            "올릴 때 평균 힘 (N)": round(cf_mean),
            "차이 (올릴−내릴, N)": round(cf_mean - ef_mean),
            "내릴 때 최대 힘 (N)": round(ef_peak),
            "올릴 때 최대 힘 (N)": round(cf_peak),
            "내릴 때 사용률 (%)": round(ea_mean, 1),
            "올릴 때 사용률 (%)": round(ca_mean, 1),
            "_role": m.role,
            "_muscle": m.muscle,
        })
    muscle_rows.sort(key=lambda r: -max(r["내릴 때 평균 힘 (N)"], r["올릴 때 평균 힘 (N)"]))

    ecc_tot = sum(ecc_group_imp.values()) or 1.0
    con_tot = sum(con_group_imp.values()) or 1.0
    group_rows: list[dict[str, Any]] = []
    for g in sorted(set(ecc_group_imp) | set(con_group_imp)):
        ep = 100.0 * ecc_group_imp.get(g, 0.0) / ecc_tot
        cp = 100.0 * con_group_imp.get(g, 0.0) / con_tot
        if ep < 0.5 and cp < 0.5:
            continue
        r_key = ex.group_roles.get(g, "other")
        group_rows.append({
            "근육 부위": GROUP_EASY.get(g, g),
            "역할": ROLE_EASY.get(r_key, r_key),
            "내릴 때 (%)": round(ep, 1),
            "올릴 때 (%)": round(cp, 1),
            "차이 (%p)": round(cp - ep, 1),
            "_role": r_key,
            "_group": g,
        })
    group_rows.sort(key=lambda r: -max(r["내릴 때 (%)"], r["올릴 때 (%)"]))

    joint_rows: list[dict[str, Any]] = []
    seen_j: set[str] = set()
    for j in result.joints:
        if j.joint not in ex.key_joints or j.joint in seen_j:
            continue
        seen_j.add(j.joint)
        joint_rows.append({
            "관절": JOINT_EASY.get(j.joint, j.joint),
            "내릴 때 최대 토크 (Nm)": round(float(np.nanmax(np.abs(j.net_moment_nm[ecc_mask]))), 1),
            "올릴 때 최대 토크 (Nm)": round(float(np.nanmax(np.abs(j.net_moment_nm[con_mask]))), 1),
            "내릴 때 최대 압축력 (N)": round(float(np.nanmax(j.contact_compression_n[ecc_mask]))),
            "올릴 때 최대 압축력 (N)": round(float(np.nanmax(j.contact_compression_n[con_mask]))),
        })

    bullets: list[str] = [
        f"1회 평균 템포는 **{ecc_label} {ecc_dur:.2f}초**, **{con_label} {con_dur:.2f}초**입니다."
    ]
    if muscle_rows:
        top_con = max(muscle_rows, key=lambda r: r["올릴 때 평균 힘 (N)"])
        top_ecc = max(muscle_rows, key=lambda r: r["내릴 때 평균 힘 (N)"])
        bullets.append(
            f"평균 힘이 가장 큰 근육은 내릴 때 **{top_ecc['근육']}**({top_ecc['내릴 때 평균 힘 (N)']:,} N), "
            f"올릴 때 **{top_con['근육']}**({top_con['올릴 때 평균 힘 (N)']:,} N)입니다. "
            "내릴 때도 근육은 늘어나면서 무게를 버팁니다."
        )
        big_diff = max(muscle_rows, key=lambda r: abs(r["차이 (올릴−내릴, N)"]))
        if abs(big_diff["차이 (올릴−내릴, N)"]) >= 20:
            higher = "올릴 때" if big_diff["차이 (올릴−내릴, N)"] > 0 else "내릴 때"
            bullets.append(
                f"구간 차이가 가장 큰 근육은 **{big_diff['근육']}**으로, {higher} 구간에서 평균 힘이 "
                f"약 **{abs(big_diff['차이 (올릴−내릴, N)']):,} N** 더 크게 추정됩니다."
            )

    return PhaseComparison(
        available=True,
        ecc_label=ecc_label,
        con_label=con_label,
        ecc_duration_s=round(ecc_dur, 2),
        con_duration_s=round(con_dur, 2),
        muscles=muscle_rows[:10],
        groups=group_rows,
        joints=joint_rows,
        bullets=bullets,
        note="내릴 때·올릴 때 근육 힘은 바벨 가속도와 자세 변화로 계산한 역학 모델 추정치입니다(근전도 측정값 아님).",
    )


def build_rep_breakdown(result: BiomechanicsResult, exercise_id: str,
                        dist_method: str = "torque_impulse") -> dict[str, Any]:
    """반복 횟수별(Rep 1..K) 템포·근육 분배·자세 변화 요약 표와 설명을 만든다."""
    t = np.asarray(result.time_s, float)
    pr_meta = {row["rep"]: row for row in result.report.metrics.get("per_rep", [])}
    rows: list[dict[str, Any]] = []

    for r in result.reps:
        d = result.distribution(dist_method, "rep", r.index)
        if not d.defined:
            d = result.distribution("torque_impulse", "rep", r.index)
        tot_s = float(t[r.end_idx] - t[r.start_idx])
        ecc_s = sum(float(t[ph.end_idx] - t[ph.start_idx]) for ph in r.phases if ph.name == "eccentric")
        con_s = sum(float(t[ph.end_idx] - t[ph.start_idx]) for ph in r.phases if ph.name == "concentric")

        # 이 반복에서 가장 큰 힘을 낸 근육
        sl = slice(r.start_idx, r.end_idx + 1)
        top_m_name = "—"
        top_m_f = 0.0
        for m in result.muscles:
            pf = float(np.nanmax(m.force_n[sl]))
            if pf > top_m_f:
                top_m_f = pf
                top_m_name = _muscle_ko(m.muscle)

        row: dict[str, Any] = {
            "반복": f"{r.index}회",
            "총 시간 (초)": round(tot_s, 2),
            "내릴 때 (초)": round(ecc_s, 2),
            "올릴 때 (초)": round(con_s, 2),
            "주동근 (%)": round(float(d.by_role_pct.get("target", 0.0)), 1),
            "보조근 (%)": round(float(d.by_role_pct.get("synergist", 0.0)), 1),
            "안정근 (%)": round(float(d.by_role_pct.get("compensator", 0.0)), 1),
            "최대 힘 근육": f"{top_m_name} ({round(top_m_f):,} N)" if top_m_f >= 10 else "—",
        }
        meta = pr_meta.get(r.index, {})
        if "trunk_lean_deg" in meta:
            row["핵심 시점 상체 숙임 (°)"] = round(float(meta["trunk_lean_deg"]), 1)
        rows.append(row)

    bullets: list[str] = []
    if len(rows) >= 2:
        first, last = rows[0], rows[-1]
        t_delta = last["주동근 (%)"] - first["주동근 (%)"]
        c_delta = last["안정근 (%)"] - first["안정근 (%)"]
        dur_delta = last["올릴 때 (초)"] - first["올릴 때 (초)"]
        bullets.append(
            f"1회차 대비 마지막 {last['반복']}에서 모델 추정 주동근 비율은 **{first['주동근 (%)']:.1f}% → {last['주동근 (%)']:.1f}% ({t_delta:+.1f}%p)**, "
            f"안정근 비율은 **{first['안정근 (%)']:.1f}% → {last['안정근 (%)']:.1f}% ({c_delta:+.1f}%p)** 변화했습니다."
        )
        if abs(dur_delta) >= 0.15:
            bullets.append(
                f"올리는 시간은 1회차 **{first['올릴 때 (초)']:.2f}초**에서 {last['반복']} **{last['올릴 때 (초)']:.2f}초**로 "
                f"{'느려졌습니다(피로 누적 신호 가능성).' if dur_delta > 0 else '빨라졌습니다.'}"
            )
    elif len(rows) == 1:
        bullets.append("1회 반복 영상입니다. 여러 회 연속 촬영하면 세트 후반부 피로에 따른 패턴 변화를 비교할 수 있습니다.")

    return {"rows": rows, "bullets": bullets}
