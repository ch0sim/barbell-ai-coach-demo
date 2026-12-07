"""초·중급자용 자세 체크 카드 (규칙 기반).

이미 계산된 기구학 지표(report.metrics)와 반복 구간만 읽어서 '관찰 사실 + 일반적인 코칭 큐'를 만든다.
숫자는 모두 측정값이며, 판정 기준(임계값)은 아래 상수로 공개한다. 의학적 판단이 아니다.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from core.schemas import BiomechanicsResult

# 판정 기준 (UI 의 '판정 기준 보기'에 그대로 노출)
BAR_PATH_OK_M = 0.05            # 바-발 중앙 수평 편차 5 cm 이내 = 균형 좋음
LEAN_DRIFT_WARN_DEG = 5.0       # 첫 반복 대비 마지막 반복 상체 숙임 증가 5° 이상 = 피로 신호
TEMPO_SLOWDOWN_WARN = 0.25      # 올리는 시간 25% 이상 느려짐 = 한계 근접 신호
FOREARM_VERTICAL_OK_DEG = 10.0  # 벤치 최저점 전완 기울기 10° 이내 = 수직에 가까움
OHP_LEAN_BACK_WARN_DEG = 10.0   # OHP 상체 젖힘 10° 이상
DEPTH_PARALLEL_M = 0.0          # 고관절이 무릎 높이 이하 = 패러렐 이상
DEPTH_NEAR_M = -0.05            # 패러렐 위 5 cm 이내

CRITERIA = [
    f"바 경로: 바가 발 중앙에서 {BAR_PATH_OK_M * 100:.0f} cm 이내로 움직이면 '좋음'",
    f"후반 자세 변화: 첫 반복 대비 상체가 {LEAN_DRIFT_WARN_DEG:.0f}° 이상 더 숙여지면 '확인'",
    f"속도 저하: 올리는 시간이 첫 반복보다 {TEMPO_SLOWDOWN_WARN * 100:.0f}% 이상 길어지면 '확인'",
    f"벤치 전완: 최저점에서 전완이 수직에서 {FOREARM_VERTICAL_OK_DEG:.0f}° 이내면 '좋음'",
    f"OHP 허리: 상체를 뒤로 {OHP_LEAN_BACK_WARN_DEG:.0f}° 이상 젖히면 '확인'",
    "스쿼트 깊이: 고관절이 무릎 높이 이하면 '패러렐 이상', 5 cm 이내 위면 '거의 패러렐'",
]


@dataclass
class FormItem:
    key: str
    title: str
    status: str          # good | check | info
    value: str           # 측정값 한 줄
    tip: str             # 일반 코칭 큐 한 줄


STATUS_LABEL = {"good": "좋음", "check": "확인", "info": "참고"}


def _kin(result: BiomechanicsResult, key: str) -> np.ndarray | None:
    v = result.report.metrics.get("kinematics", {}).get(key)
    return None if v is None else np.asarray(v, float)


def _phase_durations(result: BiomechanicsResult, name: str) -> list[float]:
    t = np.asarray(result.time_s, float)
    out = []
    for r in result.reps:
        d = sum(float(t[p.end_idx] - t[p.start_idx]) for p in r.phases if p.name == name)
        if d > 0:
            out.append(d)
    return out


def _bar_path(result: BiomechanicsResult, label: str = "발 중앙") -> FormItem | None:
    devs = [row["bar_midfoot_max_dev_m"] for row in result.report.metrics.get("per_rep", [])
            if row.get("bar_midfoot_max_dev_m") is not None]
    if not devs:
        return None
    worst = max(devs, key=abs)
    cm = abs(worst) * 100
    side = "앞(발끝 쪽)" if worst > 0 else "뒤(뒤꿈치 쪽)"
    if abs(worst) <= BAR_PATH_OK_M:
        return FormItem("bar_path", "바 경로", "good", f"바가 {label}에서 최대 {cm:.1f} cm 이내로 움직였어요.",
                        "바가 발 중앙 위에서 수직으로 오르내리면 균형이 가장 안정적입니다.")
    return FormItem("bar_path", "바 경로", "check", f"바가 {label}보다 최대 {cm:.1f} cm {side}로 벗어났어요.",
                    "바가 발 중앙에서 멀어질수록 허리·무릎이 버텨야 하는 힘이 커집니다. 바를 몸 가까이 붙여 보세요.")


def _lean_drift(result: BiomechanicsResult) -> FormItem | None:
    d = result.report.metrics.get("set", {}).get("trunk_lean_change_deg")
    pr = result.report.metrics.get("per_rep", [])
    if d is None or len(pr) < 2:
        return None
    if d >= LEAN_DRIFT_WARN_DEG:
        return FormItem("lean_drift", "후반 자세 변화", "check",
                        f"마지막 반복에서 상체가 첫 반복보다 {d:.1f}° 더 숙여졌어요.",
                        "세트 후반에 상체가 무너지면 허리 부담이 커집니다. 중량을 조금 줄이거나 반복 수를 줄여 보세요.")
    return FormItem("lean_drift", "후반 자세 변화", "good", f"반복 내내 상체 각도 변화가 {abs(d):.1f}°로 일정했어요.",
                    "세트 끝까지 같은 자세를 유지한 좋은 세트입니다.")


def _tempo(result: BiomechanicsResult) -> FormItem | None:
    con = _phase_durations(result, "concentric")
    if len(con) < 2:
        return None
    slow = con[-1] / con[0] - 1.0 if con[0] > 0 else 0.0
    if slow >= TEMPO_SLOWDOWN_WARN:
        return FormItem("tempo", "올리는 속도", "check",
                        f"올리는 시간이 {con[0]:.2f}초 → {con[-1]:.2f}초로 {slow * 100:.0f}% 길어졌어요.",
                        "속도가 크게 느려지면 실패 지점에 가깝다는 신호예요. 남은 반복 여유(RIR)를 고려해 보세요.")
    if slow <= -TEMPO_SLOWDOWN_WARN:
        return FormItem("tempo", "올리는 속도", "info",
                        f"올리는 시간이 {con[0]:.2f}초 → {con[-1]:.2f}초로 {abs(slow) * 100:.0f}% 짧아졌어요.",
                        "첫 반복을 천천히 시작했거나 영상 앞부분 준비 동작이 포함됐을 수 있어요. 아직 여유가 있는 중량입니다.")
    return FormItem("tempo", "올리는 속도", "good",
                    f"올리는 시간이 {con[0]:.2f}초 → {con[-1]:.2f}초로 일정하게 유지됐어요.",
                    "반복마다 속도가 비슷하면 아직 여유가 있는 중량입니다.")


def _squat_depth(result: BiomechanicsResult) -> FormItem | None:
    hb = _kin(result, "hip_below_knee_m")
    if hb is None or not result.reps:
        return None
    vals = [float(np.nanmax(hb[r.start_idx:r.end_idx + 1])) for r in result.reps]
    best = min(vals)          # 가장 얕았던 반복 기준
    if best >= DEPTH_PARALLEL_M:
        return FormItem("depth", "스쿼트 깊이", "good", "모든 반복에서 고관절이 무릎 높이 이하까지 내려갔어요 (패러렐 이상).",
                        "허리가 말리지 않는 범위에서 지금 깊이를 유지하세요.")
    if best >= DEPTH_NEAR_M:
        return FormItem("depth", "스쿼트 깊이", "info",
                        f"가장 얕은 반복은 패러렐보다 {abs(best) * 100:.1f} cm 위였어요 (거의 패러렐).",
                        "조금 더 앉으면 엉덩이·허벅지 안쪽 근육 사용이 늘어납니다.")
    return FormItem("depth", "스쿼트 깊이", "info",
                    f"가장 얕은 반복은 패러렐보다 {abs(best) * 100:.1f} cm 위였어요 (하프 스쿼트 깊이).",
                    "깊이가 얕으면 앞허벅지 위주가 됩니다. 목표에 맞게 깊이를 정해 보세요.")


def _bench_forearm(result: BiomechanicsResult) -> FormItem | None:
    fa = _kin(result, "forearm_from_vertical_deg")
    if fa is None or not result.reps:
        return None
    vals = [float(fa[r.bottom_idx]) for r in result.reps if 0 <= r.bottom_idx < len(fa)]
    if not vals:
        return None
    worst = max(vals, key=abs)
    if abs(worst) <= FOREARM_VERTICAL_OK_DEG:
        return FormItem("forearm", "최저점 전완 각도", "good",
                        f"바가 가슴에 닿을 때 전완이 수직에서 {abs(worst):.0f}° 이내였어요.",
                        "전완이 수직이면 바 무게가 뼈로 곧게 전달돼 팔꿈치 부담이 가장 작습니다.")
    side = "머리 쪽" if worst < 0 else "발 쪽"
    return FormItem("forearm", "최저점 전완 각도", "check",
                    f"바가 가슴에 닿을 때 전완이 {side}으로 {abs(worst):.0f}° 기울었어요.",
                    "바를 내리는 위치를 조절해 최저점에서 손목이 팔꿈치 바로 위에 오도록 해 보세요.")


def _ohp_lean(result: BiomechanicsResult) -> FormItem | None:
    tl = _kin(result, "trunk_lean_deg")
    if tl is None or not result.reps:
        return None
    back = -min(float(np.nanmin(tl[r.start_idx:r.end_idx + 1])) for r in result.reps)
    if back >= OHP_LEAN_BACK_WARN_DEG:
        return FormItem("ohp_lean", "허리 젖힘", "check", f"밀어 올릴 때 상체가 뒤로 최대 {back:.0f}° 젖혀졌어요.",
                        "허리를 많이 젖히면 허리 부담이 커지고 가슴 운동에 가까워집니다. 엉덩이·복부에 힘을 주고 서 보세요.")
    return FormItem("ohp_lean", "허리 젖힘", "good", f"상체 젖힘이 최대 {max(back, 0.0):.0f}°로 작았어요.",
                    "몸통을 곧게 세운 채 바를 머리 위로 밀어낸 좋은 자세입니다.")


ROW_SWING_WARN_DEG = 15.0       # 바벨로우 한 반복 안에서 상체 각도 변화 15° 이상 = 반동
CRITERIA.append(f"바벨로우 반동: 한 반복 안에서 상체 각도가 {ROW_SWING_WARN_DEG:.0f}° 이상 움직이면 '확인'")


def _row_swing(result: BiomechanicsResult) -> FormItem | None:
    tl = _kin(result, "trunk_lean_deg")
    if tl is None or not result.reps:
        return None
    swings = [float(np.nanmax(tl[r.start_idx:r.end_idx + 1]) - np.nanmin(tl[r.start_idx:r.end_idx + 1]))
              for r in result.reps]
    worst = max(swings)
    mean_lean = float(np.nanmean([tl[r.start_idx:r.end_idx + 1].mean() for r in result.reps]))
    if worst >= ROW_SWING_WARN_DEG:
        return FormItem("row_swing", "상체 반동", "check",
                        f"한 반복 안에서 상체 각도가 최대 {worst:.0f}° 움직였어요 (평균 숙임 {mean_lean:.0f}°).",
                        "상체를 들어 올리며 당기면 등 대신 허리와 반동으로 들게 됩니다. 상체를 고정하고 팔꿈치로 당겨 보세요.")
    return FormItem("row_swing", "상체 반동", "good",
                    f"반복 중 상체 각도 변화가 최대 {worst:.0f}°로 작았어요 (평균 숙임 {mean_lean:.0f}°).",
                    "상체를 고정한 채 등 근육으로 당긴 좋은 자세입니다.")


def build_form_check(result: BiomechanicsResult, exercise_id: str) -> list[FormItem]:
    items: list[FormItem | None] = []
    if exercise_id == "squat":
        items += [_squat_depth(result), _bar_path(result), _lean_drift(result), _tempo(result)]
    elif exercise_id == "deadlift":
        items += [_bar_path(result), _lean_drift(result), _tempo(result)]
    elif exercise_id == "bench":
        items += [_bench_forearm(result), _tempo(result)]
    elif exercise_id == "ohp":
        items += [_ohp_lean(result), _bar_path(result), _tempo(result)]
    elif exercise_id == "row":
        items += [_row_swing(result), _tempo(result)]
    else:
        items += [_bar_path(result), _tempo(result)]
    return [i for i in items if i is not None]
