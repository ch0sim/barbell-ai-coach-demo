"""OpenSim 모델(.osim)에서 근육 파라미터를 다시 뽑아 data/anatomy_params.json 을 갱신한다 (DESIGN §6.4, §15-1).

    .venv\\Scripts\\python.exe tools\\derive_anatomy_from_osim.py
    .venv\\Scripts\\python.exe tools\\derive_anatomy_from_osim.py --check      # 파일은 안 쓰고 결과만 출력

입력 (models/osim/):
    LaiUhlrich2022.osim                 OpenCap 기본 하지 모델 (Rajagopal 2016 계열). 하지 근육 11개.
    Model_Pose2Sim_muscles_flex.osim    Beaucage-Gauvreau et al. 2019 LFB 기반 전신 요추 모델 (Pose2Sim, BSD-3-Clause).
                                        요추 척추기립근·복직근 (좌우 합).
    MOBL_ARMS_41.osim                   Saul et al. 2015 MoBL-ARMS 상지 모델 (OpenSim 4.1, CEINMS-RT, Apache-2.0).
                                        어깨(대흉근·삼각근·광배근) + 팔꿈치(삼두·이두·상완근) 7개.

뽑는 값 (내부 근육 = OpenSim 근육 다발 합):
    Fmax          = Σ max_isometric_force_i                          → pcsa_cm2 = Fmax / 비장력(60 N/cm²)
    모멘트 암 r(θ) = Σ Fmax_i r_i(θ) / Σ Fmax_i     (r_i = Muscle.computeMomentArm, 다른 관절은 0°)
                    부호를 내부 해부학 + 방향으로 맞춘다 (DESIGN §3.4).
    작용선 β(θ)    = 관절을 가로지르는 경로 구간(근위 쪽 마지막 점 → 원위 쪽 첫 점)이 원위 분절을 당기는 방향과
                    기준 장축(근위 방향) 사이 각, 시상면 투영, + = 전방.  다발 방향은 Fmax 가중 벡터 합.
    전달비 k(θ)    = |r_eff| / |가로지르는 구간의 관절 중심 모멘트 암|.  접촉력 계산에서 원위 분절에 걸리는 힘 = k·F.
                    고정 관절 중심을 쓰는 내부 자유물체도와 모멘트가 맞도록 하는 보정이다
                    (고관절·L5/S1 = 1, 슬개골 기구·이동 회전중심(walker knee)이 있는 무릎에서 1 과 달라진다).

결합 제약(CoordinateCouplerConstraint) 처리:
    - 요추(LFB): L5_S1_Flex_Ext 에 L4~T12·Abdomen 이 결합(총 굴곡 = L5/S1 ÷ 0.14). 결합을 켠 상태에서
      전체 요추 굴곡 자세(−20°~+60°)를 잡은 뒤, 요추 결합 제약을 끈 복사 모델에서 L5_S1_Flex_Ext 단일 관절
      computeMomentArm 을 계산한다(가로지르는 구간 기하 모멘트 암과 0.1 mm 이내 일치).
    - 어깨(MoBL-ARMS):
      * 시상면 굴곡(shoulder): elv_angle = 90° 에서 견갑·쇄골 결합(scapulohumeral rhythm)을 켠 자세를 잡고,
        견갑 결합 제약을 끈 복사 모델에서 순수 관절와상완(GH) computeMomentArm(shoulder_elv) 을 계산한다
        (내부 솔버는 승모근·전거근 없는 고정 GH 관절 모델이라, 결합 상태 그대로 쓰면 견갑 기시 근육 모멘트 암이 약 1/3 축소됨).
      * 수평내전(shoulder_hadd): shoulder_elv = 90° 에서 elv_angle = 0°~90° 자세를 잡고,
        상완 축회전 결합(shoulder1_r2_con)을 끈 복사 모델에서 순수 수평내전(+ = 수평내전) 모멘트 암을 계산한다.

opensim 패키지는 이 도구에만 필요하다(앱 실행에는 불필요).
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SPECIFIC_TENSION = 60.0
MIN_MOMENT_ARM_M = 0.002          # 그리드 전체에서 이보다 작으면 그 관절을 가로지르지 않는 것으로 본다
TRANSMISSION_CLIP = (0.5, 1.5)    # 가동범위 끝에서 가로지르는 구간 모멘트 암이 0 에 가까워 비율이 튀는 것을 막는다

LOWER_FILE = "LaiUhlrich2022.osim"
LUMBAR_FILE = "Model_Pose2Sim_muscles_flex.osim"
SHOULDER_FILE = "MOBL_ARMS_41.osim"
REMOVED_MUSCLES = ["pectoralis_major"]     # 2026-11-29 쇄골두/흉골두로 분리

# 내부 근육 → (OpenSim 다발, 근육군)
LOWER_MUSCLES = {
    "vasti": (["vaslat_r", "vasmed_r", "vasint_r"], "quadriceps"),
    "rectus_femoris": (["recfem_r"], "quadriceps"),
    "gluteus_maximus": (["glmax1_r", "glmax2_r", "glmax3_r"], "glutes"),
    "hamstrings": (["bflh_r", "semimem_r", "semiten_r"], "hamstrings"),
    "biceps_femoris_short": (["bfsh_r"], "hamstrings"),
    "adductor_magnus": (["addmagDist_r", "addmagIsch_r", "addmagMid_r", "addmagProx_r"], "adductors"),
    # 고관절 굴곡 60° 이하에서는 굴곡근, 깊은 굴곡(> 70°)에서는 신전근으로 바뀐다 (스쿼트 최저점 고관절 신전 용량)
    "adductor_longus_brevis": (["addlong_r", "addbrev_r"], "adductors"),
    "iliopsoas": (["iliacus_r", "psoas_r"], "hip_flexors"),
    "gastrocnemius": (["gasmed_r", "gaslat_r"], "calves"),
    "soleus": (["soleus_r"], "calves"),
    "tibialis_anterior": (["tibant_r"], "dorsiflexors"),
}

SHOULDER_MUSCLES = {
    # 쇄골두(굴곡)와 흉골·늑골두(30° 이상 굴곡에서 신전, 수평내전은 강함)는 시상면 작용 부호가 반대라
    # 하나로 합치면 Fmax 가중 평균이 상쇄되어 벤치프레스에서 대흉근이 거의 쓰이지 않는다 → 분리.
    "pectoralis_major_clavicular": (["PECM1"], "pectorals"),
    "pectoralis_major_sternal": (["PECM2", "PECM3"], "pectorals"),
    "anterior_deltoid": (["DELT1"], "anterior_deltoid"),
    "middle_deltoid": (["DELT2"], "lateral_deltoid"),
    "posterior_deltoid": (["DELT3"], "posterior_deltoid"),     # 바벨로우 등 당기기 동작용 (2026-11-29 추가)
    "latissimus_dorsi": (["LAT1", "LAT2", "LAT3"], "lats"),
    "triceps": (["TRIlong", "TRIlat", "TRImed"], "triceps"),
    "biceps": (["BIClong", "BICshort"], "elbow_flexors"),
    "brachialis": (["BRA"], "elbow_flexors"),
}

# 관절 → 좌표, 내부 부호(내부 + 모멘트 = sign × OpenSim 좌표 + 방향), 각도 그리드, 원위 쪽 몸체, 기준 장축(근위점, 원위점)
LOWER_DISTAL_HIP = {"femur_r", "patella_r", "tibia_r", "talus_r", "calcn_r", "toes_r"}
LOWER_DISTAL_KNEE = {"tibia_r", "talus_r", "calcn_r", "toes_r"}
LOWER_JOINTS = {
    "hip": dict(coord="hip_flexion_r", sign=-1.0, grid=list(range(-20, 121, 10)), distal=LOWER_DISTAL_HIP,
                axis=("joint:hip_r", "joint:walker_knee_r"), center="joint:hip_r"),
    "knee": dict(coord="knee_angle_r", sign=-1.0, grid=list(range(0, 141, 10)), distal=LOWER_DISTAL_KNEE,
                 axis=("joint:walker_knee_r", "joint:ankle_r"), center="joint:walker_knee_r"),
    # 내부 모델에서 발목 압축 축은 경골 장축(무릎→발목)
    "ankle": dict(coord="ankle_angle_r", sign=-1.0, grid=list(range(-40, 41, 10)), distal={"talus_r", "calcn_r", "toes_r"},
                  axis=("joint:walker_knee_r", "joint:ankle_r"), center="joint:ankle_r"),
}

LUMBAR_DISTAL_L5S1 = {
    "lumbar5", "lumbar4", "lumbar3", "lumbar2", "lumbar1", "torso", "head", "Abdomen",
    "humerus_r", "ulna_r", "radius_r", "hand_r", "humerus_l", "ulna_l", "radius_l", "hand_l",
}
LUMBAR_L5S1_FRACTION = 0.14   # LFB 모델의 6개 요추 관절 결합 합(1.00) 중 L5/S1 분담비 (L5_S1_Flex_Ext = -0.14 * 총굴곡)

SHOULDER_DISTAL_GH = {"humerus", "ulna", "radius", "proximal_row", "hand"}
SHOULDER_DISTAL_ELBOW = {"ulna", "radius", "proximal_row", "hand"}


def _osim():
    try:
        import opensim  # noqa: PLC0415
    except ImportError:
        sys.exit("opensim 패키지가 필요합니다:  .venv\\Scripts\\python.exe -m pip install opensim==4.6")
    opensim.Logger.setLevelString("error")
    return opensim


class Model:
    def __init__(self, path: Path, disable_constraints: list[str] | None = None):
        osim = _osim()
        # OpenSim C++ 는 비 ASCII(한글) 경로를 못 연다 → ASCII 임시 폴더로 복사해서 연다
        tmp = Path(tempfile.mkdtemp(prefix="osim_"))
        local = tmp / path.name
        shutil.copyfile(path, local)
        self.m = osim.Model(str(local))
        if disable_constraints:
            cs = self.m.getConstraintSet()
            for name in disable_constraints:
                if cs.contains(name):
                    cs.get(name).set_isEnforced(False)
        self.s = self.m.initSystem()
        self.name = self.m.getName()
        self.path = path

    def neutral(self) -> None:
        cs = self.m.getCoordinateSet()
        for i in range(cs.getSize()):
            c = cs.get(i)
            if c.isConstrained(self.s):
                continue
            v = min(max(0.0, c.getRangeMin()), c.getRangeMax())
            c.setValue(self.s, v, False)
        self.m.assemble(self.s)
        self.m.realizePosition(self.s)

    def set_deg(self, coord: str, deg: float) -> None:
        self.neutral()
        self.m.getCoordinateSet().get(coord).setValue(self.s, math.radians(deg), True)
        self.m.realizePosition(self.s)

    def copy_coords_from(self, other: Model) -> None:
        cs_src = other.m.getCoordinateSet()
        cs_dst = self.m.getCoordinateSet()
        for i in range(cs_src.getSize()):
            cs_dst.get(i).setValue(self.s, cs_src.get(i).getValue(other.s), False)
        self.m.realizePosition(self.s)

    def point(self, spec: str) -> np.ndarray:
        kind, name = spec.split(":")
        if kind == "joint":
            v = self.m.getJointSet().get(name).getChildFrame().getPositionInGround(self.s)
        else:
            v = self.m.getMarkerSet().get(name).getLocationInGround(self.s)
        return np.array([v.get(0), v.get(1), v.get(2)])

    def muscle(self, name: str):
        return self.m.getMuscles().get(name)

    def moment_arm(self, muscle: str, coord: str) -> float:
        return float(self.muscle(muscle).computeMomentArm(self.s, self.m.getCoordinateSet().get(coord)))

    def crossing(self, muscle: str, distal: set[str]) -> tuple[np.ndarray, np.ndarray] | None:
        """관절을 가로지르는 경로 구간: (원위 쪽 첫 점, 원위 몸체가 당겨지는 단위 방향), ground 좌표.

        근육 XML 경로 순서가 근위→원위 또는 원위→근위 어느 쪽이든 처리한다.
        """
        path = self.muscle(muscle).getGeometryPath().getCurrentPath(self.s)
        pts = []
        for i in range(path.getSize()):
            p = path.get(i)
            loc = p.getLocationInGround(self.s)
            pts.append((p.getParentFrame().findBaseFrame().getName(), np.array([loc.get(0), loc.get(1), loc.get(2)])))
        for k in range(1, len(pts)):
            b0, b1 = pts[k - 1][0], pts[k][0]
            if (b0 in distal) != (b1 in distal):
                pt_d, pt_p = (pts[k][1], pts[k - 1][1]) if b1 in distal else (pts[k - 1][1], pts[k][1])
                d = pt_p - pt_d
                n = np.linalg.norm(d)
                return (pt_d, d / n) if n > 1e-9 else None
        return None


def beta_deg(direction: np.ndarray, prox: np.ndarray, dist: np.ndarray, distal_is_up: bool = False) -> float:
    """시상면(ground x 전방, y 위) 투영 각. 기준 u = 원위→근위 장축.

    사지(distal_is_up=False): 원위 분절이 아래로 뻗으므로 ê_inf = −u, ê_ant = R(+90°)·ê_inf = (u_y, −u_x).
    상체/L5S1(distal_is_up=True): 원위 분절(몸통)이 위로 뻗으므로 ê_inf = +u, ê_ant = R(+90°)·ê_inf = (−u_y, u_x) (DESIGN §3.5).
    """
    u = (prox - dist)[:2]
    u = u / np.linalg.norm(u)
    e_ant = np.array([-u[1], u[0]]) if distal_is_up else np.array([u[1], -u[0]])
    d = direction[:2]
    return float(np.degrees(np.arctan2(d @ e_ant, d @ u)))


def derive(model: Model, muscles: dict, joints: dict) -> dict:
    """transmission: 관절을 가로지르는 구간의 힘 / 근력 = |r_eff| / |r_cross|.
    r_eff = computeMomentArm (−dL/dq), r_cross = 가로지르는 직선 구간의 관절 중심 모멘트 암(시상면).
    단순 경로면 ≈ 1, 슬개골 기구(대퇴사두근 → 슬개건)처럼 중간 몸체가 끼면 F_pt/F_q 비율이 된다."""
    out = {}
    for internal, (parts, group) in muscles.items():
        fmax = np.array([model.muscle(p).getMaxIsometricForce() for p in parts])
        entry = {"group": group, "parts": parts, "f_max_parts_n": [round(float(f), 1) for f in fmax],
                 "f_max_n": round(float(fmax.sum()), 1), "moment_arms": {}, "line_of_action_deg": {}, "transmission": {}}
        for joint, spec in joints.items():
            r_rows, b_rows, k_rows = [], [], []
            for deg in spec["grid"]:
                model.set_deg(spec["coord"], deg)
                r = np.array([model.moment_arm(p, spec["coord"]) for p in parts])
                r_rows.append(spec["sign"] * float(fmax @ r / fmax.sum()))
                prox, dist = model.point(spec["axis"][0]), model.point(spec["axis"][1])
                center = model.point(spec["center"])
                vec = np.zeros(3)
                k_num = 0.0
                ok = True
                for p, f, ri in zip(parts, fmax, r):
                    c = model.crossing(p, spec["distal"])
                    if c is None:
                        ok = False
                        continue
                    pt, d = c
                    vec += f * d
                    rc = abs((pt - center)[0] * d[1] - (pt - center)[1] * d[0])
                    k_num += f * (abs(ri) / rc if rc > 1e-4 else 1.0)
                b_rows.append(beta_deg(vec, prox, dist) if ok and np.linalg.norm(vec) > 0 else None)
                k_rows.append(k_num / fmax.sum() if ok else None)
            if max(abs(v) for v in r_rows) < MIN_MOMENT_ARM_M:
                continue
            entry["moment_arms"][joint] = {"angle_deg": spec["grid"], "moment_arm_m": [round(v, 4) for v in r_rows]}
            if all(b is not None for b in b_rows):
                entry["line_of_action_deg"][joint] = {"angle_deg": spec["grid"], "beta_deg": [round(b, 1) for b in b_rows]}
            if all(k is not None for k in k_rows):
                entry["transmission"][joint] = {"angle_deg": spec["grid"], "ratio": [round(k, 3) for k in k_rows]}
        out[internal] = entry
    return out


def _lumbar_l5s1_bundles(lumbar: Model) -> dict[str, tuple[list[str], str]]:
    """LFB 모델에서 L5/S1(pelvis/sacrum ↔ lumbar5..torso) 을 직접 가로지르는 요추 근육 다발을 선택한다.

    - erector_spinae: 장늑근(IL_), 최장근(LTpL_, LTpT_), 다열근(MF_) 중 L5/S1 횡단 다발 좌우 합 (96개).
      요방형근(QL_)은 주 작용이 측굴·안정화(시상면 모멘트 암 0.9 cm)여서 제외.
    - rectus_abdominis: 복직근(rect_abd_r, rect_abd_l) 좌우 합 (2개).
      복사근(EO/IO)은 다수가 가상 Abdomen 몸체를 경유하고 주 작용이 회전·측굴이어서 제외.
    """
    lumbar.neutral()
    es, ra = [], []
    ms = lumbar.m.getMuscles()
    for i in range(ms.getSize()):
        mu = ms.get(i)
        mn = mu.getName()
        if lumbar.crossing(mn, LUMBAR_DISTAL_L5S1) is None:
            continue
        path = mu.getGeometryPath().getCurrentPath(lumbar.s)
        bodies = {path.get(k).getParentFrame().findBaseFrame().getName() for k in range(path.getSize())}
        if "Abdomen" in bodies:
            continue
        if mn.startswith(("IL_", "LTpL", "LTpT", "MF_")):
            es.append(mn)
        elif mn.startswith("rect_abd"):
            ra.append(mn)
    return {"erector_spinae": (es, "erectors"), "rectus_abdominis": (ra, "abdominals")}


def derive_lumbar(lumbar_path: Path) -> tuple[dict, Model]:
    """LFB 요추 모델에서 L5/S1 단일 관절 모멘트 암·작용선·전달비를 추출한다."""
    lumbar_c = Model(lumbar_path)
    lumbar_cons = [lumbar_c.m.getConstraintSet().get(i).getName()
                   for i in range(lumbar_c.m.getConstraintSet().getSize())
                   if not lumbar_c.m.getConstraintSet().get(i).getName().startswith("patellofemoral")]
    lumbar_u = Model(lumbar_path, disable_constraints=lumbar_cons)

    muscles = _lumbar_l5s1_bundles(lumbar_c)
    grid = list(range(-20, 61, 10))
    out = {}
    for internal, (parts, group) in muscles.items():
        fmax = np.array([lumbar_c.muscle(p).getMaxIsometricForce() for p in parts])
        r_rows, b_rows, k_rows = [], [], []
        for flex_deg in grid:
            # 전체 요추 굴곡 자세는 결합 제약 ON 으로 맞추고, 단일 L5/S1 모멘트 암은 결합 OFF 모델에서 평가
            lumbar_c.set_deg("L5_S1_Flex_Ext", -LUMBAR_L5S1_FRACTION * flex_deg)
            lumbar_u.copy_coords_from(lumbar_c)
            # L5_S1_Flex_Ext + = 신전 → 내부 L5/S1 + = 신전 (sign = +1.0)
            r = np.array([lumbar_u.moment_arm(p, "L5_S1_Flex_Ext") for p in parts])
            r_rows.append(float(fmax @ r / fmax.sum()))
            center = lumbar_c.point("joint:L5_S1_IVDjnt")
            sh_mid = 0.5 * (lumbar_c.point("joint:acromial_r") + lumbar_c.point("joint:acromial_l"))
            vec = np.zeros(3)
            k_num = 0.0
            for p, f, ri in zip(parts, fmax, r):
                c = lumbar_c.crossing(p, LUMBAR_DISTAL_L5S1)
                if c is None:
                    continue
                pt, d = c
                vec += f * d
                rc = abs((pt - center)[0] * d[1] - (pt - center)[1] * d[0])
                k_num += f * (abs(ri) / rc if rc > 1e-4 else 1.0)
            b_rows.append(beta_deg(vec, center, sh_mid, distal_is_up=True))
            k_rows.append(k_num / fmax.sum())
        out[internal] = {
            "group": group, "bilateral": True, "parts": parts,
            "f_max_parts_n": [round(float(f), 1) for f in fmax],
            "f_max_n": round(float(fmax.sum()), 1),
            "moment_arms": {"l5s1": {"angle_deg": grid, "moment_arm_m": [round(v, 4) for v in r_rows]}},
            "line_of_action_deg": {"l5s1": {"angle_deg": grid, "beta_deg": [round(b, 1) for b in b_rows]}},
            "transmission": {"l5s1": {"angle_deg": grid, "ratio": [round(k, 3) for k in k_rows]}},
        }
    return out, lumbar_c


def derive_shoulder(shoulder_path: Path) -> tuple[dict, Model]:
    """MoBL-ARMS 상지 모델에서 어깨(시상면 굴곡 + 90° 수평내전) 및 팔꿈치 파라미터를 추출한다."""
    mobl_c = Model(shoulder_path)
    mobl_hadd = Model(shoulder_path, disable_constraints=["shoulder1_r2_con"])

    grid_sh = list(range(0, 151, 10))
    grid_hadd = list(range(0, 91, 10))
    grid_el = list(range(0, 131, 10))

    out = {}
    for internal, (parts, group) in SHOULDER_MUSCLES.items():
        fmax = np.array([mobl_c.muscle(p).getMaxIsometricForce() for p in parts])
        entry = {
            "group": group, "bilateral": False, "parts": parts,
            "f_max_parts_n": [round(float(f), 1) for f in fmax],
            "f_max_n": round(float(fmax.sum()), 1),
            "moment_arms": {}, "line_of_action_deg": {}, "transmission": {},
        }

        # 1) 어깨 시상면 굴곡 (elv_angle = 90°, 견갑 리듬 결합 자세).
        #    모멘트 암 = GH 를 가로지르는 경로 구간의 내외측축(z) 기하 모멘트 암.
        #    (computeMomentArm(shoulder_elv) 는 MoBL 의 shoulder1_r2_con 이 거상에 축회전을 결합시켜
        #     대흉근·광배근처럼 강한 내회전근에서 회전 모멘트 암이 섞인다 → 2D 내외측축 모멘트와 다름. 2026-11-29 수정)
        r_rows, b_rows, k_rows = [], [], []
        for deg in grid_sh:
            mobl_c.neutral()
            mobl_c.m.getCoordinateSet().get("elv_angle").setValue(mobl_c.s, math.radians(90.0), False)
            mobl_c.m.getCoordinateSet().get("shoulder_elv").setValue(mobl_c.s, math.radians(deg), True)
            mobl_c.m.realizePosition(mobl_c.s)
            r = gh_z_moment_arms(mobl_c, parts)
            r_rows.append(float(fmax @ r / fmax.sum()))
            prox, dist = mobl_c.point("joint:shoulder0"), mobl_c.point("joint:elbow")
            vec, ok = np.zeros(3), False
            for p, f in zip(parts, fmax):
                c = mobl_c.crossing(p, SHOULDER_DISTAL_GH)
                if c is None:
                    continue
                ok = True
                vec += f * c[1]
            b_rows.append(beta_deg(vec, prox, dist) if ok and np.linalg.norm(vec) > 0 else None)
            k_rows.append(1.0)          # 기하 모멘트 암을 쓰므로 자유물체도와 정확히 일치
        if max(abs(v) for v in r_rows) >= MIN_MOMENT_ARM_M:
            entry["moment_arms"]["shoulder"] = {"angle_deg": grid_sh, "moment_arm_m": [round(v, 4) for v in r_rows]}
            if all(b is not None for b in b_rows):
                entry["line_of_action_deg"]["shoulder"] = {"angle_deg": grid_sh, "beta_deg": [round(b, 1) for b in b_rows]}
            if all(k is not None for k in k_rows):
                entry["transmission"]["shoulder"] = {"angle_deg": grid_sh, "ratio": [round(k, 3) for k in k_rows]}

        # 2) 어깨 90° 수평내전 (shoulder_elv = 90°, elv_angle = 0°~90°, shoulder1_r2_con OFF → 순수 수평내전 +)
        rh_rows = []
        for ea in grid_hadd:
            mobl_c.neutral()
            mobl_c.m.getCoordinateSet().get("elv_angle").setValue(mobl_c.s, math.radians(ea), False)
            mobl_c.m.getCoordinateSet().get("shoulder_elv").setValue(mobl_c.s, math.radians(90.0), True)
            mobl_c.m.realizePosition(mobl_c.s)
            mobl_hadd.copy_coords_from(mobl_c)
            r = np.array([mobl_hadd.moment_arm(p, "elv_angle") for p in parts])
            rh_rows.append(float(fmax @ r / fmax.sum()))
        if max(abs(v) for v in rh_rows) >= MIN_MOMENT_ARM_M:
            entry["moment_arms"]["shoulder_hadd"] = {"angle_deg": grid_hadd, "moment_arm_m": [round(v, 4) for v in rh_rows]}

        # 3) 팔꿈치 (elbow_flexion + = 굴곡 → 내부 팔꿈치 + = 신전, sign = -1.0)
        re_rows, be_rows, ke_rows = [], [], []
        for deg in grid_el:
            mobl_c.set_deg("elbow_flexion", deg)
            r = np.array([mobl_c.moment_arm(p, "elbow_flexion") for p in parts])
            re_rows.append(-float(fmax @ r / fmax.sum()))
            prox, dist = mobl_c.point("joint:elbow"), mobl_c.point("joint:radiocarpal")
            vec, k_num, ok = np.zeros(3), 0.0, True
            for p, f, ri in zip(parts, fmax, r):
                c = mobl_c.crossing(p, SHOULDER_DISTAL_ELBOW)
                if c is None:
                    ok = False
                    continue
                pt, d = c
                vec += f * d
                rc = abs((pt - prox)[0] * d[1] - (pt - prox)[1] * d[0])
                k_num += f * (abs(ri) / rc if rc > 1e-4 else 1.0)
            be_rows.append(beta_deg(vec, prox, dist) if ok and np.linalg.norm(vec) > 0 else None)
            ke_rows.append(k_num / fmax.sum() if ok else None)
        if max(abs(v) for v in re_rows) >= MIN_MOMENT_ARM_M:
            entry["moment_arms"]["elbow"] = {"angle_deg": grid_el, "moment_arm_m": [round(v, 4) for v in re_rows]}
            if all(b is not None for b in be_rows):
                entry["line_of_action_deg"]["elbow"] = {"angle_deg": grid_el, "beta_deg": [round(b, 1) for b in be_rows]}
            if all(k is not None for k in ke_rows):
                entry["transmission"]["elbow"] = {"angle_deg": grid_el, "ratio": [round(k, 3) for k in ke_rows]}

        # 4) 벤치프레스용: 팔꿈치 벌림(flare) f 와 측면 영상의 어깨 굴곡 투영각 φ 로 만든 실제 3D 팔 자세에서
        #    근육이 만드는 내외측축(z, + = 굴곡) 모멘트 암. 2D 역동역학의 어깨 모멘트가 바로 이 축 성분이다.
        ft, ht = shoulder_flare_table(mobl_c, parts, fmax)
        if ft is not None:
            entry["shoulder_flare_table"] = ft
        if ht is not None:
            entry["shoulder_hadd_flare_table"] = ht

        out[internal] = entry
    return out, mobl_c


FLARE_GRID_DEG = [0, 15, 30, 45, 60, 75, 85]
FLARE_PHI_GRID_DEG = list(range(-30, 121, 10))


def flare_pose_deg(phi_deg: float, flare_deg: float) -> tuple[float, float]:
    """측면 투영 굴곡각 φ, 벌림 f → MoBL (elv_angle, shoulder_elv).

    상완 단위벡터(흉곽 프레임 x 전방, y 위, z 오른쪽):  u = cos f·(sin φ, −cos φ, 0) + sin f·(0, 0, 1)
    → 시상면 투영 각이 정확히 φ, 시상면에서 벗어난 각이 f.
    shoulder_elv = ∠(u, −y),  elv_angle = atan2(u_x, u_z)  (MoBL: 0° = 외전면, 90° = 시상 굴곡면).
    """
    p, f = math.radians(phi_deg), math.radians(flare_deg)
    ux, uy, uz = math.cos(f) * math.sin(p), -math.cos(f) * math.cos(p), math.sin(f)
    elv = math.degrees(math.atan2(ux, uz)) if (abs(ux) + abs(uz)) > 1e-9 else 90.0
    return elv, math.degrees(math.acos(max(-1.0, min(1.0, -uy))))


def gh_moment_arm_vectors(mobl: Model, parts: list[str]) -> np.ndarray:
    """현재 자세에서 각 다발이 GH 중심에 만드는 기하 모멘트 암 벡터 (P, 3) [m] (ground: x 전방, y 위, z 오른쪽).
    z 성분 + = 굴곡, y 성분 + = 수평내전(오른팔). GH 를 가로지르지 않는 다발(삼두 외측·내측두 등)은 0."""
    c = mobl.point("joint:shoulder0")
    out = []
    for p in parts:
        cr = mobl.crossing(p, SHOULDER_DISTAL_GH)
        out.append(np.zeros(3) if cr is None else np.cross(cr[0] - c, cr[1]))
    return np.array(out)


def gh_z_moment_arms(mobl: Model, parts: list[str]) -> np.ndarray:
    return gh_moment_arm_vectors(mobl, parts)[:, 2]


def shoulder_flare_table(mobl: Model, parts: list[str], fmax: np.ndarray) -> tuple[dict | None, dict | None]:
    """(굴곡 z 테이블, 수평내전 y 테이블). 벤치 자세(몸통 수평)에서 바 하중은 몸의 전후 방향이므로
    어깨 모멘트는 z(측면 영상에서 보이는 굴곡)와 y(그립 폭 때문에 생기는 수평내전) 두 성분만 생긴다."""
    rows_z, rows_y = [], []
    for f in FLARE_GRID_DEG:
        rz, ry = [], []
        for phi in FLARE_PHI_GRID_DEG:
            elv, se = flare_pose_deg(phi, f)
            mobl.neutral()
            cs = mobl.m.getCoordinateSet()
            cs.get("elv_angle").setValue(mobl.s, math.radians(elv), False)
            cs.get("shoulder_elv").setValue(mobl.s, math.radians(se), True)
            mobl.m.realizePosition(mobl.s)
            v = fmax @ gh_moment_arm_vectors(mobl, parts) / float(fmax.sum())
            rz.append(round(float(v[2]), 4))
            ry.append(round(float(v[1]), 4))
        rows_z.append(rz)
        rows_y.append(ry)
    src = ("MOBL_ARMS_41.osim: (φ, f) → (elv_angle, shoulder_elv) 견갑 리듬 결합 자세에서 GH 를 가로지르는 경로 구간의 "
           "{axis} 기하 모멘트 암, Fmax 가중 평균 (tools/derive_anatomy_from_osim.py flare_pose_deg)")

    def pack(rows: list, axis: str) -> dict | None:
        if max(abs(v) for r in rows for v in r) < MIN_MOMENT_ARM_M:
            return None
        return {"flare_deg": FLARE_GRID_DEG, "angle_deg": FLARE_PHI_GRID_DEG, "moment_arm_m": rows,
                "source": src.format(axis=axis), "status": "model"}

    return pack(rows_z, "내외측축(z, + = 굴곡)"), pack(rows_y, "상하축(y, + = 수평내전)")


def coordinate_sign_checks(lower: Model, lumbar: Model, shoulder: Model) -> dict[str, bool]:
    """opensim_maps.json 과 새 모델 좌표의 부호 가정(+ = 굴곡/배측굴곡/신전/수평내전)을 기하로 확인."""
    def moved(model: Model, coord: str, deg: float, moving: str, ref: str) -> np.ndarray:
        model.set_deg(coord, 0.0)
        a = model.point(moving) - model.point(ref)
        model.set_deg(coord, deg)
        b = model.point(moving) - model.point(ref)
        model.neutral()
        return b - a

    checks = {}
    # 하지(LaiUhlrich2022)
    checks["hip_flexion_r + = 굴곡"] = moved(lower, "hip_flexion_r", 30, "joint:walker_knee_r", "joint:hip_r")[0] > 0
    checks["knee_angle_r + = 굴곡"] = moved(lower, "knee_angle_r", 30, "joint:ankle_r", "joint:walker_knee_r")[0] < 0
    checks["ankle_angle_r + = 배측굴곡"] = moved(lower, "ankle_angle_r", 20, "joint:mtp_r", "joint:ankle_r")[1] > 0
    checks["lumbar_extension + = 신전"] = moved(lower, "lumbar_extension", 20, "joint:acromial_r", "joint:back")[0] < 0
    checks["arm_flex_r + = 굴곡"] = moved(lower, "arm_flex_r", 30, "joint:elbow_r", "joint:acromial_r")[0] > 0
    checks["elbow_flex_r + = 굴곡"] = moved(lower, "elbow_flex_r", 60, "joint:radius_hand_r", "joint:elbow_r")[0] > 0

    # 요추(LFB / Pose2Sim): L5_S1_Flex_Ext 음수 → 어깨가 앞(+x)으로 = 굴곡, 양수 = 신전
    lumbar.set_deg("L5_S1_Flex_Ext", 0.0)
    sh0 = 0.5 * (lumbar.point("joint:acromial_r") + lumbar.point("joint:acromial_l")) - lumbar.point("joint:L5_S1_IVDjnt")
    lumbar.set_deg("L5_S1_Flex_Ext", -5.0)
    sh_flex = 0.5 * (lumbar.point("joint:acromial_r") + lumbar.point("joint:acromial_l")) - lumbar.point("joint:L5_S1_IVDjnt")
    lumbar.neutral()
    checks["LFB L5_S1_Flex_Ext + = 신전"] = (sh_flex - sh0)[0] > 0

    # 어깨(MoBL-ARMS): elv_angle=90° 에서 shoulder_elv + → 팔꿈치가 앞(+x)으로 = 시상면 굴곡
    shoulder.neutral()
    shoulder.m.getCoordinateSet().get("elv_angle").setValue(shoulder.s, math.radians(90.0), False)
    shoulder.m.getCoordinateSet().get("shoulder_elv").setValue(shoulder.s, 0.0, True)
    shoulder.m.realizePosition(shoulder.s)
    el0 = shoulder.point("joint:elbow") - shoulder.point("joint:shoulder0")
    shoulder.m.getCoordinateSet().get("shoulder_elv").setValue(shoulder.s, math.radians(45.0), True)
    shoulder.m.realizePosition(shoulder.s)
    el45 = shoulder.point("joint:elbow") - shoulder.point("joint:shoulder0")
    checks["MoBL shoulder_elv + (elv_angle=90°) = 굴곡"] = (el45 - el0)[0] > 0

    # 어깨 수평내전: shoulder_elv=90° 에서 elv_angle 0°→60° → 팔꿈치가 앞(+x)·내측(-z)으로
    shoulder.neutral()
    shoulder.m.getCoordinateSet().get("elv_angle").setValue(shoulder.s, 0.0, False)
    shoulder.m.getCoordinateSet().get("shoulder_elv").setValue(shoulder.s, math.radians(90.0), True)
    shoulder.m.realizePosition(shoulder.s)
    ha0 = shoulder.point("joint:elbow") - shoulder.point("joint:shoulder0")
    shoulder.m.getCoordinateSet().get("elv_angle").setValue(shoulder.s, math.radians(60.0), True)
    shoulder.m.realizePosition(shoulder.s)
    ha60 = shoulder.point("joint:elbow") - shoulder.point("joint:shoulder0")
    checks["MoBL elv_angle + (shoulder_elv=90°) = 수평내전"] = ((ha60 - ha0)[0] > 0) and ((ha60 - ha0)[2] < 0)

    # 팔꿈치(MoBL-ARMS)
    checks["MoBL elbow_flexion + = 굴곡"] = moved(shoulder, "elbow_flexion", 60, "joint:radiocarpal", "joint:elbow")[0] > 0
    return {k: bool(v) for k, v in checks.items()}


def child_frame_axes(lower: Model) -> dict[str, list[list[float]]]:
    """JointReaction 해석용: 중립 자세에서 자식 분절 프레임 축(x, y)의 ground 방향."""
    lower.neutral()
    out = {}
    for body in ("femur_r", "tibia_r", "talus_r", "torso"):
        R = lower.m.getBodySet().get(body).getTransformInGround(lower.s).R()
        out[body] = [[round(R.get(i, j), 3) for i in range(3)] for j in range(2)]   # [x축, y축]
    return out


def _pcsa_source_str(ref: str, d: dict) -> str:
    parts, fparts = d["parts"], d["f_max_parts_n"]
    if len(parts) <= 6:
        detail = " + ".join(f"{p} {f:g}" for p, f in zip(parts, fparts))
    else:
        # 요추 다발(96개 등)은 접두사별 합으로 요약
        by_pref: dict[str, list[float]] = {}
        for p, f in zip(parts, fparts):
            pref = "IL" if p.startswith("IL_") else ("LTpL" if p.startswith("LTpL") else ("LTpT" if p.startswith("LTpT") else ("MF" if p.startswith("MF_") else p)))
            by_pref.setdefault(pref, []).append(f)
        detail = " + ".join(f"{k}({len(v)}다발) {sum(v):.1f}" for k, v in by_pref.items())
    return f"{ref}: {detail} = {d['f_max_n']:g} N ÷ {SPECIFIC_TENSION:g} N/cm² (등가 PCSA)"


def _ma_source(ref: str, kind: str, joint: str) -> str:
    if kind == "lumbar":
        return f"{ref}: 결합 자세에서 요추 결합 제약 해제 후 L5_S1_Flex_Ext 단일 관절 computeMomentArm (Fmax 가중 평균, 기하 모멘트 암과 일치)"
    if kind == "shoulder" and joint == "shoulder":
        return f"{ref}: elv_angle=90° 견갑 결합 자세에서 견갑 제약 해제 후 순수 GH computeMomentArm(shoulder_elv), Fmax 가중 평균"
    if kind == "shoulder" and joint == "shoulder_hadd":
        return f"{ref}: shoulder_elv=90°, elv_angle=0°~90° 에서 shoulder1_r2_con 해제 후 순수 수평내전 computeMomentArm(elv_angle), Fmax 가중 평균"
    return f"{ref} computeMomentArm, Fmax 가중 평균, 다른 관절 0°"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=str(ROOT / "models" / "osim"))
    ap.add_argument("--out", default=str(ROOT / "data" / "anatomy_params.json"))
    ap.add_argument("--check", action="store_true", help="파일을 쓰지 않고 결과만 출력")
    a = ap.parse_args()

    mdir = Path(a.models)
    lower = Model(mdir / LOWER_FILE)
    lower_d = derive(lower, LOWER_MUSCLES, LOWER_JOINTS)
    lumbar_d, lumbar_m = derive_lumbar(mdir / LUMBAR_FILE)
    shoulder_d, shoulder_m = derive_shoulder(mdir / SHOULDER_FILE)

    derived = {**lower_d, **lumbar_d, **shoulder_d}
    signs = coordinate_sign_checks(lower, lumbar_m, shoulder_m)
    axes = child_frame_axes(lower)

    report = {"derived": derived, "coordinate_sign_checks": signs, "child_frame_axes_xy_in_ground": axes}
    if a.check:
        print(json.dumps(report, ensure_ascii=False, indent=1))
        return

    out_path = Path(a.out)
    data = json.loads(out_path.read_text(encoding="utf-8"))
    ref_map = {
        "lower": "LaiUhlrich2022.osim (OpenCap 기본 모델, Rajagopal 2016 계열)",
        "lumbar": "Model_Pose2Sim_muscles_flex.osim (Beaucage-Gauvreau et al. 2019 LFB 기반, Pose2Sim BSD-3-Clause)",
        "shoulder": "MOBL_ARMS_41.osim (Saul et al. 2015 MoBL-ARMS OpenSim 4.1, CEINMS-RT Apache-2.0)",
    }
    kind_of = {
        **{k: "lower" for k in lower_d},
        **{k: "lumbar" for k in lumbar_d},
        **{k: "shoulder" for k in shoulder_d},
    }
    notes_override = {
        "vasti": "슬개건 구간까지 근육 경로에 포함된 모델: 작용선은 슬개건이 경골을 당기는 방향.",
        "erector_spinae": "L5/S1 횡단 다발 96개(장늑근 IL 24 + 최장근 LTpL 10·LTpT 24 + 다열근 MF 38) 좌우 합. 요방형근(QL, 시상면 모멘트 암 0.9 cm)은 측굴·안정화 주작용이라 제외. 기존 비장력 100 N/cm² 덮어쓰기를 제거하고 60 N/cm² 등가 PCSA 로 통일.",
        "rectus_abdominis": "복직근(rect_abd_r/l) 좌우 합. 복사근(EO/IO)은 다수가 가상 Abdomen 몸체를 경유하고 주작용이 회전·측굴이어서 제외.",
        "pectoralis_major_clavicular": "대흉근 쇄골두(PECM1). 시상면 굴곡 주동. 흉골·늑골두와 시상면 작용 부호가 달라 분리(합치면 Fmax 가중 평균이 상쇄됨).",
        "pectoralis_major_sternal": "대흉근 흉골두+늑골두(PECM2+PECM3). 30° 이상 시상면 굴곡에서는 신전(−), 90° 수평내전(shoulder_hadd)에서는 강한 +. 벤치프레스의 팔꿈치 벌림 투영에서 주로 쓰임.",
        "triceps": "arm26.osim 대신 MOBL_ARMS_41.osim 으로 상지 근육을 단일 모델로 통일(이두 장두의 비물리적 어깨 음수 모멘트 암 해소 및 OHP 팔꿈치 reserve 36%→0.3% 개선).",
        "biceps": "arm26.osim 대신 MOBL_ARMS_41.osim 으로 통일(어깨 굴곡 0°~120° 전 구간 양수 모멘트 암 유지).",
        "brachialis": "arm26.osim 대신 MOBL_ARMS_41.osim 으로 상지 모델 일관성 유지.",
    }

    for name, d in derived.items():
        kind = kind_of[name]
        ref = ref_map[kind]
        old = data["muscles"].get(name, {})
        entry = {
            "group": d["group"],
            "bilateral": bool(d.get("bilateral", False)),
            "pcsa_cm2": round(d["f_max_n"] / SPECIFIC_TENSION, 2),
            "f_max_n": d["f_max_n"],
            "pcsa_source": _pcsa_source_str(ref, d),
            "pcsa_status": "model",
            "moment_arms": {
                j: {**t, "source": _ma_source(ref, kind, j), "status": "model"}
                for j, t in d["moment_arms"].items()
            },
            "line_of_action_deg": {
                j: {**t, "source": f"{ref} 경로점: 관절을 가로지르는 구간의 방향 (시상면 투영)", "status": "model"}
                for j, t in d["line_of_action_deg"].items()
            },
            "transmission": {
                j: {
                    "angle_deg": t["angle_deg"],
                    "ratio": [round(min(max(k, TRANSMISSION_CLIP[0]), TRANSMISSION_CLIP[1]), 3) for k in t["ratio"]],
                    "source": f"{ref}: |computeMomentArm| / |가로지르는 구간의 관절 중심 모멘트 암|, "
                              f"{TRANSMISSION_CLIP[0]}~{TRANSMISSION_CLIP[1]} 로 제한",
                    "status": "model",
                }
                for j, t in d["transmission"].items()
            },
        }
        for key in ("shoulder_flare_table", "shoulder_hadd_flare_table"):
            if key in d:
                entry[key] = d[key]
        if name in notes_override:
            entry["notes"] = notes_override[name]
        elif "notes" in old:
            entry["notes"] = old["notes"]
        data["muscles"][name] = entry
    for name in REMOVED_MUSCLES:            # 분리·대체된 예전 근육 키
        data["muscles"].pop(name, None)

    data["_doc"][-1] = (
        "status: model = OpenSim 모델(tools/derive_anatomy_from_osim.py)에서 계산한 값(개인차 미반영), "
        "verified = 원문 대조 완료, partial = 범위 일치, unverified = 문헌 경향 기반 초기 근사(원문 미대조)."
    )
    data["_derived_from_osim"] = {
        "models": {
            LOWER_FILE: "https://github.com/opencap-org/opencap-core/blob/main/opensimPipeline/Models/LaiUhlrich2022.osim",
            LUMBAR_FILE: "https://github.com/perfanalytics/pose2sim/blob/main/Pose2Sim/OpenSim_Setup/Model_Pose2Sim_muscles_flex.osim",
            SHOULDER_FILE: "https://github.com/CEINMS-RT/UpperLimbModel/blob/main/MOBL_ARMS_41.osim",
        },
        "tool": "tools/derive_anatomy_from_osim.py",
        "specific_tension_n_per_cm2": SPECIFIC_TENSION,
        "coordinate_sign_checks": signs,
    }
    out_path.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"갱신: {out_path}")
    for name, d in derived.items():
        print(f"  {name:22s} Fmax {d['f_max_n']:7.1f} N  관절 {list(d['moment_arms'])}")
    print("좌표 부호 확인:", signs)


if __name__ == "__main__":
    main()
