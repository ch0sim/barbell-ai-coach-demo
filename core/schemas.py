"""공통 데이터 스키마 (DESIGN.md §4).

Mode A(2D 영상)와 Mode B(OpenCap/OpenSim 3D) 모두 `MotionSequence` 로 정규화되고,
물리 엔진은 `BiomechanicsResult` 를 돌려준다. 시계열은 numpy 배열로 보관하고
JSON 직렬화 때 list 로 바뀐다. 단위는 필드 이름 접미사로 표시한다.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, PlainSerializer, model_validator


def _to_list(a: Any) -> Any:
    if isinstance(a, np.ndarray):
        return np.where(np.isfinite(a), a, None).tolist() if a.dtype.kind == "f" else a.tolist()
    return a


Array = Annotated[np.ndarray, PlainSerializer(_to_list, return_type=Any)]


class _Model(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")


# --------------------------------------------------------------------------- enums
class AnalysisMode(StrEnum):
    VIDEO_2D = "video_2d"
    OPENSIM_3D = "opensim_3d"


class ExerciseId(StrEnum):
    SQUAT = "squat"
    DEADLIFT = "deadlift"
    BENCH = "bench"
    OHP = "ohp"
    ROW = "row"


class AccuracyTier(StrEnum):
    A = "A"  # 3D + OpenSim ID/JR/SO 결과 파일 사용
    B = "B"  # 3D 운동학 + 내장 역동역학
    C = "C"  # 2D 정측면 양호
    D = "D"  # 2D 촬영 조건 미흡 (참고용)


ACCURACY_TIER_LABEL = {
    AccuracyTier.A: "3D + OpenSim 역학/근력 결과 파일",
    AccuracyTier.B: "3D 운동학 + 내장 역동역학",
    AccuracyTier.C: "2D 정측면 양호",
    AccuracyTier.D: "2D 촬영 조건 미흡 (참고용)",
}

Role = Literal["target", "synergist", "compensator", "antagonist", "other"]
JointName = Literal["ankle", "knee", "hip", "l5s1", "shoulder", "elbow"]


# --------------------------------------------------------------------------- inputs
class SubjectInfo(_Model):
    height_m: float = Field(gt=0.5, lt=2.6)
    body_mass_kg: float = Field(gt=20, lt=300)
    sex: Literal["unspecified", "male", "female"] = "unspecified"


class LoadInfo(_Model):
    external_mass_kg: float = Field(ge=0, lt=600)
    implement: Literal["barbell"] = "barbell"
    bar_position: Literal["high_bar", "low_bar", "hands"] = "hands"
    plate_diameter_m: float = Field(default=0.45, gt=0.1, lt=0.6)


class CaptureQuality(_Model):
    side_view_score: float | None = None
    yaw_deviation_deg: float | None = None
    calibration_method: Literal["plate", "height", "plate+height", "trc_units", "synthetic"] = "height"
    calibration_confidence: float = Field(default=1.0, ge=0, le=1)
    scale_m_per_px: float | None = None
    segment_length_cv: dict[str, float] = Field(default_factory=dict)
    mean_keypoint_confidence: float = 1.0
    fps: float = 30.0
    warnings: list[str] = Field(default_factory=list)
    accuracy_tier: AccuracyTier = AccuracyTier.C


class PrecomputedKinetics(_Model):
    """OpenSim 에서 이미 계산된 결과 (Mode B, 등급 A)."""

    joint_moments_nm: dict[str, Array] = Field(default_factory=dict)      # 내부 관절 이름 → 해부학 부호
    joint_reactions_n: dict[str, Array] = Field(default_factory=dict)     # 내부 관절 이름 → (N,3) 원위 분절 프레임
    muscle_forces_n: dict[str, Array] = Field(default_factory=dict)       # 내부 근육 이름 → (N,)
    muscle_activations: dict[str, Array] = Field(default_factory=dict)
    includes_external_load: bool = False


class MotionSequence(_Model):
    mode: AnalysisMode
    exercise: ExerciseId
    subject: SubjectInfo
    load: LoadInfo
    time_s: Array
    landmarks_m: dict[str, Array]                 # 내부 표준 이름 → (N,3) [m], 2D면 z=0
    landmark_conf: dict[str, Array] = Field(default_factory=dict)
    bar_position_m: Array                          # (N,3)
    joint_angles_deg: dict[str, Array] | None = None
    precomputed: PrecomputedKinetics | None = None
    quality: CaptureQuality = Field(default_factory=CaptureQuality)
    source_meta: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check_shapes(self) -> "MotionSequence":
        n = len(self.time_s)
        if n < 2:
            raise ValueError("time_s 는 2개 이상의 샘플이 필요합니다")
        dt = np.diff(self.time_s)
        if np.any(dt <= 0):
            raise ValueError("time_s 는 단조 증가해야 합니다")
        if np.ptp(dt) > 1e-3 * float(np.mean(dt)):
            raise ValueError("time_s 는 등간격이어야 합니다 (리샘플 후 전달)")
        for k, v in self.landmarks_m.items():
            if v.shape != (n, 3):
                raise ValueError(f"landmarks_m[{k}] shape {v.shape} != ({n},3)")
        if self.bar_position_m.shape != (n, 3):
            raise ValueError("bar_position_m shape 불일치")
        return self

    @property
    def n_frames(self) -> int:
        return len(self.time_s)

    @property
    def dt(self) -> float:
        return float(self.time_s[1] - self.time_s[0])


# --------------------------------------------------------------------------- outputs
class Phase(_Model):
    name: Literal["eccentric", "bottom", "concentric", "lockout"]
    start_idx: int
    end_idx: int


class RepSegment(_Model):
    index: int
    start_idx: int
    bottom_idx: int
    end_idx: int
    phases: list[Phase] = Field(default_factory=list)


class PeakValue(_Model):
    value: float
    time_s: float
    rep_index: int | None = None


class JointKinetics(_Model):
    joint: JointName
    side: Literal["R", "L", "bilateral", "per_limb"]
    angle_deg: Array
    net_moment_nm: Array             # 해부학 부호 (DESIGN §3.4)
    net_axial_n: Array               # 순수 관절간력 압축(+) — 근력 미포함
    net_shear_n: Array               # 순수 관절간력 전방 전단(+)
    contact_compression_n: Array     # 근력 포함 접촉 압축 추정
    contact_shear_n: Array           # 근력 포함 접촉 전단 추정
    joint_power_w: Array
    moment_label: str = ""
    shear_label: str = ""
    peaks: dict[str, PeakValue] = Field(default_factory=dict)


class MuscleLoad(_Model):
    muscle: str
    group: str
    role: Role
    force_n: Array
    activation: Array
    stress_kpa: Array
    pcsa_cm2: float
    f_max_n: float
    peak_force_n: float
    peak_stress_kpa: float
    work_positive_j: float
    work_negative_j: float
    torque_impulse_nms: float
    source: Literal["solver", "opensim"] = "solver"
    per_rep: list[dict[str, float]] = Field(default_factory=list)


class TargetDistribution(_Model):
    method: Literal["torque_impulse", "mechanical_work"]
    scope: Literal["rep", "set"]
    rep_index: int | None = None
    defined: bool = True             # 기계적 일이 0 이면 False (정지 자세)
    by_group_pct: dict[str, float] = Field(default_factory=dict)
    by_role_pct: dict[str, float] = Field(default_factory=dict)


class EngineeringReport(_Model):
    metrics: dict[str, Any] = Field(default_factory=dict)
    findings: list[str] = Field(default_factory=list)
    sensitivity: dict[str, Any] = Field(default_factory=dict)
    llm_text: str | None = None


class BiomechanicsResult(_Model):
    schema_version: str = "1.0"
    model_version: str = "0.1.0"
    inputs: dict[str, Any] = Field(default_factory=dict)
    quality: CaptureQuality
    time_s: Array
    reps: list[RepSegment] = Field(default_factory=list)
    joints: list[JointKinetics] = Field(default_factory=list)
    muscles: list[MuscleLoad] = Field(default_factory=list)
    distributions: list[TargetDistribution] = Field(default_factory=list)
    reserve_usage: dict[str, float] = Field(default_factory=dict)
    estimated_grf_n: Array | None = None
    estimated_cop_x_m: Array | None = None
    report: EngineeringReport = Field(default_factory=EngineeringReport)
    assumptions: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    uncertainty: dict[str, Any] | None = None

    def joint(self, name: str, side: str | None = None) -> JointKinetics:
        """side 를 안 주면 첫 번째(3D 에서는 오른쪽) 결과."""
        for j in self.joints:
            if j.joint == name and (side is None or j.side == side):
                return j
        raise KeyError((name, side))

    def muscle(self, name: str) -> MuscleLoad:
        for m in self.muscles:
            if m.muscle == name:
                return m
        raise KeyError(name)

    def distribution(self, method: str = "torque_impulse", scope: str = "set", rep_index: int | None = None) -> TargetDistribution:
        for d in self.distributions:
            if d.method == method and d.scope == scope and d.rep_index == rep_index:
                return d
        raise KeyError((method, scope, rep_index))
