"""관절 정의와 운동별 분절 체인 (DESIGN §3.4, §3.5, §6.2).

체인은 '자유단(바벨) → 기저(지면)' 순서다. 각 관절 J 에서 자유단 쪽에 있는 몸체 집합을
잘라서(free body) 뉴턴-오일러 방정식으로 관절력·관절 모멘트를 구한다.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# 해부학 관절각 정의에 쓰는 분절 (근위 끝점, 원위 끝점) — kinematics.py 와 공유
SEGMENT_ENDPOINTS: dict[str, tuple[str, str]] = {
    "foot": ("heel", "toe"),
    "shank": ("knee", "ankle"),
    "thigh": ("hip", "knee"),
    "pelvis": ("hip", "l5s1"),
    "trunk": ("l5s1", "shoulder"),
    "trunk_line": ("hip", "shoulder"),
    "upper_arm": ("shoulder", "elbow"),
    "forearm": ("elbow", "wrist"),
}


@dataclass(frozen=True)
class JointSpec:
    name: str                      # ankle / knee / hip / l5s1 / shoulder / elbow
    center: str                    # 관절 중심 랜드마크
    proximal_segment: str          # 해부학적 근위 분절 (SEGMENT_ENDPOINTS 키)
    distal_segment: str            # 해부학적 원위 분절
    axis: tuple[str, str]          # û: 관절 → 원위 분절 안쪽 (from, to)
    inf_sign: int                  # ê_inf = inf_sign · û   (원위 분절의 상→하 방향)
    sigma: int                     # 해부학 부호 = sigma · M_z(원위 분절이 받는 모멘트)
    angle_to_moment_sign: int      # 해부학 + 모멘트 방향의 각속도 = s · d(해부학 관절각)/dt
    lumped_bilateral: bool         # 2D 좌우 합산 모델에서 한쪽 값 = 합산 / 2
    moment_label: str
    shear_label: str


JOINTS: dict[str, JointSpec] = {
    "ankle": JointSpec("ankle", "ankle", "shank", "foot", ("knee", "ankle"), +1, -1, -1, True,
                       "족저굴곡(+)/배측굴곡(-) 모멘트", "경골 전방(+)/후방(-) 전단"),
    "knee": JointSpec("knee", "knee", "thigh", "shank", ("knee", "ankle"), +1, +1, -1, True,
                      "신전(+)/굴곡(-) 모멘트", "경골 전방(+)/후방(-) 전단"),
    "hip": JointSpec("hip", "hip", "pelvis", "thigh", ("hip", "knee"), +1, -1, -1, True,
                     "신전(+)/굴곡(-) 모멘트", "대퇴 전방(+)/후방(-) 전단"),
    "l5s1": JointSpec("l5s1", "l5s1", "pelvis", "trunk", ("l5s1", "shoulder"), -1, +1, -1, False,
                      "신전(+)/굴곡(-) 모멘트", "L5 전방(+)/후방(-) 전단"),
    "shoulder": JointSpec("shoulder", "shoulder", "trunk", "upper_arm", ("shoulder", "elbow"), +1, +1, +1, True,
                          "굴곡(+)/신전(-) 모멘트", "상완 전방(+)/후방(-) 전단"),
    "elbow": JointSpec("elbow", "elbow", "upper_arm", "forearm", ("elbow", "wrist"), +1, -1, -1, True,
                       "신전(+)/굴곡(-) 모멘트", "전완 전방(+)/후방(-) 전단"),
}

# 2D 좌우 합산 모델에서 질량을 2배로 잡는 몸체
BILATERAL_BODIES = {"foot", "shank", "thigh", "upper_arm", "forearm", "hand"}


@dataclass(frozen=True)
class ChainStep:
    joint: str                     # 잘라서 풀 관절
    add_bodies: tuple[str, ...]    # 이 관절을 풀기 직전에 자유단 쪽 집합에 추가할 몸체
    free_side_is_distal: bool      # 자유단 쪽이 해부학적 원위 분절인가


@dataclass(frozen=True)
class Chain:
    steps: tuple[ChainStep, ...]
    ground_bodies: tuple[str, ...] = ()       # 마지막에 추가해 지면반력을 추정할 몸체 (없으면 지면 추정 안 함)
    supported: bool = False                    # 벤치처럼 체인 끝이 지면이 아닌 지지대인 경우
    extra: dict = field(default_factory=dict)

    @property
    def joints(self) -> list[str]:
        return [s.joint for s in self.steps]


_UPPER_BODY = ("thorax_abdomen", "head_neck")
_ARMS = ("hand", "forearm", "upper_arm")

LOWER_CHAIN_FROM_TRUNK = (
    ChainStep("hip", ("pelvis",), False),
    ChainStep("knee", ("thigh",), False),
    ChainStep("ankle", ("shank",), False),
)

CHAINS: dict[str, Chain] = {
    # 바벨이 등에: 팔은 몸통·바벨 사이 닫힌 고리 → 상체 몸체로 합쳐서 L5/S1 위 자유물체에 포함
    "squat": Chain(
        steps=(ChainStep("l5s1", ("bar",) + _UPPER_BODY + _ARMS, True),) + LOWER_CHAIN_FROM_TRUNK,
        ground_bodies=("foot",),
    ),
    "deadlift": Chain(
        steps=(
            ChainStep("elbow", ("bar", "hand", "forearm"), True),
            ChainStep("shoulder", ("upper_arm",), True),
            ChainStep("l5s1", _UPPER_BODY, True),
        ) + LOWER_CHAIN_FROM_TRUNK,
        ground_bodies=("foot",),
    ),
    "ohp": Chain(
        steps=(
            ChainStep("elbow", ("bar", "hand", "forearm"), True),
            ChainStep("shoulder", ("upper_arm",), True),
            ChainStep("l5s1", _UPPER_BODY, True),
        ) + LOWER_CHAIN_FROM_TRUNK,
        ground_bodies=("foot",),
    ),
    "bench": Chain(
        steps=(
            ChainStep("elbow", ("bar", "hand", "forearm"), True),
            ChainStep("shoulder", ("upper_arm",), True),
        ),
        supported=True,
    ),
    # 벤트오버 바벨로우: 데드리프트와 같은 사슬(바 → 팔 → 몸통 → 다리), 상체를 숙인 채 팔로 당긴다
    "row": Chain(
        steps=(
            ChainStep("elbow", ("bar", "hand", "forearm"), True),
            ChainStep("shoulder", ("upper_arm",), True),
            ChainStep("l5s1", _UPPER_BODY, True),
        ) + LOWER_CHAIN_FROM_TRUNK,
        ground_bodies=("foot",),
    ),
}
