# DESIGN.md — 운동 영상·3D 모션 + 중량 기반 근골격 부하 분석기

> 버전 0.1 (1단계 설계안) · 2026-11-29
> 상태: **사용자 검토 대기**. 이 문서가 승인되면 2단계(2D 물리 엔진 + 단위 테스트)에 들어갑니다.

---

## 0. 한 줄 요약

영상(2D) 또는 OpenCap/OpenSim 파일(3D) → **공통 `MotionSequence`** → 결정론적 역동역학(Newton-Euler) → 정적 최적화 근력 분배 → 관절 접촉력(압축·전단) → **공통 `BiomechanicsResult`** → 규칙 기반 공학 리포트 + Streamlit 시각화.

**숫자는 모두 코드가 계산합니다.** LLM은 (키가 있을 때만) 이미 계산된 JSON을 문장으로 다듬는 역할만 하고, 그 출력에 JSON에 없는 숫자가 들어 있으면 버립니다(§9.3).

---

## 1. 범위와 비범위

| 범위 (하는 것) | 비범위 (안 하는 것) |
|---|---|
| 관절 순수 토크(Nm), 순수 관절간력, 근력 포함 접촉 압축력·전단력(N) 추정 | 의료 진단, 부상 위험의 확정 판정 |
| 근육군별 인장력(N), 응력(kPa), 활성도 추정 | 근전도(EMG) 수준의 개인별 근 활성 측정 |
| 타깃근 vs 협력근/보상근 부하 비율(%) — 두 가지 정의(토크 충격량, 기계적 일) | "좋은 자세/나쁜 자세" 단정 |
| 촬영 각도·캘리브레이션 품질 자동 진단과 정확도 등급 표기 | 지면반력 측정(포스 플레이트 없음) |
| 기구학적 원인 분석과 민감도(what-if) 리포트 | 개인별 PCSA·모멘트 암 측정(MRI 등) |

모든 화면과 리포트 하단에 "공학적 추정치이며 의학적 판단 근거가 아님" 문구를 고정 표시합니다.

---

## 2. 디렉토리 구조

```
biomech_load_analyzer/
├── DESIGN.md
├── README.md                      # 설치·실행 방법 (쉬운 말)
├── requirements.txt               # 필수 의존성
├── requirements-optional.txt      # opensim, ultralytics, anthropic
├── pyproject.toml                 # pytest 설정, 패키지 메타
├── app.py                         # Streamlit UI
├── core/
│   ├── __init__.py
│   ├── constants.py               # g = 9.80665, 단위 변환, 수치 허용오차
│   ├── schemas.py                 # MotionSequence, JointKinetics, MuscleLoad, ... (Pydantic v2)
│   ├── pipeline.py                # 모드 A/B 공통 실행기: MotionSequence → BiomechanicsResult
│   ├── exercises/                 # 운동 플러그인
│   │   ├── base.py                #   ExercisePlugin 추상 클래스 + 레지스트리
│   │   ├── squat.py
│   │   ├── deadlift.py
│   │   └── press.py               #   bench / ohp 두 변형
│   ├── vision/                    # Mode A 입력
│   │   ├── video_io.py            #   프레임 읽기, 타임스탬프, 가변 FPS → 등간격 리샘플
│   │   ├── pose_backends.py       #   PoseBackend 인터페이스: MediaPipe Tasks / (선택) YOLO-Pose / GroundTruth(합성용)
│   │   ├── pose_extractor.py      #   키포인트 → 정규화 좌표, 신뢰도 필터, 결측 보간
│   │   ├── view_quality.py        #   정측면 적합도 점수, 캘리브레이션 신뢰도
│   │   ├── plate_detector.py      #   원판(Hough circle) 검출 → 스케일 + 바벨 궤적
│   │   └── overlay.py             #   스켈레톤·벡터·게이지 오버레이 영상 렌더
│   ├── adapters/
│   │   ├── opensim_io.py          #   순수 Python .trc / .mot / .sto 파서·라이터
│   │   ├── opencap_opensim.py     #   Mode B 어댑터: 파일 묶음 → MotionSequence (+ 기존 ID/근력 결과 매핑)
│   │   └── opensim_optional.py    #   opensim 패키지가 있을 때만 쓰는 보조 기능
│   ├── biomechanics/
│   │   ├── filters.py             #   Butterworth(filtfilt) / Savitzky-Golay, 미분
│   │   ├── calibration.py         #   픽셀→미터, Winter 인체측정 테이블, 분절 질량·COM·관성
│   │   ├── kinematics.py          #   관절각, 분절각, 각속도·각가속도, COM 가속도
│   │   ├── segmentation.py        #   반복(Rep) 분할, 페이즈 라벨
│   │   ├── inverse_dynamics.py    #   2D / 3D Newton-Euler (top-down)
│   │   ├── muscle_solver.py       #   정적 최적화, 응력, 일·토크 기여도
│   │   ├── joint_contact.py       #   근력 포함 접촉 압축력·전단력
│   │   ├── distribution.py        #   타깃/협력/보상 비율(%) 집계
│   │   └── uncertainty.py         #   (선택) 몬테카를로 민감도 범위
│   ├── synthetic/
│   │   ├── generator.py           #   평면 링크 순기구학 합성 동작 (스쿼트·데드·프레스)
│   │   ├── render_video.py        #   합성 2D 영상(MP4) + 정답 키포인트 사이드카(JSON)
│   │   └── write_opencap.py       #   합성 3D .trc / .mot 픽스처 생성
│   └── reporting/
│       ├── analyzer.py            #   지표 산출 + 규칙 기반 원인 분석 문장
│       ├── rules.py               #   리포트 규칙 테이블
│       └── llm_enhancer.py        #   (선택) API 키 있을 때만, 숫자 검증 가드 포함
├── data/
│   ├── anthropometry_winter.json  # 분절 질량비·COM 위치비·회전반경 (출처 필드 포함)
│   ├── segment_lengths.json       # 신장 대비 분절 길이비 (Drillis & Contini, Winter 수록)
│   ├── anatomy_params.json        # 근육별 PCSA, 비장력, 모멘트 암(관절각 테이블), 작용선 각도
│   ├── opensim_maps.json          # OpenSim 좌표/근육/관절 이름 ↔ 내부 이름, 부호
│   ├── marker_aliases.json        # OpenCap/일반 마커 이름 별칭
│   └── exercises/*.json           # 운동별 근육 역할(타깃/협력/보상), 리포트 임계 규칙
├── models/                        # MediaPipe .task 모델 (최초 실행 시 승인 후 다운로드, git 제외)
├── samples/                       # 합성 데모 영상·.trc·.mot (스크립트로 생성)
├── tools/
│   ├── make_samples.py            # samples/ 재생성
│   └── derive_anatomy_from_osim.py# (선택) .osim 모델에서 모멘트 암·Fmax 재추출
├── tests/
│   ├── conftest.py
│   ├── hand_calcs.py              # 솔버와 독립적으로 쓴 손계산 함수 (솔버 코드 재사용 금지)
│   ├── test_physics.py            # 2단계
│   ├── test_filters_segmentation.py
│   ├── test_vision_e2e.py         # 3단계
│   └── test_opencap_adapter.py    # 4단계
└── 작업중/                        # 리서치 메모, 초안
```

---

## 3. 좌표계·부호 규약

### 3.1 2D 정규화 좌표계 (Mode A)

- **X**: 이미지 가로축에서 만든 고정축. 아래 "우측면 정규화"를 거치면 피험자가 서 있을 때 X = 전방이 됩니다(누운 벤치에서는 X = 피험자의 상/하 방향).
- **Y**: 위쪽(중력 반대). 중력 벡터 `g⃗ = (0, −9.80665) m/s²`.
- **Z**: 화면 밖(카메라 쪽). 오른손 좌표계. 양(+)의 회전 = 반시계(CCW).
- **원점**: 첫 기립 구간의 발 중앙(midfoot) 지면 위치.

픽셀 → 미터 변환:

```
x = f · s · (u − u₀)
y =     s · (v₀ − v)          # 이미지 v축은 아래가 +
```

- `s` [m/px]: 캘리브레이션 스케일(§5).
- `f ∈ {+1, −1}`: **우측면 정규화 부호**. 정규화 후 좌표계는 항상 "피험자의 오른쪽 측면을 보는 시점"(Z = 피험자 우측)이 되도록 거울 반전합니다.
  - 해부학적 전방 벡터 `a⃗` = 코 − 양 귀 중점, 상방 벡터 `s⃗` = 어깨 중점 − 골반 중점 (이미지 평면, y 위쪽 기준).
  - `right_z = sign(a_x·s_y − a_y·s_x)` 를 기립·누운 자세 모두에서 계산하고, 음수면 `f = −1`.
  - 이렇게 하면 서 있든(스쿼트·데드·OHP) 누워 있든(벤치) 아래 부호표 하나로 해부학적 방향이 결정됩니다.

### 3.2 3D 좌표계 (Mode B)

OpenSim ground 프레임을 그대로 씁니다: **X 전방, Y 위, Z 우측**, 단위 m. `.trc`의 `Units`가 mm면 m로 변환합니다. 분절 국소 프레임은 ISB 권고(Wu et al. 2002/2005)에 따라 마커로 구성합니다(§7.3).

### 3.3 관절각 정의 (2D)

| 각도 | 정의 | 0의 의미 | + 방향 |
|---|---|---|---|
| 분절각 φ | `atan2(Δy, Δx)` (근위→원위), X축 기준 CCW | — | CCW |
| 발목 θa | 정강이–발 사이 각 − 90° | 중립 | 배측굴곡(dorsiflexion) |
| 무릎 θk | 180° − 대퇴·정강이 사이 각 | 완전 신전 | 굴곡 |
| 고관절 θh | 몸통 연장선과 대퇴 사이 각 | 직립 | 굴곡 |
| 상체 전경각 λ | 몸통선(L5/S1→어깨)과 수직선 사이 각 | 수직 | 전방 기울기 |
| 어깨 θs | 몸통선과 상완 사이 각 | 팔 내림 | 굴곡(앞으로 듦) |
| 팔꿈치 θe | 180° − 상완·전완 사이 각 | 완전 신전 | 굴곡 |

### 3.4 관절 모멘트 부호표 (해부학 부호로 보고)

솔버 내부에서는 `M_z` = **해부학적 원위 분절이 근위 분절로부터 받는 순수 관절 모멘트**(CCW +)를 계산하고, 보고할 때 아래 σ를 곱해 해부학 부호로 바꿉니다(우측면 정규화 후 기준).

| 관절 | 근위 / 원위 분절 | 보고 부호 + 의 의미 | σ |
|---|---|---|---|
| 발목 | 정강이 / 발 | 족저굴곡(plantarflexor) 모멘트 | −1 |
| 무릎 | 대퇴 / 정강이 | 신전(extensor) 모멘트 | +1 |
| 고관절 | 골반 / 대퇴 | 신전 모멘트 | −1 |
| L5/S1 | 골반 / 상체 | 신전 모멘트 | +1 |
| 어깨 | 상체 / 상완 | 굴곡 모멘트 | +1 |
| 팔꿈치 | 상완 / 전완 | 신전 모멘트 | −1 |

(유도: 예를 들어 무릎 신전은 정강이를 −90°에서 0° 쪽으로, 즉 CCW로 돌리므로 σ = +1. 2단계 테스트에서 각 관절마다 "이 자세면 이 부호" 검증 케이스를 둡니다.)

### 3.5 힘 분해 규약

`F⃗` = 관절에서 **근위 분절이 원위 분절에 가하는 힘**. 이를 원위 분절의 장축 기준으로 분해합니다(정강이: 무릎→발목, 대퇴: 고관절→무릎, 상체: L5/S1→어깨중점, 상완: 어깨→팔꿈치, 전완: 팔꿈치→손목).

```
û      = 관절에서 원위 분절 안쪽으로 향하는 장축 단위벡터 (무릎이면 무릎→발목, L5/S1이면 L5/S1→어깨)
ê_inf  = 원위 분절의 상(superior)→하(inferior) 방향 단위벡터 (정강이는 û와 같고, 상체는 −û)
ê_ant  = R(+90°) · ê_inf   # 우측면 정규화 좌표에서 해부학적 전방
압축력      C = F⃗ · û        (+ = 두 분절을 서로 누름, − = 견인)
전단 하중   S = −F⃗ · ê_ant   (+ = 원위 분절이 근위 분절에 대해 전방으로 밀리려는 하중)
```

> 2단계 구현 시 확정: 전단은 문헌 관례("경골 전방 전단 = ACL 부하", "L5 전방 전단")에 맞춰 **수동 구조물이 버텨야 하는 하중** 기준으로 정의합니다. F⃗ 는 근위 분절이 원위 분절을 '붙잡는' 힘이므로 부호를 뒤집습니다. 예: 상체가 λ 만큼 숙이면 S_L5/S1 = W·sinλ > 0 (전방).

(점검: 선 자세에서 대퇴가 정강이를 아래로 누르면 F⃗·û > 0 → 압축 +. 골반이 상체를 위로 받치면 û가 위쪽이라 역시 압축 +. ê_inf를 따로 둔 이유는 위로 뻗은 분절(상체)에서 û를 +90° 돌리면 후방이 되기 때문.)

각 관절마다 보고 이름을 붙입니다: 무릎 "경골 전방(+)/후방(−) 전단", L5/S1 "상체 전방(+) 전단" 등.

---

## 4. 공통 스키마 (`core/schemas.py`)

Pydantic v2 모델. 시계열은 `numpy.ndarray`로 보관하고 JSON 직렬화 시 list로 변환합니다(`arbitrary_types_allowed`, 커스텀 serializer). 단위는 필드 이름 접미사로 강제합니다(`_m`, `_n`, `_nm`, `_kpa`, `_deg`, `_s`).

```python
class AnalysisMode(StrEnum):  VIDEO_2D = "video_2d"; OPENSIM_3D = "opensim_3d"
class ExerciseId(StrEnum):    SQUAT = "squat"; DEADLIFT = "deadlift"; BENCH = "bench"; OHP = "ohp"
class AccuracyTier(StrEnum):  # 화면 배지
    A = "3D + 측정/계산된 ID·근력 파일"      # Mode B, OpenSim ID/JR/SO .sto 사용
    B = "3D 운동학 + 내장 역동역학"          # Mode B, .trc/.mot만
    C = "2D 정측면 양호"                     # Mode A, 측면 점수 ≥ 75, 캘리브레이션 신뢰도 ≥ 0.7
    D = "2D 촬영 조건 미흡 (참고용)"          # 그 외

class SubjectInfo:   height_m, body_mass_kg, sex: Literal["unspecified","male","female"] = "unspecified"
class LoadInfo:      external_mass_kg, implement: Literal["barbell"] = "barbell",
                     bar_position: Literal["high_bar","low_bar","hands"]  # 운동별 기본값
                     plate_diameter_m: float = 0.45

class CaptureQuality:
    side_view_score: float | None          # 0~100 (Mode A)
    yaw_deviation_deg: float | None        # 정측면(90°)으로부터의 추정 편차
    calibration_method: Literal["plate","height","plate+height","trc_units"]
    calibration_confidence: float          # 0~1
    scale_m_per_px: float | None
    segment_length_cv: dict[str, float]    # 분절 길이 변동계수 (강체 가정 위배 지표)
    mean_keypoint_confidence: float
    fps: float
    warnings: list[str]
    accuracy_tier: AccuracyTier

class MotionSequence:            # 두 모드의 공통 출구
    mode: AnalysisMode
    exercise: ExerciseId
    subject: SubjectInfo; load: LoadInfo
    time_s: ndarray[N]                     # 등간격 보장
    landmarks_m: dict[str, ndarray[N,3]]   # 정규화 좌표 (2D면 z=0). 내부 표준 이름 사용(§7.2)
    landmark_conf: dict[str, ndarray[N]]
    bar_position_m: ndarray[N,3]
    joint_angles_deg: dict[str, ndarray[N]] | None   # .mot에서 오면 채워짐
    precomputed: PrecomputedKinetics | None          # OpenSim ID/JR/SO 결과가 있으면
    quality: CaptureQuality
    source_meta: dict                      # 파일명, 원본 FPS, 필터 설정 등

class RepSegment:   index, start_idx, bottom_idx, end_idx, phases: list[Phase(name, start_idx, end_idx)]

class JointKinetics:
    joint: Literal["ankle","knee","hip","l5s1","shoulder","elbow"]; side: Literal["R","L","bilateral"]
    angle_deg, net_moment_nm, net_axial_n, net_shear_n,          # 순수 관절간력 (근력 미포함)
    contact_compression_n, contact_shear_n,                       # 근력 포함 접촉력 추정
    joint_power_w: ndarray[N]
    peaks: dict[str, PeakValue(value, time_s, rep_index)]

class MuscleLoad:
    muscle: str; group: str; role: Literal["target","synergist","compensator","antagonist"]
    force_n, activation, stress_kpa: ndarray[N]
    peak_force_n, peak_stress_kpa: float
    work_positive_j, work_negative_j, torque_impulse_nms: float   # 세트 전체
    per_rep: list[dict]

class TargetDistribution:
    method: Literal["torque_impulse","mechanical_work"]
    scope: Literal["rep","set"]; rep_index: int | None
    by_group_pct: dict[str, float]          # 합 = 100
    by_role_pct: dict[str, float]           # target / synergist / compensator

class BiomechanicsResult:
    schema_version: str; model_version: str
    inputs: dict; quality: CaptureQuality
    reps: list[RepSegment]
    joints: list[JointKinetics]; muscles: list[MuscleLoad]
    distributions: list[TargetDistribution]
    reserve_usage: dict[str, float]          # 근력으로 못 채운 모멘트 비율 (§6.4)
    report: EngineeringReport                # 규칙 기반 문장 + 지표
    assumptions: list[str]; limitations: list[str]
    uncertainty: dict | None                 # 몬테카를로 범위 (선택)
```

---

## 5. Mode A — 단일 카메라 2D 파이프라인

```
MP4/MOV ─▶ video_io (타임스탬프, 등간격 리샘플)
        ─▶ PoseBackend (MediaPipe PoseLandmarker, VIDEO 모드, 33점)
        ─▶ pose_extractor (신뢰도 < 0.5 결측 처리 → 짧은 구간 cubic 보간, 근측 사지 선택)
        ─▶ view_quality (측면 점수, 캘리브레이션)  ─▶ CaptureQuality
        ─▶ 정규화 좌표 변환 (§3.1)
        ─▶ filters (Butterworth 4차 zero-lag, fc 기본 6 Hz)
        ─▶ MotionSequence
```

### 5.1 포즈 백엔드

- **MediaPipe Tasks `PoseLandmarker`** (mediapipe ≥ 0.10.30, 현재 1.2.3). 레거시 `mp.solutions.pose`는 제거되어 사용하지 않습니다. `.task` 모델(lite/full/heavy)은 패키지에 없어서 `models/`에 따로 받아야 합니다 → **3단계에서 다운로드 전에 승인 요청**. 기본값 `full`.
- **YOLO-Pose**(ultralytics)는 선택 백엔드. torch를 끌고 와서 무거우므로 `requirements-optional.txt`.
- **GroundTruthBackend**: 합성 영상의 사이드카 JSON에서 정답 키포인트를 읽음(+ 지정한 노이즈 주입). 막대 인형 합성 영상은 MediaPipe가 사람으로 인식하지 못하므로, E2E 테스트는 이 백엔드로 "영상 디코딩 → 필터 → 물리 → 리포트" 전 구간을 검증하고, MediaPipe 자체는 별도 스모크 테스트(실제 영상이 있을 때)로 둡니다. 이 구분을 테스트 이름과 README에 명시합니다.

### 5.2 근측(카메라 쪽) 사지 선택

측면 영상에서는 좌우 키포인트가 겹칩니다. 분절별로 좌/우 중 평균 visibility가 높은 쪽(=카메라 쪽)을 분석 사지로 쓰고, 2D 모델은 **좌우 대칭(bilateral lumped) 가정**으로 계산합니다(§6.1).

### 5.3 정측면 촬영 적합도 점수 (`view_quality.py`)

정측면(카메라 광축이 시상면에 수직)일수록 이미지에서 좌우 어깨·골반이 겹칩니다.

```
r_sh  = |u_Lsh − u_Rsh| / L_trunk_px         # 어깨 간격 / 몸통 길이 (픽셀)
r_hip = |u_Lhip − u_Rhip| / L_trunk_px
정면 기준값 (인체측정비): r_sh,ref = 어깨너비/몸통길이,  r_hip,ref = 골반너비/몸통길이
yaw 편차 δ = arcsin( clip( median_t(r_sh/r_sh,ref , r_hip/r_hip,ref), 0, 1 ) )
side_view_score = 100 · clip(1 − δ / 45°, 0, 1)
```

- 기준 너비비는 `data/segment_lengths.json`의 인체측정비에서 가져옵니다(출처 필드 포함).
- **보조 지표**: (1) MediaPipe world landmark의 좌우 깊이(z) 차이, (2) 분절 길이 변동계수 CV — 정측면이면 대퇴·정강이 길이가 프레임 내내 거의 일정해야 하므로, CV가 크면 화면 밖 회전이 있다는 뜻.
- 판정: δ < 10° "양호", 10–20° "주의(모멘트 암 오차 증가)", > 20° "부적합 — 재촬영 권장". 투영 단축 계수 `cos δ`를 함께 표시해 "수평 거리(모멘트 암)가 최대 약 (1 − cos δ)·100 % 과소평가될 수 있음"을 숫자로 안내합니다.

### 5.4 캘리브레이션 (`calibration.py`, `plate_detector.py`)

| 방법 | 계산 | 신뢰도 근거 |
|---|---|---|
| 원판 | `s = D_plate / d_px` (Hough 원 검출 지름의 중앙값, 기본 D = 0.45 m) | 원 검출 프레임 비율, 지름 CV, 원의 타원률(측면이 아니면 타원) |
| 신장 | 기립 프레임에서 `s = (l_shank + l_thigh + l_trunk)·H / (픽셀 길이 합)` | 기립 구간 길이, 키포인트 신뢰도 |
| 둘 다 | 두 스케일의 불일치율 `|s₁ − s₂| / s̄` 를 신뢰도에 반영, 기본은 원판 우선 | |

원판 검출이 되면 **원판 중심 = 바벨 축 위치**이므로 바벨 궤적도 직접 얻습니다. 안 되면 운동별 규칙으로 추정합니다: 스쿼트 = 어깨 키포인트 + 바 위치 오프셋(하이바/로우바, `anatomy_params.json`에 출처와 함께), 데드리프트·프레스 = 손목 중점.

### 5.5 필터링과 미분 (`filters.py`)

- 기본: 4차 Butterworth 저역통과, `scipy.signal.filtfilt`(zero-lag), 차단 주파수 **4 Hz**. 선택: Savitzky-Golay(창 길이·차수 설정, 미분도 SG로).
  - 3단계 합성 영상 검증에서 확정. 6 Hz에서는 원판 중심의 0.4 px 흔들림이 바벨 수평 가속도 노이즈로 증폭되어 발목 피크 모멘트가 14–18% 틀어졌습니다. 4 Hz에서는 4종목 주요 관절 모두 정답 대비 2% 이내였습니다. 근력 운동은 느려서(반복 약 2초) 4 Hz로도 동작 성분이 보존됩니다.
  - Winter 잔차분석 자동 선택도 시험했으나, 키포인트 노이즈가 있으면 약 1 Hz를 골라 동역학을 왜곡해서 채택하지 않았습니다.
  - 발목처럼 순수 모멘트가 작은 관절은 큰 항끼리의 차이라 노이즈에 민감합니다(2 px 노이즈에서 10–25%). 리포트 한계 항목에 명시합니다.
- 속도·가속도: 필터 후 2차 중앙차분. 양 끝은 반사 패딩으로 처리하고 처음·끝 0.1 s는 품질 플래그.
- 최소 FPS 24. 30 미만이면 가속도 항 신뢰도 경고.

### 5.6 반복(Rep) 분할 (`segmentation.py`)

- 신호: 바벨 수직 위치 `y_bar(t)` (없으면 플러그인이 지정한 대체 신호: 스쿼트 = 골반 높이, 프레스 = 손목 높이).
- `scipy.signal.find_peaks(−y_bar, prominence ≥ 0.3·ROM, distance ≥ 0.6 s)` 로 최저점 검출.
- 페이즈: 스쿼트·벤치 = 하강(편심) → 최저점(속도 |v| < 0.05 m/s 구간) → 상승(구심). 데드리프트 = 바닥에서 시작하므로 상승 → 락아웃 → 하강 순서. OHP = 상승 먼저. 시작 페이즈는 플러그인 속성.

---

## 6. 물리 엔진 (`core/biomechanics/`)

### 6.1 인체측정 모델 (`calibration.py`, `data/anthropometry_winter.json`)

- **분절 질량비·COM 위치비·회전반경**: Winter, *Biomechanics and Motor Control of Human Movement*, 4th ed. (2009), Table 4.1.
  예: 대퇴 0.100 / COM 근위에서 0.433 / 회전반경(COM) 0.323, 정강이 0.0465 / 0.433 / 0.302, 발 0.0145 / 0.50 / 0.475, 상완 0.028 / 0.436 / 0.322, 전완 0.016 / 0.430 / 0.303, 손 0.006 / 0.506 / 0.297.
  몸통은 흉부 0.216, 복부 0.139, 골반 0.142, 머리·목 0.081로 나눠 L5/S1 위(상체)·아래(골반)를 구분합니다. Winter 표의 복부/골반 경계는 L4-L5라서 **L5/S1 대용으로 L4-L5 경계를 쓴다는 근사**를 assumptions에 기록합니다.
- **분절 길이**(키 대비): Drillis & Contini 비율(Winter Fig 4.1 수록). 발목 높이 0.039H, 무릎 0.285H, 고관절(대전자) 0.530H, 어깨 0.818H, 상완 0.186H, 전완 0.146H, 손 0.108H, 발 길이 0.152H.
- Mode A에서는 측정된 픽셀 길이를 우선 쓰고, 신장 기반 길이는 (1) 스케일 계산, (2) 결측 보완, (3) 강체 가정 점검에만 씁니다.
- 관성모멘트: `I_c = m · (ρ · L)²` (ρ = COM 기준 회전반경비).
- 3D(Mode B)의 분절 관성 텐서는 Dumas et al. (2007)의 스케일링 계수를 씁니다.
- **검증 절차**: JSON의 모든 수치에 `source`(문헌, 표 번호) 필드를 둡니다. 2단계 시작 시 Winter 표 원문과 한 번 더 대조하고(필요하면 Gemini로 교차확인), 대조 결과를 `작업중/`에 남깁니다.

### 6.2 분절 체인과 외부 하중

**지면반력이 없어도 풀리도록 "자유단(바벨)에서 지면 쪽으로" top-down Newton-Euler**를 씁니다. 지면반력은 계산 결과로 나오는 "추정치"이며, 그 압력중심(COP)이 발 범위 안에 있는지가 **물리적 타당성 검사**가 됩니다(벗어나면 경고 → 키포인트·스케일 오류 가능성).

| 운동 | 체인 (자유단 → 기저) | 하중 작용점 |
|---|---|---|
| 스쿼트 | 바벨 → 상체(머리·팔 포함 HAT 상부) → [L5/S1] → 골반 → [고관절] → 대퇴 → [무릎] → 정강이 → [발목] → 발 | 바벨 중심(승모근 위) |
| 데드리프트 | 바벨 → 손 → 전완 → [팔꿈치] → 상완 → [어깨] → 상체 → [L5/S1] → 골반 → [고관절] → 대퇴 → [무릎] → 정강이 → [발목] | 손(그립) |
| 벤치 | 바벨 → 손 → 전완 → [팔꿈치] → 상완 → [어깨] (상체는 벤치가 지지) | 손 |
| OHP | 바벨 → 손 → 전완 → [팔꿈치] → 상완 → [어깨] → 상체 → [L5/S1] → … → [발목] | 손 |

외부 하중 (바벨 운동방정식에서 유도):

```
바벨: F_hands→bar + m_L·g⃗ = m_L·a⃗_bar
⇒ 사람이 받는 힘  F⃗_ext = m_L·(g⃗ − a⃗_bar),   g⃗ = (0, −9.80665)
```

요청서의 `F_ext = m_load·(g + a_bar)`는 **크기 표기**(위쪽 가속을 +로 둘 때 수직 성분 = m(g + a_y))와 같은 식이며, 벡터식으로는 위와 같습니다.

**2D 좌우 합산 모델**: 2D에서는 좌우 사지를 하나로 합친 모델(질량 2배, 하중 전체)로 풀고, 하지·상지 관절 값은 **좌우 대칭 가정으로 ÷2 하여 "한쪽 다리/팔 기준"**으로 보고합니다. L5/S1은 하나뿐이므로 그대로 보고합니다.

### 6.3 2D Newton-Euler (`inverse_dynamics.py`)

분절 k에 대해, A = 자유단 쪽 관절(이미 풀림), B = 기저 쪽 관절(미지수). 모든 힘·모멘트는 **분절 k가 받는 것**:

```
힘:      F⃗_B = m_k·a⃗_c − m_k·g⃗ − F⃗_A
모멘트:  M_B = I_k·α_k − M_A − (r⃗_A − r⃗_c) × F⃗_A − (r⃗_B − r⃗_c) × F⃗_B
연결:    다음 분절의 F⃗_A = −F⃗_B ,  M_A = −M_B   (작용-반작용)
```

- `a⃗_c`: COM 가속도(필터된 위치의 2차 미분), `α_k`: 분절각 φ의 2차 미분, 2D 외적 `a × b = a_x b_y − a_y b_x`.
- 체인 끝(발)에서 남는 `F⃗_B, M_B` = 추정 지면반력과 지면 모멘트 → `COP_x = −M_ground / F_y` (발 원점 기준).
- 결과는 §3.4 부호표로 해부학 부호 모멘트, §3.5로 순수 축방향력·전단력.
- **정지 상태 검증 형태**: a = α = 0이면 무릎 모멘트 = (무릎 위 모든 질량 + 바벨)의 중량 × 결합 COM과 무릎 사이 수평거리. 2단계 테스트는 이 식을 솔버와 **독립적으로** `tests/hand_calcs.py`에 작성해 1% 이내 일치를 확인합니다.

### 6.4 근력 분배 — 정적 최적화 (`muscle_solver.py`)

프레임마다:

```
min_F   Σ_i (F_i / F_max,i)²  +  w_R · Σ_j (R_j / R_max,j)²
s.t.    Σ_i r_ij(θ) · F_i + R_j = τ_j      (모든 자유도 j: 발목·무릎·고관절·L5/S1·어깨·팔꿈치 중 해당 운동 체인)
        0 ≤ F_i ≤ F_max,i
F_max,i = σ_spec · PCSA_i      (σ_spec 기본 0.6 MPa = 60 N/cm², 근육별 덮어쓰기 가능)
```

- `R_j`: **잔여(reserve) 액추에이터**. 근력만으로 모멘트를 못 채우는 비현실 상황(키포인트 오류, 과도한 중량)에서도 해가 나오게 하고, 사용량을 `reserve_usage`로 보고해 "결과 신뢰 불가" 경고를 띄웁니다. `w_R`은 크게(기본 1e3) 둡니다.
- 풀이: `scipy.optimize.minimize(method="SLSQP")`, 이전 프레임 해로 warm start. 목적함수가 2차·제약이 선형이라 해석해와 비교 검증이 쉽습니다.
- **해석 검증 케이스**(2단계 테스트): 자유도 1개, 근육 2개, 경계 비활성일 때
  `F_i = τ · r_i · F_max,i² / Σ_k r_k² · F_max,k²`
- 산출물: 근력 `F_i(t)` [N], 활성도 `F_i/F_max,i`, **응력 `σ_i = F_i / PCSA_i`** [kPa](1 N/cm² = 10 kPa).

**근육군 (한쪽 기준, 척추기립근은 좌우 합)**

| 그룹 | 근육(모델 단위) | 작용 자유도 |
|---|---|---|
| 대퇴사두근 | 광근군(vasti), 대퇴직근 | 무릎 신전 / 대퇴직근은 고관절 굴곡도 |
| 둔근 | 대둔근 | 고관절 신전 |
| 햄스트링 | 대퇴이두 장두·반건양·반막양 | 고관절 신전 + 무릎 굴곡 (이관절근) |
| 대내전근 | 대내전근 후부 | 고관절 신전 (스쿼트 보상근으로 중요) |
| 척추기립근 | 단일 등가 신전근 | L5/S1 신전 |
| 복직근 | 단일 등가 굴곡근 | L5/S1 굴곡 |
| 장요근 | 장골근·대요근 | 고관절 굴곡 |
| 비복근 / 가자미근 / 전경골근 | — | 무릎 굴곡+족저굴곡 / 족저굴곡 / 배측굴곡 |
| 대흉근 / 전면삼각근 / 중간삼각근 | 쇄골두·흉골두 / — / — | 어깨 굴곡(·수평내전 투영) |
| 삼두근 / 이두근 | 장두·외측두·내측두 / — | 팔꿈치 신전(장두는 어깨 신전도) / 팔꿈치 굴곡 |

**모멘트 암 `r_ij(θ)`**: 관절각 격자에서의 값 테이블을 선형 보간합니다(`anatomy_params.json`). 각 테이블에 출처 필드를 둡니다. 1차 출처 계획:
1. OpenSim Rajagopal(2016) / LaiUhlrich(2022) 모델 — `opensim`이 설치되어 있으면 `tools/derive_anatomy_from_osim.py`로 관절각 격자에서 모멘트 암과 F_max를 **직접 계산해 재생성**(가장 재현 가능한 방법).
2. 모델이 다루지 않는 근육(척추기립근, 상지 근육 — Rajagopal 모델은 요추·상지가 토크 구동이라 근육이 없음)은 문헌값: 척추기립근 등가 모멘트 암 약 5–6 cm(McGill & Norman 계열), 상지는 Holzbaur et al.(2005) 상지 모델 등. 정확한 값과 표 번호는 2단계에서 대조 후 JSON에 기록합니다.

**재추출 결과 (2026-11-29, 20개 전 근육 `status: model`)** — 입력:
- 하지 11개: `models/osim/LaiUhlrich2022.osim` (OpenCap 기본 모델, Rajagopal 2016 계열)
- 요추 2개(좌우 합): `models/osim/Model_Pose2Sim_muscles_flex.osim` (Beaucage-Gauvreau et al. 2019 LFB 기반, Pose2Sim BSD-3-Clause)
  - `erector_spinae`: L5/S1 횡단 다발 96개(장늑근 `IL_` 24 + 최장근 `LTpL_` 10·`LTpT_` 24 + 다열근 `MF_` 38) 좌우 합, `F_max = 10,811.3 N` (등가 PCSA 180.19 cm², 기존 비장력 100 N/cm² 덮어쓰기 제거). 요방형근(`QL`, 시상면 모멘트 암 0.9 cm)은 측굴·안정화 주작용이라 제외.
  - `rectus_abdominis`: `rect_abd_r/l` 2다발 좌우 합, `F_max = 1,324.0 N`. 복사근(`EO`/`IO`)은 다수가 가상 `Abdomen` 몸체 경유 및 회전·측굴 주작용이라 제외.
  - L5/S1 결합 제약(`L5_S1_Flex_Ext` 에 L4~T12·Abdomen 결합, 분담비 0.14)을 켠 상태에서 전체 요추 굴곡 자세(−20°~+60°)를 잡은 뒤 결합을 끈 복사 모델에서 단일 관절 `computeMomentArm(L5_S1_Flex_Ext)` 계산(기하 모멘트 암과 0.1 mm 이내 일치, 전달비 1.000).
- 어깨·팔꿈치 7개: `models/osim/MOBL_ARMS_41.osim` (Saul et al. 2015 MoBL-ARMS OpenSim 4.1, CEINMS-RT Apache-2.0)
  - `pectoralis_major`(`PECM1~3`, 1,600.7 N), `anterior_deltoid`(`DELT1`, 1,218.9 N), `middle_deltoid`(`DELT2`, 1,103.5 N), `latissimus_dorsi`(`LAT1~3`, 797.0 N) 및 `triceps`(2,206.8 N), `biceps`(841.9 N), `brachialis`(1,177.4 N)까지 단일 상지 모델로 통일(`arm26.osim` 의 이두 어깨 음수 모멘트 암으로 인한 OHP 팔꿈치 reserve·전단 왜곡 해소).
  - 시상면 굴곡(`shoulder`): `elv_angle = 90°` 견갑 결합 자세에서 견갑 제약 해제 후 순수 관절와상완(GH) `computeMomentArm(shoulder_elv)` 계산(승모근·전거근이 없는 내부 고정 GH 모델과의 정합성 확보). 수평내전(`shoulder_hadd`): `shoulder_elv = 90°`, `elv_angle = 0°~90°` 에서 `shoulder1_r2_con` 해제 후 순수 수평내전(+) 모멘트 암 계산.
- 공통: 내부 근육 = 모델 다발의 합, 모멘트 암 = `F_max` 가중 평균, 등가 PCSA = `F_max / 60 N/cm²`. 대퇴사두근 모멘트 암은 슬개골 기구를 포함한 유효 모멘트 암(90°에서 약 2 cm).
- 4개 합성 데모 비교(요추·어깨 교체 전 `reserve_baseline_2026-11-29.json` → 후 `reserve_after_2026-11-29.json`):
  - **60 kg 벤치프레스**: 어깨 reserve **16.0 → 0.1%**, 팔꿈치 reserve **22.2 → 0.1%**. 어깨 전단 −891 → −2,060 N(대흉근·이두의 30° 이상 후방 작용선 반영), 팔꿈치 압축 1,770 → 3,366 N(이관절 이두·삼두 공동수축).
  - **40 kg OHP**: 어깨 reserve **21.2 → 3.4%**, 팔꿈치 reserve **36.3 → 0.3%**, 팔꿈치 압축 1,282 → 389 N, 전단 +1,302 → +295 N(상지 단일 모델 통일 효과).
  - **100 kg 스쿼트**: L5/S1 reserve 1.0 → 2.2%, L5/S1 압축 9,436 → 12,134 N, 전단 +1,224 → −453 N. 고관절 reserve 5.3%(깊은 굴곡 > 120° 모델 한계).
  - **140 kg 데드리프트**: L5/S1 reserve 14.0 → 16.9%, L5/S1 압축 9,575 → 12,273 N, 전단 +1,548 → −500 N. LFB 단일 관절 모멘트 암이 3.75 cm(기존 단일 등가근 5.3 cm 대비 −29%)여서 단위 모멘트당 근력과 압축이 늘고, 50백분위 남성 모델의 활성 신전 용량(405 Nm)이 140 kg 데드리프트 요구(602 Nm)보다 작아 reserve 가 남는다(고중량에서는 수동 근막·인대·복압 및 개인 근비대 기여가 크다). L5/S1 전단이 전방→소폭 후방으로 바뀐 이유는 LFB 0° 자세 척추기립근의 후방 경사 작용선(β = −8.3°, 후방 전단 약 −1,560 N)이 중력 전방 전단을 상쇄하기 때문이다(Bogduk 1992; McGill 2000).

**벤치프레스 2D의 한계 처리**: 벤치의 어깨 동작은 상당 부분 수평내전(횡단면)이라 측면 영상에서 안 보입니다. 사용자 입력 "팔꿈치 벌림 각도(elbow flare, 기본 45°)"로 유효 모멘트 암을 기하학적으로 투영합니다:
`r_eff = r_flexion · cos(flare) + r_horiz_adduction · sin(flare)`.
이 가정과 민감도를 리포트에 명시하고, 3D 모드에서는 실제 3D 각도를 씁니다.

### 6.5 관절 접촉력 — 근력 포함 압축·전단 (`joint_contact.py`)

순수 관절간력(§6.3)은 근력을 포함하지 않아 실제 뼈-뼈 접촉력보다 훨씬 작습니다. 그래서 두 가지를 모두 보고합니다.

```
근육 i 가 원위 분절을 당기는 방향  d_i = cosβ_i (−û) + sinβ_i ê_ant     (β: '근위 쪽 장축' 기준, 전방 +)
수동 구조물(접촉·인대)이 받는 힘    P = F_net − Σ F_i d_i
C_contact =  P·û      = C_net + Σ_i F_i · cos(β_i)
S_contact = −P·ê_ant  = S_net + Σ_i F_i · sin(β_i)
```

- **L5/S1**: 척추기립근 작용선 ∥ 디스크 축(단일 등가근 모델) → 압축에 F_ES 전부 더함. 디스크 축 = 상체선 + 보정각 β_disc(기본 0°, 설정 가능). 2D 몸통선 모델로는 요추 곡률을 알 수 없어서 **전단력이 β_disc에 매우 민감**합니다 → 기본값 결과와 함께 `∂S/∂β_disc`(= 압축력 크기 × 1 rad당)를 계산해 "디스크 경사 1°당 전단 ±X N"으로 표시합니다.
- **무릎(경골대퇴)**: 슬개건–경골 장축 각도는 굴곡각 함수 테이블(모델 값: 신전 +14°, 약 50° 에서 0, 130° 에서 −18°). 햄스트링·비복근은 후방 성분.
- **전달비 k_i(θ)** (2026-11-29 추가): 원위 분절에 실제로 걸리는 힘 = k_i·F_i, 식은 `C = C_net + Σ k_i F_i cos β_i`. k = |computeMomentArm| / |관절을 가로지르는 경로 구간의 관절 중심 모멘트 암| 으로 모델에서 계산(0.5~1.5 로 제한). 고정 관절 중심을 쓰는 내부 자유물체도와 모멘트를 맞추는 보정이며, 고관절은 정확히 1, 팔꿈치·발목 0.92~1.0, 무릎은 슬개골 기구(대퇴사두근 → 슬개건 힘 비)와 walker knee 의 이동 회전중심 때문에 0.7~1.4. 모델에서 뽑지 않은 근육은 1.
- **어깨·팔꿈치**: 같은 방식, 상완·전완 장축 기준.
- **참고선**(차트에만 표시, 판정 아님): NIOSH L5/S1 압축 3,400 N(action limit)·6,400 N(maximum permissible limit) (Waters et al. 1993), L5/S1 전단 권고 1,000 N 수준(Gallagher & Marras 2012). 출처와 "참고용"을 같이 표시.

### 6.6 기계적 일·토크 기여도와 부하 비율 (`distribution.py`)

```
근육 단축 속도(모멘트 암 방법):  v_i = Σ_j r_ij · ω_j          (단축 +)
근육 파워:                        P_i = F_i · v_i
양(구심) 일   W⁺_i = ∫ max(P_i, 0) dt,   음(편심) 일  W⁻_i = ∫ min(P_i, 0) dt
토크 충격량   J_i  = ∫ Σ_j |r_ij · F_i| dt
```

- **비율(%) 정의 2가지를 모두 계산**하고 화면에서 고를 수 있게 합니다:
  1. **토크 충격량 기여도(기본)**: `J_i / Σ J × 100`. 정지 자세(static hold)에서도 정의됨.
  2. **기계적 일 기여도**: `(|W⁺_i| + |W⁻_i|) / Σ(…) × 100`. 정지 상태에서는 일 = 0이라 정의되지 않으므로 "해당 없음"으로 표시.
- 근육 → 그룹 → 역할(타깃/협력/보상)은 운동 플러그인 JSON이 정합니다. Rep별·세트 전체 두 범위로 집계합니다.
- **전신 기준 가중**(2단계에서 추가): 사지 근육은 한쪽 기준으로 풀었으므로 비율 계산 때 ×2, 척추기립근·복직근처럼 좌우 합으로 정의된 근육은 ×1. 이 가중이 없으면 척추기립근 비율이 약 2배로 부풀려집니다.
- 정의상 **합 = 100%**를 테스트로 보장합니다.

### 6.7 불확실성 범위 (`uncertainty.py`, 선택)

결정론적 몬테카를로(시드 고정): PCSA ±20%, 모멘트 암 ±15%, 스케일 ±(캘리브레이션 신뢰도 기반), 측면 편차 δ 범위 내 투영 → 부하 비율·피크 전단력의 5–95% 구간. 범위의 근거(입력 변동 폭)는 설정 파일에 명시하고 화면에 같이 보여줍니다.

---

## 7. Mode B — OpenCap / OpenSim 3D 어댑터

### 7.1 파일 파싱 (`opensim_io.py`, 순수 Python)

| 파일 | 헤더 구조 | 파싱 규칙 |
|---|---|---|
| `.trc` | 1행 `PathFileType 4 (X/Y/Z) <파일명>` · 2행 키(`DataRate CameraRate NumFrames NumMarkers Units OrigDataRate OrigDataStartFrame OrigNumFrames`) · 3행 값 · 4행 `Frame# Time <마커1> <빈칸> <빈칸> <마커2> …` · 5행 `X1 Y1 Z1 X2 …` · (빈 줄) · 데이터 | 탭 구분. 4행 마커 이름은 3열마다 1개. 빈 줄 유무 둘 다 허용. `Units`가 mm면 /1000. 결측(빈칸/NaN) 허용 |
| `.mot` | `endheader` 이전 key=value (`nRows`, `nColumns`, `inDegrees=yes/no`) 또는 SIMM 형식(`name`, `datacolumns`, `datarows`, `range`) | `endheader` 다음 줄 = 열 이름, 첫 열 `time`. `inDegrees=no`면 rad→deg 변환 |
| `.sto` | `.mot`과 동일 + `version=1` | 시간 비등간격 허용 → 등간격 리샘플. `inDegrees` 키가 없으면 rad로 간주 |

라이터도 같이 구현해서 합성 픽스처를 만들고, "쓰기 → 읽기 왕복" 테스트로 파서를 검증합니다.

### 7.2 이름 매핑 (`marker_aliases.json`, `opensim_maps.json`)

OpenCap 마커 이름은 대소문자·구분자가 섞여 있습니다(`r.ASIS_study`, `L.ASIS_study`, `r_knee_study`, `L_mknee_study`, 비디오 키포인트 `RShoulder`, `LHip` …). 정규화(소문자, `.`/`_` 통일) 후 별칭 테이블로 내부 표준 이름에 매핑하고, 못 찾은 마커는 경고 목록에 올립니다. 전체 마커 목록은 아직 확인되지 않았으므로 별칭 테이블은 실제 파일을 받을 때 쉽게 늘릴 수 있게 둡니다.

| 내부 관절 중심 | 1순위 (`_study` 마커) | 2순위 (비디오 키포인트) |
|---|---|---|
| 고관절 | ASIS/PSIS → Harrington et al. (2007) 회귀식 | `RHip`/`LHip` |
| 무릎 | `knee_study`와 `mknee_study` 중점 | `RKnee` |
| 발목 | `ankle_study`와 `mankle_study` 중점 | `RAnkle` |
| 어깨 | `shoulder_study` | `RShoulder` |
| 팔꿈치 | `elbow_study`와 `melbow_study` 중점 | `RElbow` |
| 손목 | `wrist_study`와 `mwrist_study` 중점 | `RWrist` |
| L5/S1 | PSIS 중점에서 골반 프레임 기준 오프셋(문헌값, 대조 후 기록) | 고관절 중점 + 오프셋 |
| 바벨 | 이름에 `bar`가 들어간 마커가 있으면 그 중점 | 없으면 손목 중점(데드·프레스) / 어깨 중점 + 오프셋(스쿼트) |

OpenSim 좌표(.mot) ↔ 내부 관절각 (부호 포함):

| OpenSim 좌표 | 내부 각도 | 부호 |
|---|---|---|
| `hip_flexion_r/l` | 고관절 굴곡 | + 그대로 |
| `knee_angle_r/l` | 무릎 굴곡 | + 그대로 (Rajagopal 계열에서 + = 굴곡) |
| `ankle_angle_r/l` | 발목 배측굴곡 | + 그대로 |
| `lumbar_extension` | 요추 신전 | 내부 "L5/S1 굴곡"으로 쓸 때 −1 |
| `arm_flex_r/l`, `elbow_flex_r/l` | 어깨 굴곡, 팔꿈치 굴곡 | + 그대로 |

**모든 부호는 2단계 이후 실제 OpenCap 샘플 1개로 재확인**하고, 다른 모델을 쓰면 `opensim_maps.json`만 고치면 되게 합니다.

### 7.3 3D 역동역학 (`inverse_dynamics.py` 3D 경로)

- 분절 프레임: 마커/관절 중심으로 ISB 방식 직교 프레임 구성 → 회전행렬 `R(t)`.
- 각속도 `ω̂ = Ṙ Rᵀ`, 각가속도는 ω의 수치 미분. 관성 텐서 `I_world = R I_local Rᵀ`.
- 운동방정식(분절 k, A = 자유단 쪽, B = 기저 쪽):
  ```
  F⃗_B = m a⃗_c − m g⃗ − F⃗_A
  M⃗_B = I α⃗ + ω⃗ × (I ω⃗) − M⃗_A − (r⃗_A − r⃗_c) × F⃗_A − (r⃗_B − r⃗_c) × F⃗_B
  ```
- 바벨 하중은 좌우 손에 1/2씩. 하지는 좌우 다리가 골반에 같이 붙어 있어서 top-down만으로는 부정정(indeterminate)이므로, **결합 COM의 좌우(Z) 위치에 대한 지렛대 법칙으로 좌/우 분배**(정적 근사)합니다: `share_R = (z_COM − z_L,foot) / (z_R,foot − z_L,foot)`. 가정으로 명시합니다.
- 관절 모멘트를 원위 분절의 해부학 축(굴곡-신전, 내전-외전, 회전)에 투영. 근력 분배는 공통 `muscle_solver`를 굴곡-신전 자유도로 사용(고관절 내전 모멘트는 보고만).
- 접촉력: 관절력을 원위 분절 프레임에서 축방향(압축) + 전후 전단 + 내외측 전단으로 분해.

### 7.4 OpenSim 결과 파일이 이미 있을 때 (정확도 등급 A)

| 파일 | 인식 방법 | 매핑 |
|---|---|---|
| Inverse Dynamics `.sto` | 열 이름 `<좌표>_moment` / `<좌표>_force` | 관절 순수 모멘트 (§7.2 부호표 적용) |
| Joint Reaction `.sto` | `<joint>_on_<body>_in_<frame>_fx/fy/fz/mx/…` | 근력 포함 접촉력 → 압축·전단 직접 사용 (관절 이름: `walker_knee_r`, `hip_r`, `ankle_r`, `back` … 매핑 JSON) |
| Static Optimization force `.sto` | 근육 이름 열 (`glmax1_r`, `vaslat_r`, `recfem_r`, `bflh_r`, `gasmed_r` …) | 근육 → 내부 그룹 매핑 후 응력·비율 계산 |
| activation `.sto` | 같은 이름 | 활성도 표시 |

- **바벨 하중 포함 여부**: OpenCap 기본 출력에는 바벨이 모델에 없습니다. 그래서 사용자가 ID/SO 파일을 올리면 UI에서 "이 결과에 바벨 하중(External Loads)이 포함되어 있나요?" 체크박스를 받습니다. 포함 안 됐으면 그 파일은 참고로만 두고, `.trc`/`.mot` + 내장 3D 역동역학으로 계산합니다.
- **하이브리드**: OpenSim 근력 파일에 없는 근육(요추·상지)은 내장 솔버로 채우고, 어느 값이 어디서 왔는지 `MuscleLoad`에 `source` 필드로 남깁니다.
- `opensim` 패키지는 **선택**: 있으면 `.osim` 모델 로드·모멘트 암 재추출 기능이 켜지고, 없어도 순수 Python 경로로 전부 동작합니다(테스트는 opensim 없이 통과해야 함).

---

## 8. 운동 플러그인 (`core/exercises/`)

```python
class ExercisePlugin(ABC):
    id: ExerciseId
    display_name: str
    chain: list[SegmentSpec]            # §6.2 체인, 자유단 → 기저
    load_point: Literal["bar_on_back", "hands"]
    default_bar_position: str
    rep_signal: Literal["bar_y", "pelvis_y", "wrist_y"]
    first_phase: Literal["eccentric", "concentric"]
    dofs: list[str]                     # 근력 분배에 쓰는 자유도
    muscle_roles: dict[str, Role]       # data/exercises/<id>.json 에서 로드
    def metrics(self, motion, kinetics) -> dict: ...   # 상체 전경각, 무릎 전방 이동, 바 경로 편차 등
    def report_rules(self) -> list[Rule]: ...
```

| 운동 | 타깃 | 협력 | 보상(관찰 대상) | 핵심 관절 출력 |
|---|---|---|---|---|
| 백 스쿼트 | 대퇴사두근 | 둔근, 대내전근 | 척추기립근, 햄스트링 | 무릎 압축·전단, L5/S1 압축·전단 |
| 데드리프트 | 둔근, 햄스트링 | 대내전근, 대퇴사두근 | 척추기립근 | L5/S1 압축·전단, 고관절 모멘트 |
| 벤치프레스 | 대흉근 | 삼두근, 전면삼각근 | — | 어깨·팔꿈치 압축·전단 |
| OHP | 전면·중간삼각근 | 삼두근, 상부 대흉근 | 척추기립근(요추 신전 보상) | 어깨·팔꿈치, L5/S1 |

새 운동은 플러그인 클래스 1개 + JSON 1개를 추가하면 됩니다.

---

## 9. 리포트 (`core/reporting/`)

### 9.1 지표 (모두 계산값)
상체 전경각(최저점), 무릎 전방 이동(무릎–발끝 수평거리), 바 경로의 발 중앙 대비 수평 편차, 고관절/무릎 모멘트 비, L5/S1 모멘트 암(바·상체 COM → L5/S1 수평거리), 피크 압축·전단력, Rep 1 대비 마지막 Rep 변화(피로에 따른 기구학 변화), 잔여 액추에이터 사용률, COP 타당성.

### 9.2 규칙 기반 원인 분석
"좋다/나쁘다" 대신 **원인 → 기구학 → 역학 → 부하 분배** 순서의 문장을 템플릿으로 만듭니다. 템플릿의 빈칸은 전부 JSON 값으로만 채웁니다.

> 예: "Rep 4의 최저점 상체 전경각이 Rep 1보다 9.2° 커져(38.1° → 47.3°), L5/S1에 대한 하중 모멘트 암이 0.21 m → 0.27 m로 늘었습니다. 그 결과 척추기립근 부하 비율이 27% → 34%로 오르고 대퇴사두근 비율이 48% → 41%로 줄었으며, 피크 L5/S1 전단력 추정치는 612 N입니다(디스크 경사 1°당 ±28 N 민감)."

- **민감도(what-if)**: 최저점 자세에서 상체 전경각을 ±5° 바꾼 가상 자세를 같은 솔버로 다시 풀어 "전경각 5° 증가 시 L5/S1 전단 +X N, 척추기립근 비율 +Y %p"를 계산해 보여줍니다(정적 근사, 바벨이 발 중앙 위에 있도록 고관절 위치 보정).

### 9.3 LLM 보강 (선택)
- 환경변수(예: `ANTHROPIC_API_KEY`)가 있을 때만 켜짐. 입력 = 계산된 JSON, 출력 = 설명 문단.
- **숫자 가드**: 출력에서 숫자를 모두 뽑아 JSON 값(반올림 허용 범위)과 대조하고, 근거 없는 숫자가 하나라도 있으면 그 문단을 버리고 규칙 기반 리포트만 보여줍니다.
- 키가 없거나 호출이 실패해도 리포트는 완전합니다.

---

## 10. Streamlit UI (`app.py`)

- **사이드바**: 모드 선택(2D 영상 / 3D 파일), 운동, 중량(kg), 키(cm), 체중(kg), 바 위치, 원판 지름(기본 0.45 m), (벤치) 팔꿈치 벌림 각, 필터 설정(고급), 비율 정의 선택(토크 충격량 / 기계적 일), **데모 버튼**(합성 영상 / 합성 .trc·.mot).
- **상단 배너**: Mode A "정측면 90°에서 전신과 바벨(원판)이 모두 보이게, 카메라는 고정, 엉덩이 높이 권장". 분석 후 **진단 배지**: 측면 점수, yaw 편차, 캘리브레이션 방법·신뢰도, 정확도 등급(A–D).
- **결과 화면**
  - Mode A: 오버레이 영상(스켈레톤 + 관절 모멘트 원호 + 외부하중·관절력 벡터 + 실시간 압축/전단 수치 + 타깃 % 게이지). 브라우저 재생을 위해 H.264로 인코딩(`imageio-ffmpeg` 사용; OpenCV 기본 `mp4v`는 브라우저에서 재생 안 됨).
  - Mode B: Plotly 3D 스켈레톤·궤적 뷰어(프레임 슬라이더).
  - 공통: 부하 분배 차트(그룹·역할별 %, Rep 선택), Rep별 관절 모멘트·압축·전단 시계열(참고선 포함), 근육별 피크 인장력(N)·응력(kPa)·활성도 표, 리포트 문단, 가정·한계 펼침 패널, **JSON 다운로드**.
- 2D/3D 정확도 차이를 결과 상단에 표로 고정 표시:

| 항목 | 2D 간편 모드 | 3D 정밀 모드 |
|---|---|---|
| 운동학 | 단일 시상면 투영, 화면 밖 회전 오차 | 다중 카메라 3D |
| 지면반력 | 미측정 (top-down 추정, COP 검사) | 미측정(OpenCap) 또는 파일 제공 시 사용 |
| 좌우 차이 | 대칭 가정 | 좌우 분리 |
| 근육 파라미터 | 일반인 평균 PCSA·모멘트 암 | 동일 (모델 스케일링 시 일부 개인화) |

---

## 11. 합성 데모 데이터 (`core/synthetic/`)

- **순기구학 생성기**: 신장·체중으로 만든 평면 링크(발–정강이–대퇴–골반–상체–상완–전완)에 관절각 궤적(예: 스쿼트 무릎 0→110°→0°, 바벨이 발 중앙 위에 오도록 고관절·발목 각을 제약으로 계산)을 주어 정답 키포인트·바벨 위치를 만듭니다. **정답 역학도 같이 알 수 있으므로** E2E 정확도 검증에 씁니다.
- **2D 영상**: OpenCV로 막대 인형 + 원판(지름 0.45 m 비율) 렌더 → MP4 + 사이드카 JSON(정답 키포인트). 노이즈·결측 주입 옵션.
- **3D 픽스처**: 같은 동작을 좌우 마커(±Z)로 확장해 OpenCap 스타일 이름의 `.trc`와 `.mot` 작성. **3D 솔버를 평면 동작에 돌린 결과 = 2D 솔버 결과**(허용오차 내)를 교차검증 테스트로 둡니다.

---

## 12. 테스트·검증 계획

| 단계 | 테스트 | 합격 기준 |
|---|---|---|
| 2 | 정지 스쿼트·데드리프트 포즈: 관절 모멘트·순수 압축/전단 vs 손계산 | 상대오차 < 1% |
| 2 | 1자유도 2근육 정적 최적화 vs 해석해 | < 1% |
| 2 | 정지 포즈의 근육 부하 %(토크 충격량) vs 손계산 | < 1%p |
| 2 | 중량 2배: 모멘트 증가량 = ΔW × 바–관절 수평거리(선형), L5/S1 압축·전단 단조 증가 | 오차 < 1%, 방향 일치 |
| 2 | 상체 전경각 증가(바는 발 중앙 위 유지): L5/S1 모멘트·전단 증가, 척추기립근 % 증가, 대퇴사두근 % 감소 | 방향 일치 |
| 2 | 부호표 검증: 관절마다 "이 자세면 신전 모멘트 +" 케이스 | 부호 일치 |
| 2 | 동적: 등가속 수직 이동에서 외부하중 = m(g + a) | < 1% |
| 2 | 단진자 해석해(θ̈ = −g/L sinθ) vs Newton-Euler 모멘트 | < 1% |
| 2 | 필터·미분: 알려진 사인파의 속도·가속도 | < 2% (끝 구간 제외) |
| 2 | 부하 비율 합 = 100%, 정지 시 일 기반 비율 "해당 없음" | 정확 |
| 3 | 합성 영상 E2E (GroundTruth 백엔드, 노이즈 포함): Rep 수, 피크 무릎 모멘트 | Rep 정확, 피크 오차 < 5% |
| 3 | 측면 점수: 합성 yaw 0°/15°/30° 투영 → 점수 단조 감소, δ 추정 오차 < 3° | |
| 3 | 캘리브레이션: 원판·신장 스케일 복원 | < 2% |
| 4 | .trc/.mot/.sto 파서: 쓰기→읽기 왕복, mm→m, inDegrees 처리, 빈 줄 유무 | 정확 |
| 4 | 3D 솔버(평면 동작) vs 2D 솔버 | < 1% |
| 4 | ID/SO .sto 매핑: 부호·이름 매핑, 하이브리드 소스 표기 | 정확 |
| 4 | opensim 미설치 환경에서 전체 테스트 통과 | 필수 |

`tests/hand_calcs.py`는 솔버 코드를 import하지 않고 처음부터 따로 씁니다(같은 버그가 양쪽에 들어가는 것을 막기 위해).

---

## 13. 주요 가정과 한계 (UI·리포트에 그대로 노출)

1. 분절은 강체, 관절은 2D에선 핀 조인트, 3D에선 구면 조인트.
2. 인체측정·근육 파라미터는 일반 성인 평균값(Winter, OpenSim 모델, 문헌). 개인 PCSA 차이는 ±20% 이상일 수 있음.
3. 2D: 좌우 대칭, 시상면 밖 동작 무시, L5/S1 위치는 키포인트 기반 근사, 요추 곡률 미반영(전단력 민감).
4. 지면반력은 측정하지 않음 — top-down으로 피해 가며, 계산된 COP의 타당성만 검사.
5. 정적 최적화는 공동수축(co-contraction)을 과소평가하는 경향이 알려져 있음 → 접촉 압축력은 하한 쪽 추정일 수 있음.
6. 근육 힘–길이–속도 관계는 1차 버전에서 미반영(F_max 상수). 2차 확장 후보.
7. 바벨은 질점, 바 휨·원판 진동 무시.

---

## 14. 의존성 계획

로컬 환경: **Windows 11, Python 3.13.14**, 설치된 과학 패키지 없음. 아래 버전은 2026-11-29에 `pip index versions`로 이 PC(Python 3.13)에서 설치 가능함을 확인했습니다.

**requirements.txt (필수)**

| 패키지 | 범위 | 확인된 최신 | 용도 |
|---|---|---|---|
| numpy | ≥2.2 | 2.5.5 | 수치 계산 |
| scipy | ≥1.14 | 1.18.1 | 필터, 최적화, 피크 검출 |
| pydantic | ≥2.9,<3 | 2.14.4 | 스키마 |
| pandas | ≥2.2 | (설치 시 확인) | 표, CSV |
| mediapipe | ≥0.10.30 | 1.2.3 | 포즈 추정 (Tasks API) |
| opencv-python | ≥4.10 | 5.1.0.95 | 영상 I/O, 원 검출, 렌더 |
| imageio-ffmpeg | ≥0.5 | (설치 시 확인) | 브라우저용 H.264 인코딩 |
| plotly | ≥6 | 7.2.0 | 차트, 3D 뷰어 |
| streamlit | ≥1.40 | 1.67.0 | UI |
| pytest | ≥8 | 9.2.0 | 테스트 |

**requirements-optional.txt**: `opensim==4.6`(cp313 wheel 있음, pip 설치 가능), `ultralytics`(YOLO-Pose, torch 포함 대용량), `anthropic`(LLM 보강).

**설치 시 주의**
- mediapipe가 `opencv-contrib-python`을 같이 설치하면 `opencv-python`과 `cv2`가 겹칩니다 → 설치 후 확인해서 하나만 남깁니다.
- MediaPipe `.task` 모델 파일(lite/full/heavy, Google 저장소)은 3단계에서 **다운로드 전에 파일명·출처·크기를 알려드리고 승인**받습니다.
- 프로젝트 폴더 안에 `.venv` 가상환경을 만들어 시스템 Python을 건드리지 않습니다.

---

## 15. 단계별 진행 계획

| 단계 | 산출물 | 완료 조건 |
|---|---|---|
| **1 (현재)** | DESIGN.md, requirements 파일 | 사용자 승인 |
| 2 | `.venv`, `core/constants.py`, `schemas.py`, `biomechanics/*`(2D), `data/*.json`(출처 대조 완료), `tests/hand_calcs.py`, `tests/test_physics.py` | §12의 2단계 테스트 전부 통과 |
| 3 | `vision/*`, `synthetic/*`(2D), `exercises/*`, `reporting/*`, `app.py` | 합성 영상 E2E 통과, Streamlit 실행 확인(브라우저에서 데모 동작) |
| 4 | `adapters/*`, 3D 솔버, 합성 `.trc/.mot` 픽스처, 3D 뷰어 | 전체 테스트 통과(opensim 없이), 3D 데모 동작 |

## 15-1. 구현 결과와 설계 대비 변경점 (2~4단계, 2026-11-29)

| 항목 | 설계안 | 구현 | 이유 |
|---|---|---|---|
| 2D 역동역학 | 분절별 재귀 Newton-Euler | 관절마다 자유단 쪽 몸체 집합을 자른 자유물체 방정식 | 수학적으로 같은 식이고, 2D 좌우 합산 모델·닫힌 고리(스쿼트 팔) 처리가 단순해짐 |
| 전단 부호 | 근위가 원위를 미는 방향 | 수동 구조물이 버틸 **하중** 기준(문헌 관례) | §3.5 |
| 부하 비율 | 근육 값 그대로 합산 | **전신 기준 가중**(사지 ×2) | 척추기립근(좌우 합)과 한쪽 사지 근육의 기준 불일치로 척추기립근이 약 2배 부풀었음 |
| 필터 차단 주파수 | 6 Hz | **4 Hz** | §5.5 합성 영상 검증 |
| 3D 관성 | Dumas 2007 텐서 | Winter 막대 모델(장축 회전 무시) | 2D·3D 가 같은 인체 모델을 공유 → 평면 동작에서 두 솔버가 1% 이내로 일치하는 교차검증 가능 |
| 3D 지면반력 분배 | 지렛대 법칙으로 고관절 하중 분배 | 전신 합 → **추정 지면반력**을 결합 COM 좌우 위치로 양발에 분배 → 하지는 발에서 bottom-up | 합력·합모멘트가 정확히 보존되고 대칭이면 2D 와 같아짐 |
| 3D 바벨 하중 | 손에 1/2 | 손에 1/2, **각 손의 그립 위치(좌우)에** 작용 | 바 중심에 두면 팔 모멘트가 좌우축 밖 성분으로 오염됨(테스트로 발견) |
| MediaPipe 모델 로드 | 파일 경로 | **바이트 버퍼** | MediaPipe C 라이브러리가 한글 경로를 열지 못함(실측) |
| .osim 로드 (재추출 도구) | 파일 경로 | ASCII 임시 폴더로 복사 후 로드 | OpenSim C++ 도 한글 경로를 열지 못함(실측) |
| 근력 → 접촉력 | F_i 그대로 | **전달비 k_i(θ)** 곱함 | 모델의 유효 모멘트 암(슬개골 기구 포함)과 고정 관절 중심 자유물체도를 일치시킴 (§6.5) |

**발견해서 고친 문제**: 합성 동작의 COM 이 뒤꿈치 뒤로 가는 비물리적 자세(→ 프레임마다 균형 맞춤), 원판 테두리 렌더링으로 지름 +3.6%, 합성 스쿼트 팔 IK 의 상완 길이 오류, 데모 영상 파일명 충돌, data JSON 캐시가 실행 중 서버에 반영되지 않던 문제.

**아직 검증되지 않은 것 (사용자 확인 필요)**
1. 근육 파라미터: 하지(11)·요추(2)·어깨/팔꿈치(7) **전체 20개 근육을 OpenSim 모델에서 재추출 완료**(`status: model`, §6.4 재추출 결과). 벤치(어깨 0.1%, 팔꿈치 0.1%)와 OHP(어깨 3.4%, 팔꿈치 0.3%)는 모두 5% 이하로 내려왔다. 다만 일반 성인(50백분위 남성) 활성 근력만의 한계로 고중량 140 kg 데드리프트 L5/S1 reserve 16.9%(용량 405 Nm < 요구 602 Nm, 수동 근막·인대·복압 및 개인 근비대 미반영)와 깊은 스쿼트(고관절 굴곡 > 120°) 고관절 reserve 5.3% 는 남는다.
2. 실제 사람 영상에서의 MediaPipe 키포인트 품질과 측면 점수 기준값.
3. 실제 OpenCap 출력 파일의 열 이름·단위. (좌표·관절·근육 이름과 좌표 + 방향은 OpenCap 기본 모델 LaiUhlrich2022.osim 으로 확인 완료. 이 모델 파일에는 마커가 없어 마커 이름은 미확인.)
4. Harrington(2007) 회귀 계수(기억값, 원문 대조 필요).

## 15-2. 2026-11-29 저녁: 초·중급자 관점 점검과 물리 수정

**물리 수정**
1. **벤치 어깨 모멘트 암 축 혼동**: `moment_arm_matrix` 가 수평내전 테이블(x축 = MoBL elv_angle)을 측면 굴곡각 φ 로 읽어
   r_eff = r_flex cos f + r_hadd sin f 를 만들었다 → 전면삼각근 용량 과대(벤치 reserve 0.1% 는 이 오류의 결과).
   → `(φ, f)` 로 실제 3D 팔 자세를 만들고(`flare_pose_deg`) GH 를 가로지르는 경로 구간의 **기하 모멘트 암 벡터**를 뽑는다
   (z = 굴곡, y = 수평내전). `shoulder_flare_table`, `shoulder_hadd_flare_table`.
2. **MoBL `shoulder1_r2_con` 오염**: 시상면 테이블을 `computeMomentArm(shoulder_elv)` 로 뽑으면 거상에 결합된 축회전 때문에
   대흉근·광배근(강한 내회전근)에 회전 모멘트 암이 섞였다(전달비 0.5~1.5 로 드러남) → 기하 모멘트 암으로 교체, 전달비 1.
3. **대흉근 분리**: 쇄골두(PECM1)·흉골+늑골두(PECM2+3)는 시상면 작용 부호가 반대라 합치면 상쇄 → 두 근육으로 분리.
4. **벤치 수평내전 자유도 추가**: 측면 영상이 못 보는 그립 폭 방향 모멘트
   M_hadd = Σ (L_상완 sin f) · m_i (g + a_y)  (전완 수직 가정, 몸통 수평) 를 정적 최적화에 `shoulder_hadd` 로 넣는다.
   2D·3D 모두 같은 가정 → 교차검증 1% 유지. 대흉근 비중 11% → 22~30%(합성 데모). 삼두근은 전완 수직이면 팔꿈치 모멘트 ≈ 0 이라 여전히 작다(한계).
5. **신뢰도 지표**: 관절별 reserve 최댓값 대신 전체 합 Σ∫|R|/Σ∫|τ| (`reserve_overall`). 모멘트가 작은 관절(벤치 팔꿈치 13 Nm)의 비율이 60% 로 튀는 것을 막는다.
   25% 초과 또는 yaw ≥ 20° 면 'poor' → 빨간 배너 + 근육 비율 흐리게.

**초·중급자용 표현·화면**
- 역할 이름: 보상근 → **안정근**(많이 쓰였다고 자세가 나쁘다는 뜻이 아님), 균형근 → 길항근.
- 구간 이름: 이완/수축 → **내릴 때(신장성)/올릴 때(단축성)**. 내릴 때 근육은 이완하지 않는다.
- 요약 지표: 토크 충격량은 버틴 시간까지 세서 스쿼트에서 종아리·척추기립근이 앞허벅지와 비슷하게 나온다(22%/22%/23%) →
  '힘을 낸 근육'은 **기계적 일** 기준(스쿼트 앞허벅지 49%, 엉덩이 23%), '자세를 버틴 근육'은 안정근의 토크 충격량으로 분리.
- 관절 압축력 체중 배수는 요약 문장에서 빼고 상세 패널로(측정값이 아닌 추정치를 겁주듯 보여 주지 않음).
- **자세 체크** 카드(`core/reporting/form_check.py`): 측정값 + 공개된 판정 기준 + 일반 코칭 큐.
- 바벨 로우 종목 추가(데드리프트와 같은 사슬, 후면삼각근 DELT3 추가). 승모근·능형근 없음.

**실제 영상**: `samples/real/` (Wikimedia Commons·Pixabay 공개 라이선스, `SOURCES.json` 에 출처·정답). 사선 6/6 경고, 측면 바벨로우 반복 수 13/13.
Pexels 는 봇 차단(Cloudflare)으로 사용하지 않음. 정측면 3대 운동 실제 영상은 여전히 부족.

## 15-3. 2026-11-30: AI 코치 (로컬 LLM 에이전트, 데모)

- `pages/1_AI_코치.py` + `core/coach/`. 기존 `app.py` 는 그대로, `history.save_workout_record` 에 `form_check`·`quality_level` 저장만 추가.
- LLM: Ollama 로컬(`qwen3.5:4b` 우선, GTX 1060 6GB 기준, `think: false`). 표준 라이브러리 urllib 로 `/api/chat` tool calling.
- 9.3 의 원칙을 에이전트로 확장: LLM 은 도구만 부르고 숫자는 `program.py`(선형 증량·디로드·Epley e1RM)와 기존 분석 결과가 만든다.
  숫자 가드(근거 없는 숫자 → 계산 결과 문장으로 교체), 쓰기 요청 안전망(도구 미호출 시 규칙으로 저장), LLM 실패 시 규칙 기반 코치.
- 영상 → 루틴 연결: 최근 21일 영상의 자세 체크에 '확인'이 있으면 증량 보류(`hold_form`) + 코칭 큐, 신뢰도 'poor' 면 판단에 쓰지 않음.
- 데모 데이터: 가상 3주 기록(`source='demo'`) + 합성 스쿼트 영상을 실제 파이프라인으로 분석한 1건.
- 테스트 `tests/test_coach.py`.

## 16. 결정이 필요한 부분 (사용자 확인 요청)

1. **프레스 종목**: 벤치프레스와 OHP를 **둘 다** 플러그인으로 구현할 계획입니다(공통 상지 체인이라 추가 비용이 작음). 하나만 원하시면 알려 주세요.
2. **부하 비율 기본 정의**: 기본을 "토크 충격량 기여도"(정지 자세에서도 정의됨)로 하고 "기계적 일"은 선택으로 둡니다.
3. **근육 파라미터 출처 우선순위**: OpenSim Rajagopal/LaiUhlrich 모델 값을 1순위로 둡니다(opensim 4.6 pip 설치 가능). 모델 파일(.osim) 다운로드가 필요하면 그때 승인 요청합니다.
