# 작업 지시: 어깨·요추 근육 파라미터를 OpenSim 모델에서 재추출

모든 보고와 설명은 **한국어**로 해 주세요.

## 0. 프로젝트 한 줄 소개

운동 영상(2D) 또는 OpenCap/OpenSim 3D 데이터 + 중량 → 관절 토크·압축·전단, 근육 인장력·응력,
타깃/협력/보상근 부하 비율을 계산하는 Streamlit 앱.

- 위치: `C:\Users\User\Desktop\클로드\코딩\biomech_load_analyzer\`
- 가상환경: `.venv` (Python 3.13). opensim 4.6 이 이미 설치되어 있음
- 앱 실행: `.\.venv\Scripts\streamlit.exe run app.py`
- 테스트: `.\.venv\Scripts\python.exe -m pytest` (현재 87개 전부 통과)
- 설계 문서: `DESIGN.md`. 특히 §3.4 부호, §6.4 근력 분배, §6.5 접촉력, §15-1 미검증 항목을 먼저 읽을 것

## 1. 배경: 지금까지 된 것

- `tools/derive_anatomy_from_osim.py` 가 OpenSim 모델에서 근육 값을 뽑아 `data/anatomy_params.json` 을 갱신한다.
  - 입력 모델은 `models/osim/LaiUhlrich2022.osim`(하지), `models/osim/arm26.osim`(팔꿈치).
  - 하지·팔꿈치 근육 14개는 이미 교체됐다(`"pcsa_status": "model"`).
- **남은 문제**: 어깨 근육(대흉근·삼각근·광배근)과 요추 근육(척추기립근·복직근)은 두 모델에 없다. 그래서 아직 문헌 경향 기반 초기값(`unverified`)이다.
- 그 결과 근육 모델이 감당하지 못하는 토크 비율(reserve)이 크다. 5% 를 넘으면 신뢰도가 낮은 것으로 본다.

  | 합성 데모 | 관절 | reserve |
  |---|---|---|
  | 140 kg 데드리프트 | L5/S1 | 14% |
  | 60 kg 벤치프레스 | 어깨 | 16% |
  | 60 kg 벤치프레스 | 팔꿈치 | 22% |
  | 40 kg OHP | 어깨 | 21% |
  | 40 kg OHP | 팔꿈치 | 36% |

- 기준값 전체는 `작업중/reserve_baseline_2026-11-29.json` 에 있다.
- 비교 스크립트: `.\.venv\Scripts\python.exe tools\compare_reserves.py`

## 2. 해야 할 일

### 2-1. 모델 파일 받기 (사용자 SimTK 로그인 필요)

SimTK(simtk.org)는 로그인해야 다운로드된다. 사용자가 브라우저에서 직접 로그인해야 하고, 비밀번호는 다루지 말 것.
다운로드 전 라이선스 동의 화면이 나오면 내용을 사용자에게 보여 주고 동의를 받을 것.

| 용도 | 파일 (SimTK 표시 크기) | 다운로드 페이지 |
|---|---|---|
| 요추 | `LFB_model.osim` (922 KB) — Lifting Full-Body, Beaucage-Gauvreau et al. 2019 | https://simtk.org/frs/?group_id=1661 |
| 어깨 | `MobL_ARMS_OpenSim41_unimanual_tutorial.zip` (63 MB) — MoBL-ARMS, Saul et al. 2015 | https://simtk.org/frs/?group_id=657 |

- 받은 파일은 다음 순서로 처리한다.
  1. 압축은 **새 빈 폴더(ASCII 경로, 예: `%TEMP%\mobl_zip`)** 에 푼다.
  2. 그 안의 `.osim` 하나만 `models/osim/` 로 복사한다. OpenSim 4.x 형식인 `MOBL_ARMS_fixed_41.osim` 계열이 예상되는데, 실제 이름은 압축을 열어 확인할 것.
  3. zip 안의 스크립트·실행 파일은 실행하지 말 것.
- 위 두 파일 말고 다른 파일을 받아야 하면 먼저 사용자에게 파일명·출처·크기를 말하고 허락을 받을 것.
- 대안 후보와 조사 내용은 `작업중/osim_어깨_요추_모델_조사.md` 에 있다.

### 2-2. 모델 구조 먼저 확인 (추측 금지)

좌표·근육·관절 이름은 **반드시 모델을 열어서 확인**한 뒤 코드에 쓴다. 기억이나 추측으로 이름을 쓰지 말 것.
`derive_anatomy_from_osim.py` 의 `Model` 클래스를 재사용하면 된다(아래 주의사항 참고).
- 확인할 것: 좌표 이름·범위, 좌표 결합 제약(CoordinateCouplerConstraint), 근육 이름·max_isometric_force, 몸체 트리.
- **요추(LFB)**:
  - L5/S1 굴곡·신전 좌표가 독립 좌표인지, 아니면 하나의 요추 좌표에 여러 분절이 결합된 구조인지 확인할 것.
  - 결합 구조면 그 좌표에 대한 `computeMomentArm` 은 여러 분절의 합이 된다. 이때는 L5/S1 관절 하나에 대한 모멘트 암을 따로 구해야 한다.
  - 방법은 둘 중 하나다: L5/S1 좌표만 직접 움직이거나, 관절을 가로지르는 경로 구간의 기하 모멘트 암을 쓴다. 기하 방식은 이미 `transmission` 계산에 들어 있다.
  - 어느 방법을 썼는지 JSON `source` 에 적을 것.
- **어깨(MoBL-ARMS)**:
  - 좌표(예상: `elv_angle`, `shoulder_elv`, `shoulder_rot`)와 견갑·쇄골 결합 제약을 확인할 것.
  - 시상면 굴곡이 되는 `elv_angle` 값은 기하로 확인할 것: 팔꿈치가 앞(+x)으로 가는지 본다.

### 2-3. `tools/derive_anatomy_from_osim.py` 확장

기존 구조(`LOWER_MUSCLES`/`LOWER_JOINTS`, `derive()`, `main()` 의 JSON 기록)를 그대로 따라 모델 두 개를 추가한다.

| 내부 근육 (JSON 키, 이름 유지) | 근육군(group, 유지) | 넣을 다발 | 관절 |
|---|---|---|---|
| `erector_spinae` | erectors | L5/S1 을 가로지르는 척추기립근(장늑근·최장근)·다열근 다발, 좌우 합 (요방형근 포함 여부는 판단 후 기록) | l5s1 |
| `rectus_abdominis` | abdominals | 복직근 (+ 복사근을 넣을지 판단 후 기록), 좌우 합 | l5s1 |
| `pectoralis_major` | pectorals | 대흉근 다발 전부 | shoulder, shoulder_hadd |
| `anterior_deltoid` | anterior_deltoid | 삼각근 전부 | shoulder, shoulder_hadd |
| `middle_deltoid` | lateral_deltoid | 삼각근 중부 | shoulder, shoulder_hadd |
| `latissimus_dorsi` | lats | 광배근 다발 전부 | shoulder, shoulder_hadd |

- 후면삼각근을 추가하려면 새 근육 `posterior_deltoid` 와 새 근육군을 만들어야 한다. 그때는 다음을 같이 고칠 것.
  - `core/reporting/analyzer.py` 의 `GROUP_KO` 에 한글 이름 추가
  - `data/exercises/*.json` 의 `group_roles` 에 역할 추가
- 규약 (`data/anatomy_params.json` 의 `_doc`, DESIGN §3.4):
  - **모멘트 암 부호**: 해부학 + 모멘트를 만들면 +. L5/S1 은 신전 +, 어깨는 굴곡 +.
  - **`shoulder_hadd`**: 벤치프레스 2D 의 팔꿈치 벌림 투영에 쓴다(`core/biomechanics/muscle_solver.py` `moment_arm_matrix`). 어깨 90° 굴곡 자세에서 **수평내전 +** 로 계산할 것.
  - **각도 x축**: l5s1 = 굴곡(deg), shoulder = 굴곡(deg). 범위 밖은 끝값을 유지한다.
  - **작용선 `line_of_action_deg`**: 원위 분절을 당기는 힘과 "근위 방향 장축" 사이 각이고, + = 전방.
    - L5/S1 의 기준축은 몸통축(L5/S1 → 어깨 방향)이다.
    - 어깨의 기준축은 상완 장축이다.
  - **전달비 `transmission`**: 기존과 같은 방식으로 계산하고 0.5~1.5 로 제한한다.
- **좌우 합 근육** (`"bilateral": true`):
  - erector_spinae 와 rectus_abdominis 는 좌우 합이다. F_max = 양쪽 다발 합, 모멘트 암 = F_max 가중 평균.
  - 3D 파이프라인(`core/pipeline_3d.py` `sided_muscles`)은 bilateral 근육을 복제하지 않는다.
- **비장력**:
  - 등가 PCSA = F_max / 60 N/cm² 로 통일한다.
  - erector_spinae 의 기존 `specific_tension_n_per_cm2: 100` 덮어쓰기는 모델 값으로 바꿀 때 제거한다.
- 장두가 어깨를 가로지르는 삼두·이두는 arm26 값을 유지해도 된다. MoBL 로 바꾸면 그 이유를 기록할 것.
- 모델에서 뽑은 항목은 `"pcsa_status": "model"`, 각 테이블 `"status": "model"`, `"source"` 에 모델 파일명과 방법을 적을 것.
- `_derived_from_osim.models` 에 새 모델 출처 URL을 추가할 것.
- `data/opensim_maps.json` 의 `muscles` 는 Static Optimization 결과 매핑용이다. 새 모델 다발 이름은 OpenCap 출력과 관계없으므로 추가하지 않아도 된다.

### 2-4. 검증

1. 교체 전 기준값은 `작업중/reserve_baseline_2026-11-29.json` 이다. 교체 후 `tools/compare_reserves.py` 를 실행해 비교표를 만들 것.
   - 비교 항목: reserve, 관절 피크 모멘트·압축·전단, 근육군 비율, 최대 활성도.
2. 변화가 크면 원인을 수치로 설명할 것. 특히 L5/S1 압축·전단과 어깨 전단이 대상이다.
   - 예: 모멘트 암 x F_max 용량, 작용선 각도.
   - 문헌과 비교할 때는 출처를 함께 적고, 확인 못 한 것은 "미확인"이라고 쓸 것.
3. `tests/test_anatomy_params.py` 를 갱신할 것.
   - 새 모델 근육을 `expected` 집합과 부호 테스트에 추가한다: erector_spinae l5s1 +, rectus_abdominis l5s1 −, pectoralis_major shoulder +, latissimus_dorsi shoulder −.
   - `test_json_reproducible_from_osim` 이 새 모델까지 다시 뽑아 비교하도록 바꾼다. 모델 파일이 없으면 skip 한다.
4. 전체 테스트를 통과시킬 것. 기존 87개 + 추가분.
5. Streamlit 앱을 재시작해 확인할 것. 모듈이 캐시되므로 반드시 재시작해야 한다.
   - 2D 데모와 3D 데모("합성 .trc/.mot 데모로 분석")가 오류 없이 도는지 브라우저로 확인한다.

### 2-5. 문서 갱신

- `DESIGN.md`
  - §6.4 "재추출 결과" 문단에 새 모델과 전후 비교를 추가한다.
  - §15-1 "아직 검증되지 않은 것" 1번을 갱신한다.
- `README.md`: "알아 둘 한계", "근육 파라미터 재추출" 절을 갱신한다.
- `app.py`: "근육 파라미터 상태" 문구에서 어깨·요추가 아직 unverified 라는 설명을 고친다.
- `작업중/osim_어깨_요추_모델_조사.md`: 실제로 쓴 파일명과 결과를 추가한다.

## 3. 꼭 지킬 것

- **숫자를 지어내지 말 것.** 모든 근육 값은 모델에서 계산하거나 출처가 있는 값이어야 한다. 앱의 원칙이 "AI 가 숫자를 지어내지 않는다"이다.
- **OpenSim C++ 와 MediaPipe 는 한글 경로("클로드")의 파일을 열지 못한다.**
  - `Model` 클래스가 이미 ASCII 임시 폴더로 복사해서 연다. 새 코드도 이 클래스를 쓸 것.
  - `opensim.Model("C:\\Users\\User\\Desktop\\클로드\\...")` 처럼 직접 열면 "Cannot open file" 오류가 난다.
- 모델의 `.vtp` 형상 파일 누락 경고는 무시해도 된다.
- 기존 공개 인터페이스(근육 JSON 키 이름, 근육군 이름, `MuscleModel` 필드)는 유지할 것. 바꾸면 리포트·차트·3D 매핑이 깨진다.
- 정적 최적화는 힘-길이·힘-속도 관계를 쓰지 않는다(F_max 고정). 이 가정은 바꾸지 말 것.
- `.venv` 의 패키지를 새로 설치·업그레이드해야 하면 먼저 사용자에게 물을 것.
- git 저장소가 아니므로, 큰 변경 전에 `data/anatomy_params.json` 백업을 `작업중/` 에 남길 것.

## 4. 끝나면 보고할 것 (한국어, 짧게)

- 받은 파일(이름·크기·출처)과 실제로 쓴 `.osim`
- 근육별 F_max·모멘트 암 요약, 다발 구성
- reserve 전후 비교표(4개 데모), 크게 바뀐 접촉력과 그 이유
- 테스트 결과(통과 개수), 앱 확인 결과
- 확인 못 한 것, 사용자가 결정할 것
