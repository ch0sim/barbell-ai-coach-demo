# 어깨·요추 근육용 OpenSim 모델 조사 (2026-11-29)

조사: Gemini(후보 목록·논문) + Claude(배포 페이지·파일 크기·로그인 여부 직접 확인).
공식 GitHub(opensim-org/opensim-models)에는 상지·요추 근육 모델이 없음. 원저자 공식 GitHub 미러도 확인 안 됨.
아래는 모두 SimTK 배포이고, **다운로드에 SimTK 무료 계정 로그인이 필요**함
(비로그인 요청은 로그인 페이지로 리다이렉트됨, 확인 완료). 다운로드 전 라이선스 동의 화면이 있을 수 있음(로그인 후 확인 필요).

## 요추 (척추기립근·다열근·복근)

| 추천 | 모델 | 논문 | 파일 (SimTK 표시 크기) | 페이지 |
|---|---|---|---|---|
| ★ 1순위 | Lifting Full-Body (LFB) | Beaucage-Gauvreau et al. 2019 | `LFB_model.osim` (922 KB) | https://simtk.org/projects/lfbmodel |
| 대안 | Full-Body Lumbar Spine (FBLS) | Raabe & Chaudhari 2016 | `FBLSmodel.osim` (약 1 MB) | https://simtk.org/projects/fullbodylumbar |
| 대안 | Lumbar Spine | Christophy et al. 2012 | `Lumbar_C_210.osim` (686 KB) | https://simtk.org/projects/lumbarspine |
| 참고 | Thoracolumbar spine & rib cage | Bruno et al. 2015 | `Fullbody_TLModels_v2.0_OS4x.zip` (13 MB) | https://simtk.org/projects/spine_ribcage |

LFB 를 1순위로 고른 이유: 들어올리기(리프팅) 동작용으로 만든 전신 모델이고 요추 근육 다발 238개(Christophy 기반) 포함 → 데드리프트·스쿼트 L5/S1 에 가장 가까움.

## 어깨 (대흉근·삼각근 전/중/후·광배근)

| 추천 | 모델 | 논문 | 파일 (SimTK 표시 크기) | 페이지 |
|---|---|---|---|---|
| ★ 1순위 | MoBL-ARMS Dynamic Upper Limb (OpenSim 4.1) | Saul et al. 2015 (Holzbaur 2005 근육 경로 기반) | `MobL_ARMS_OpenSim41_unimanual_tutorial.zip` (63 MB, 안의 .osim 만 사용) | https://simtk.org/projects/upexdyn |
| 대안 | Upper Extremity Kinematic Model | Holzbaur et al. 2005 | `UpperExtremityModel.zip` (2 MB, OpenSim 2.x 이전 형식일 수 있음 — 4.x 변환 확인 필요) | https://simtk.org/projects/up-ext-model |

## 받은 뒤 할 일
- `tools/derive_anatomy_from_osim.py` 에 모델별 근육 매핑 추가: 요추(L5/S1 굴곡·신전 좌표, 척추기립근·다열근·요방형근 → erector_spinae, 복직근·복사근 → abdominals), 어깨(시상면 굴곡 + 벤치용 수평내전 모멘트 암).
- 요추 모델은 척추 분절이 여러 개라 L5/S1 좌표 하나만 움직여 모멘트 암을 계산하고, 단일 등가근 모델과 비교 후 적용.

## 실제 채택 파일 및 재추출 결과 (2026-11-29, 비-SimTK 공개 GitHub 대안)

SimTK 신규 계정 승인 대기(48시간)로 인해, 원 1순위 모델(LFB, MoBL-ARMS 4.1)과 동일한 파라미터를 공개 라이선스로 배포하는 GitHub 저장소에서 OpenSim 4.x 모델을 확보해 적용했다.

| 용도 | 실제 사용 파일 (`models/osim/`) | 크기 | 출처 (GitHub) | 라이선스 |
|---|---|---|---|---|
| 요추 | `Model_Pose2Sim_muscles_flex.osim` | 2,138.7 KB | https://github.com/perfanalytics/pose2sim (`Pose2Sim/OpenSim_Setup/Model_Pose2Sim_muscles_flex.osim`, Beaucage-Gauvreau 2019 LFB 기반) | BSD-3-Clause |
| 어깨·상지 | `MOBL_ARMS_41.osim` | 847.9 KB | https://github.com/CEINMS-RT/UpperLimbModel (`MOBL_ARMS_41.osim`, Saul 2015 MoBL-ARMS 4.1 미스케일 원본; 독립 미러 `Menthy-Denayer/.../MOBL_ARMS_41_base.osim` 과 전 근육 Fmax 0 차이 확인) | Apache-2.0 |

### 주요 결과 요약
- **요추 (`erector_spinae`, `rectus_abdominis`)**: L5/S1 결합 제약 해제 단일 관절 `computeMomentArm`(기하 모멘트 암과 0.1 mm 이내 일치, 전달비 1.000). `erector_spinae` 는 L5/S1 횡단 96다발(`IL_` 24 + `LTpL_` 10 + `LTpT_` 24 + `MF_` 38, `F_max = 10,811.3 N`, `r(0°) = +3.75 cm`, `β(0°) = -8.3°`), `rectus_abdominis` 는 2다발(`1,324.0 N`, `r(0°) = -6.95 cm`). 요방형근(`QL`, `r = +0.9 cm`)과 복사근(`EO`/`IO`, 가상 `Abdomen` 경유 다발 존재)은 제외.
- **어깨·팔꿈치 (`MOBL_ARMS_41.osim` 단일 통일)**: `pectoralis_major` 1,600.7 N, `anterior_deltoid` 1,218.9 N, `middle_deltoid` 1,103.5 N, `latissimus_dorsi` 797.0 N, `triceps` 2,206.8 N, `biceps` 841.9 N, `brachialis` 1,177.4 N. 견갑 결합 자세에서 견갑 제약 해제 후 순수 GH 모멘트 암 추출, `shoulder_hadd` 는 `shoulder_elv = 90°` 에서 `shoulder1_r2_con` 해제 후 순수 수평내전(+) 모멘트 암 추출.
- **reserve 변화**: 벤치 어깨 16.0 → 0.1%, 팔꿈치 22.2 → 0.1%; OHP 어깨 21.2 → 3.4%, 팔꿈치 36.3 → 0.3%; 데드리프트 L5/S1 14.0 → 16.9%(50백분위 모델 활성 용량 405 Nm < 요구 602 Nm). 전체 기준/결과 JSON 은 `작업중/reserve_baseline_2026-11-29.json` 과 `작업중/reserve_after_2026-11-29.json` 에 보관.
