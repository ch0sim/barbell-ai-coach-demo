# 의존성·파일 포맷 조사 메모 (2026-11-29)

출처: Gemini 웹 검색 답변 + `pip index versions` (Python 3.13 / Windows 기준 직접 조회)

## PyPI 조회 결과 (Python 3.13 Windows에서 설치 가능한 최신 버전)
| 패키지 | 버전 |
|---|---|
| mediapipe | 1.2.3 |
| opencv-python | 5.1.0.95 |
| numpy | 2.5.5 |
| scipy | 1.18.1 |
| streamlit | 1.67.0 |
| plotly | 7.2.0 |
| pydantic | 2.14.4 |
| ultralytics | 8.4.220 |
| opensim | 4.6 (cp313 win_amd64 wheel) |
| pytest | 9.2.0 |

## Gemini 조사 요약 (교차확인 필요 표시 유지)
- mediapipe: 0.10.30~0.10.31부터 `mp.solutions` (레거시 Pose) 삭제 → Tasks API `mediapipe.tasks.python.vision.PoseLandmarker` 사용 필수.
  - `.task` 모델 파일은 패키지에 없음. 별도 다운로드:
    - lite:  https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task
    - full:  https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task
    - heavy: https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task
- opensim: 4.6부터 PyPI 공식 배포 (`pip install opensim`). 4.5 이하는 conda 전용이었음.
- OpenCap 세션 폴더: `sessionMetadata.yaml`, `CalibrationImages/`, `Videos/Cam*/`, `MarkerData/*.trc`, `OpenSimData/Kinematics/*.mot`, (`OpenSimData/Dynamics/`), 모델 파일 경로는 **확인 안 됨**.
- .trc 마커: `r.ASIS_study`, `L.ASIS_study`, `r.PSIS_study`, `L.PSIS_study`, `r_knee_study`, `L_knee_study`, `r_mknee_study`, `L_mknee_study`, `r_ankle_study` … (대소문자·구분자 혼용) + 비디오 키포인트 `Neck`, `RShoulder`, `LShoulder`, `RHip`, `LHip`, `RKnee` … 전체 목록 **확인 안 됨** → 파서는 별칭(alias) 테이블 + 퍼지 매칭으로 대응.
- .mot 열: `time`, `pelvis_tilt/list/rotation/tx/ty/tz`, `hip_flexion_r`, `hip_adduction_r`, `hip_rotation_r`, `knee_angle_r`, `ankle_angle_r`, `lumbar_extension/bending/rotation` … 각도 단위 deg, 병진 m.
- 헤더: .trc = 5행 헤더(+선택적 빈 줄), .mot/.sto = `endheader` 이전 key=value (`inDegrees=yes|no`, `nRows`, `nColumns`), 그 다음 줄이 열 이름.

## 설계에 반영한 결론
1. Python 3.13 + venv 하나로 전부 설치 가능 (conda 불필요).
2. MediaPipe는 Tasks API 전용으로 구현. 모델 `.task` 파일 다운로드(약 수 MB)는 3단계에서 사용자 승인 후 진행.
3. mediapipe가 `opencv-contrib-python`을 의존성으로 끌고 올 경우 `opencv-python`과 cv2 충돌 가능 → 설치 시 확인하고 하나만 남김.
