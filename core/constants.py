"""물리 상수, 단위 변환, 수치 허용오차."""

from __future__ import annotations

import numpy as np

G = 9.80665                       # 표준 중력가속도 [m/s^2]
GRAVITY_2D = np.array([0.0, -G])  # 2D 정규화 좌표계 (Y 위쪽)
GRAVITY_3D = np.array([0.0, -G, 0.0])  # OpenSim ground (X 전방, Y 위, Z 우측)

N_PER_CM2_TO_KPA = 10.0           # 1 N/cm^2 = 10 kPa
CM2_TO_M2 = 1e-4
DEG = np.pi / 180.0

DEFAULT_SPECIFIC_TENSION_N_PER_CM2 = 60.0   # 0.6 MPa (data/anatomy_params.json 에서 덮어씀)
DEFAULT_PLATE_DIAMETER_M = 0.45

EPS = 1e-12
