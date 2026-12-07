"""OpenSim 모델에서 뽑은 근육 파라미터(data/anatomy_params.json)의 일관성과 전달비 적용 확인."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from core.biomechanics.joint_contact import contact_loads
from core.biomechanics.muscle_solver import MuscleModel, MuscleSolution, Table1D, load_muscles

ROOT = Path(__file__).resolve().parents[1]
PARAMS = json.loads((ROOT / "data" / "anatomy_params.json").read_text(encoding="utf-8"))
DERIVED = {k: v for k, v in PARAMS["muscles"].items() if v.get("pcsa_status") == "model"}


def test_model_derived_muscles_present():
    expected = {
        "vasti", "rectus_femoris", "gluteus_maximus", "hamstrings", "biceps_femoris_short", "adductor_magnus",
        "adductor_longus_brevis", "iliopsoas", "gastrocnemius", "soleus", "tibialis_anterior",
        "erector_spinae", "rectus_abdominis",
        "pectoralis_major_clavicular", "pectoralis_major_sternal", "anterior_deltoid", "middle_deltoid",
        "latissimus_dorsi", "triceps", "biceps", "brachialis",
    }
    assert expected <= set(DERIVED)
    assert set(DERIVED) == set(PARAMS["muscles"])


@pytest.mark.parametrize("name", sorted(DERIVED))
def test_pcsa_matches_model_fmax(name):
    m = DERIVED[name]
    st = PARAMS["specific_tension_n_per_cm2"]
    assert m["pcsa_cm2"] * st == pytest.approx(m["f_max_n"], rel=2e-3)
    assert "specific_tension_n_per_cm2" not in m   # 모델 값은 60 N/cm² 등가 PCSA 로 통일


@pytest.mark.parametrize("name,joint,sign", [
    ("vasti", "knee", +1), ("rectus_femoris", "knee", +1), ("rectus_femoris", "hip", -1),
    ("gluteus_maximus", "hip", +1), ("hamstrings", "hip", +1), ("hamstrings", "knee", -1),
    ("biceps_femoris_short", "knee", -1), ("iliopsoas", "hip", -1),
    ("gastrocnemius", "ankle", +1), ("gastrocnemius", "knee", -1), ("soleus", "ankle", +1), ("tibialis_anterior", "ankle", -1),
    ("erector_spinae", "l5s1", +1), ("rectus_abdominis", "l5s1", -1),
    ("middle_deltoid", "shoulder", +1), ("latissimus_dorsi", "shoulder", -1),
    ("pectoralis_major_clavicular", "shoulder_hadd", +1), ("pectoralis_major_sternal", "shoulder_hadd", +1),
    ("anterior_deltoid", "shoulder_hadd", +1),
    ("triceps", "elbow", +1), ("biceps", "elbow", -1), ("brachialis", "elbow", -1),
])
def test_moment_arm_signs_follow_anatomical_convention(name, joint, sign):
    """DESIGN §3.4: + = 족저굴곡 / 무릎 신전 / 고관절 신전 / L5/S1 신전 / 어깨 굴곡·수평내전 / 팔꿈치 신전."""
    r = np.asarray(DERIVED[name]["moment_arms"][joint]["moment_arm_m"])
    core = r[1:-1] if len(r) > 3 else r
    assert np.all(sign * core > 0), r


def test_pectoralis_major_heads_are_split_by_sagittal_action():
    """흉골·늑골두는 낮은 굴곡(0°~10°)에서 굴곡(+), 40° 이상에서 신전(−). 쇄골두는 30° 까지 굴곡(+).
    하나로 합치면 서로 상쇄되므로 분리해 둔다."""
    st = DERIVED["pectoralis_major_sternal"]["moment_arms"]["shoulder"]
    ang, r = np.asarray(st["angle_deg"], float), np.asarray(st["moment_arm_m"], float)
    assert np.all(r[ang <= 10.0] > 0), r
    assert np.all(r[ang >= 40.0] < 0), r
    cl = DERIVED["pectoralis_major_clavicular"]["moment_arms"]["shoulder"]
    ang, r = np.asarray(cl["angle_deg"], float), np.asarray(cl["moment_arm_m"], float)
    assert np.all(r[ang <= 30.0] > 0), r


def test_shoulder_transmission_is_unity_for_geometric_moment_arms():
    """어깨는 GH 를 가로지르는 구간의 기하 모멘트 암을 쓰므로 전달비 1 (축회전 결합 오염 없음)."""
    for name in ("pectoralis_major_clavicular", "pectoralis_major_sternal", "anterior_deltoid", "latissimus_dorsi"):
        assert np.allclose(DERIVED[name]["transmission"]["shoulder"]["ratio"], 1.0)


def test_flare_tables_match_sagittal_table_at_zero_flare():
    """벤치 벌림 테이블의 f = 0° 행은 시상면 굴곡 테이블과 같은 기하라 겹치는 각도에서 일치해야 한다."""
    for name in ("pectoralis_major_sternal", "anterior_deltoid", "latissimus_dorsi"):
        m = DERIVED[name]
        ft, sag = m["shoulder_flare_table"], m["moment_arms"]["shoulder"]
        phi = np.asarray(ft["angle_deg"], float)
        row0 = np.asarray(ft["moment_arm_m"][ft["flare_deg"].index(0)], float)
        common = phi[(phi >= 0) & (phi <= 120)]
        np.testing.assert_allclose(np.interp(common, phi, row0),
                                   np.interp(common, sag["angle_deg"], sag["moment_arm_m"]), atol=2e-3)


def test_bench_horizontal_adduction_dof_engages_pectorals():
    """벤치(벌림 45°)에서 수평내전 자유도를 넣으면 대흉근(흉골두)이 실제로 쓰인다."""
    from core.pipeline import analyze
    from core.synthetic.generator import synthetic_series, to_motion
    lm, bar, _ = synthetic_series("bench", load_kg=60, n_reps=1)
    r = analyze(to_motion(None, "bench", 1.75, 80.0, 60.0, landmarks_t=lm, bar_t=bar, fps=30.0))
    assert "shoulder_hadd" in r.reserve_usage
    pec = {m.muscle: m for m in r.muscles}["pectoralis_major_sternal"]
    assert pec.torque_impulse_nms > 0
    assert r.distribution("torque_impulse", "set").by_group_pct.get("pectorals", 0.0) > 20.0


def test_tables_are_well_formed():
    for name, m in PARAMS["muscles"].items():
        for key, field in (("moment_arms", "moment_arm_m"), ("line_of_action_deg", "beta_deg"), ("transmission", "ratio")):
            for j, t in m.get(key, {}).items():
                x = np.asarray(t["angle_deg"], float)
                assert len(x) == len(t[field]), (name, key, j)
                assert np.all(np.diff(x) > 0), (name, key, j)
        for j, t in m.get("transmission", {}).items():
            assert 0.5 <= min(t["ratio"]) and max(t["ratio"]) <= 1.5, (name, j)


def test_hip_and_l5s1_transmission_is_unity():
    """고관절·L5/S1 은 고정 회전중심(구관절)이라 가로지르는 구간 모멘트 암 = computeMomentArm → 전달비 1."""
    for name in ("gluteus_maximus", "hamstrings", "adductor_magnus", "iliopsoas"):
        assert np.allclose(DERIVED[name]["transmission"]["hip"]["ratio"], 1.0, atol=5e-3)
    for name in ("erector_spinae", "rectus_abdominis"):
        assert np.allclose(DERIVED[name]["transmission"]["l5s1"]["ratio"], 1.0, atol=5e-3)


def test_contact_uses_transmission_ratio():
    n = 4
    flat = Table1D(np.array([0.0, 90.0]), np.array([0.04, 0.04]))
    beta = Table1D(np.array([0.0, 90.0]), np.array([30.0, 30.0]))
    k = Table1D(np.array([0.0, 90.0]), np.array([0.5, 1.0]))
    m = MuscleModel("q", "quadriceps", False, 100.0, 60.0, {"knee": flat}, {"knee": beta}, {}, {"knee": k})
    forces = np.full((n, 1), 1000.0)
    sol = MuscleSolution([m], ["knee"], forces, forces / m.f_max, np.zeros((n, 1)), np.zeros((n, 1, 1)), np.zeros((n, 1)),
                         np.ones(n, bool))
    theta = np.array([0.0, 30.0, 60.0, 90.0])
    c = contact_loads("knee", np.zeros(n), np.zeros(n), sol, {"knee": theta})
    kk = 0.5 + 0.5 * theta / 90.0
    np.testing.assert_allclose(c.compression, 1000.0 * kk * np.cos(np.radians(30.0)))
    np.testing.assert_allclose(c.shear, 1000.0 * kk * np.sin(np.radians(30.0)))


def test_loader_reads_transmission():
    mus = load_muscles()
    assert "knee" in mus["vasti"].transmission
    assert "l5s1" in mus["erector_spinae"].transmission
    assert "shoulder" in mus["pectoralis_major_sternal"].transmission
    assert mus["pectoralis_major_sternal"].flare_table is not None
    assert mus["pectoralis_major_sternal"].hadd_flare_table is not None


@pytest.mark.skipif(
    importlib.util.find_spec("opensim") is None
    or not (ROOT / "models" / "osim" / "LaiUhlrich2022.osim").exists()
    or not (ROOT / "models" / "osim" / "Model_Pose2Sim_muscles_flex.osim").exists()
    or not (ROOT / "models" / "osim" / "MOBL_ARMS_41.osim").exists(),
    reason="opensim 패키지 또는 models/osim 모델 파일 없음",
)
def test_json_reproducible_from_osim():
    """tools/derive_anatomy_from_osim.py --check 결과가 저장된 JSON 과 같다 (모델에서 다시 뽑아도 같은 값)."""
    out = subprocess.run([sys.executable, str(ROOT / "tools" / "derive_anatomy_from_osim.py"), "--check"],
                         capture_output=True, text=True, encoding="utf-8", cwd=ROOT, timeout=900,
                         env={**__import__("os").environ, "PYTHONIOENCODING": "utf-8"})
    assert out.returncode == 0, out.stderr[-2000:]
    rep = json.loads(out.stdout)
    assert all(rep["coordinate_sign_checks"].values()), rep["coordinate_sign_checks"]
    for name, d in rep["derived"].items():
        saved = PARAMS["muscles"][name]
        assert saved["f_max_n"] == pytest.approx(d["f_max_n"])
        for j, t in d["moment_arms"].items():
            np.testing.assert_allclose(saved["moment_arms"][j]["moment_arm_m"], t["moment_arm_m"], atol=1e-4)
        for j, t in d["line_of_action_deg"].items():
            np.testing.assert_allclose(saved["line_of_action_deg"][j]["beta_deg"], t["beta_deg"], atol=0.1)
