import numpy as np

from core.biomechanics.filters import smooth_and_differentiate
from core.biomechanics.segmentation import segment_reps


def test_butterworth_derivatives_of_sinusoid():
    fps, f = 100.0, 1.0
    t = np.arange(0, 5, 1 / fps)
    x = np.sin(2 * np.pi * f * t)
    p, v, a = smooth_and_differentiate(x, 1 / fps, "butterworth", 6.0)
    w = 2 * np.pi * f
    sl = slice(50, -50)
    assert np.max(np.abs(v[sl] - w * np.cos(w * t[sl]))) < 0.02 * w
    assert np.max(np.abs(a[sl] + w ** 2 * np.sin(w * t[sl]))) < 0.02 * w ** 2


def test_savgol_derivatives_of_sinusoid():
    fps, f = 100.0, 1.0
    t = np.arange(0, 5, 1 / fps)
    x = np.sin(2 * np.pi * f * t)
    _, v, _ = smooth_and_differentiate(x, 1 / fps, "savgol", sg_window_s=0.15)
    w = 2 * np.pi * f
    assert np.max(np.abs(v[20:-20] - w * np.cos(w * t[20:-20]))) < 0.02 * w


def test_noise_is_attenuated():
    rng = np.random.default_rng(0)
    fps = 60.0
    t = np.arange(0, 4, 1 / fps)
    x = 0.3 * np.sin(2 * np.pi * 0.5 * t)
    noisy = x + rng.normal(0, 0.005, len(t))
    p, _, _ = smooth_and_differentiate(noisy, 1 / fps)
    assert np.std(p[30:-30] - x[30:-30]) < 0.5 * 0.005


def test_rep_segmentation_squat_three_reps():
    fps = 60.0
    t = np.arange(0, 6, 1 / fps)
    y = 1.4 - 0.25 * (1 - np.cos(2 * np.pi * t / 2.0))      # 최저점 t = 1, 3, 5
    reps = segment_reps(y, 1 / fps, "eccentric")
    assert len(reps) == 3
    bottoms = [t[r.bottom_idx] for r in reps]
    assert np.allclose(bottoms, [1, 3, 5], atol=0.05)
    assert [p.name for p in reps[0].phases] == ["eccentric", "bottom", "concentric"]


def test_rep_segmentation_deadlift_starts_concentric():
    fps = 60.0
    t = np.arange(0, 6, 1 / fps)
    y = 0.22 + 0.25 * (1 - np.cos(2 * np.pi * t / 3.0))     # 최고점 t = 1.5, 4.5
    reps = segment_reps(y, 1 / fps, "concentric")
    assert len(reps) == 2
    assert reps[0].phases[0].name == "concentric"
