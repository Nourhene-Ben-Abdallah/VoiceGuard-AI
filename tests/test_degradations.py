import numpy as np
import pytest

from vishing_detection.audio import degradations as A

SR = A.SR


def _tone_mix(n=SR * 2):
    t = np.arange(n) / SR
    return (0.4 * np.sin(2 * np.pi * 1000 * t) + 0.3 * np.sin(2 * np.pi * 6000 * t)).astype(np.float32)


def _energy_above(y, hz):
    S = np.abs(np.fft.rfft(y)) ** 2
    f = np.fft.rfftfreq(len(y), 1 / SR)
    return S[f > hz].sum()


def test_telephone_removes_high_frequencies_keeps_length():
    y = _tone_mix()
    out = A.telephone(y)
    assert len(out) == len(y) and out.dtype == np.float32
    assert _energy_above(y, 3400) / (_energy_above(out, 3400) + 1e-18) > 100


def test_mix_snr_hits_target():
    rng = np.random.default_rng(0)
    y = _tone_mix()
    noisy = A.mix_snr(y, A.colored_noise(len(y), 0, rng), 15)
    assert A.measured_snr(y, noisy - y) == pytest.approx(15, abs=0.1)


def test_colored_noise_spectral_slope():
    rng = np.random.default_rng(0)
    n = 1 << 15
    white, brown = A.colored_noise(n, 0, rng), A.colored_noise(n, 2, rng)
    assert white.std() == pytest.approx(1, abs=1e-3)
    low = lambda x: np.abs(np.fft.rfft(x))[10:100].mean() / np.abs(np.fft.rfft(x))[2000:3000].mean()
    assert low(brown) > 10 * low(white)


def test_mu_law_bounded_and_quantized():
    y = np.linspace(-1, 1, 5000).astype(np.float32)
    out = A.mu_law(y)
    assert np.abs(out).max() <= 1.0 + 1e-6
    assert len(np.unique(np.round(out, 6))) <= 256


def test_mu_law_normalize_flag_changes_quiet_signal():
    y = (0.05 * _tone_mix()).astype(np.float32)
    assert not np.allclose(A.mu_law(y, normalize=False), A.mu_law(y, normalize=True), atol=1e-3)


def test_random_gain_peak_range():
    rng = np.random.default_rng(1)
    for _ in range(20):
        out = A.random_gain(_tone_mix(), rng)
        assert 0.5 - 1e-3 <= np.abs(out).max() <= 1.0 + 1e-3


def test_spectral_tilt_negative_slope_reduces_high_freq():
    rng = np.random.default_rng(0)
    y = A.colored_noise(SR * 2, 0, rng)
    out = A.spectral_tilt(y, -8.0)
    assert _energy_above(out, 4000) < _energy_above(y, 4000)
    assert np.std(out) == pytest.approx(np.std(y), rel=1e-3)      # énergie conservée


def test_narrowband_lowpass():
    y = _tone_mix()
    out = A.narrowband(y, lp=3400, hp=150)
    assert _energy_above(out, 4000) < 0.01 * _energy_above(y, 4000)


def test_augment_deterministic_and_valid():
    y = _tone_mix()
    o1, r1 = A.augment(y, A.rng_for("seg1|aug0"))
    o2, r2 = A.augment(y, A.rng_for("seg1|aug0"))
    assert r1 == r2 and np.array_equal(o1, o2)
    assert len(o1) == len(y) and r1 in A.RECIPES and np.isfinite(o1).all()


def test_augment_recipe_independent_of_label_and_covers_recipes():
    y = _tone_mix(SR)
    seen = {A.augment(y, A.rng_for(f"k{i}"))[1] for i in range(600)}
    assert seen == set(A.RECIPES)


def test_weights_sum_to_one():
    assert A.WEIGHTS.sum() == pytest.approx(1.0) and len(A.WEIGHTS) == len(A.RECIPES)
