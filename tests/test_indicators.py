import numpy as np
import pytest

pytest.importorskip("librosa")

from vishing_detection.audio.augment import colored_noise, narrowband, telephone
from vishing_detection.audio.indicators import FEATS, SR, noise_indicators


def _speechlike(rng, n=SR * 4):
    # bruit large bande modulé en amplitude, avec des pauses : proxy minimal de parole
    env = (np.sin(2 * np.pi * 2 * np.arange(n) / SR) > 0).astype(np.float32)
    return (0.2 * colored_noise(n, 1, rng) * env).astype(np.float32)


def test_indicator_keys_and_finite():
    out = noise_indicators(_speechlike(np.random.default_rng(0)))
    assert list(out) == FEATS and all(np.isfinite(v) for v in out.values())


def test_short_signal_is_padded():
    assert np.isfinite(noise_indicators(np.zeros(100, dtype=np.float32))["level_db"])


def test_digital_silence_detected():
    y = _speechlike(np.random.default_rng(0))
    assert noise_indicators(y)["digital_silence"] > 0.2          # moitié du signal à zéro exact


def test_narrowband_lowers_hf_and_raises_band_ratio():
    y = _speechlike(np.random.default_rng(1))
    a, b = noise_indicators(y), noise_indicators(narrowband(y, 3400, 150))
    assert b["hf_ratio_db"] < a["hf_ratio_db"] - 10
    assert b["tel_band_ratio"] > a["tel_band_ratio"]


def test_telephone_changes_peak_level_consistently():
    y = _speechlike(np.random.default_rng(2))
    assert noise_indicators(telephone(y))["level_db"] < noise_indicators(y)["level_db"]
