"""Garde-fous : le augment.py existant reste intact et les extensions sont bien exposées."""
import numpy as np
import pytest

from vishing_detection.audio import augment as AU
from vishing_detection.audio import degradations as D

SR = 16000


def _sig(n=SR * 2, seed=0):
    rng = np.random.default_rng(seed)
    return (0.3 * np.sin(2 * np.pi * 300 * np.arange(n) / SR) + 0.1 * rng.standard_normal(n)).astype(np.float32)


def test_existing_functions_still_there_with_same_signature():
    y, n = _sig(), _sig(seed=1)
    assert AU.add_noise(y, n, 10).dtype == np.float32 and len(AU.add_noise(y, n, 10)) == len(y)
    assert len(AU.telephone_band(y, SR)) == len(y)


def test_add_noise_equals_mix_snr():
    y, n = _sig(), _sig(seed=1)
    assert np.array_equal(AU.add_noise(y, n, 12.0), D.mix_snr(y, n, 12.0))


def test_mix_snr_accepts_short_noise_like_add_noise():
    y, short = _sig(), _sig(seed=2)[:5000]
    assert np.array_equal(AU.add_noise(y, short, 12.0), D.mix_snr(y, short, 12.0))


def test_extensions_exposed():
    for name in ("mu_law", "narrowband", "colored_noise", "spectral_tilt", "random_eq", "telephone", "augment_recipe"):
        assert callable(getattr(AU, name))


def test_telephone_is_not_telephone_band():
    """Les deux filtres sont proches mais pas interchangeables : on le fige pour que personne ne les confonde."""
    w = np.random.default_rng(0).standard_normal(SR * 2).astype(np.float32)
    a, b = AU.telephone_band(w, SR), AU.telephone(w)
    rel = np.sqrt(np.mean((a - b) ** 2)) / np.sqrt(np.mean(a**2))
    assert 0.05 < rel < 0.25
