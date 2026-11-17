import numpy as np
import pytest

from vishing_detection.evaluation.stats import (auc_ci, bootstrap_by_group, detection_rate,
                                                mcnemar_exact, wilson)


def test_wilson_zero_and_full():
    lo, hi = wilson(0, 10)
    assert lo == pytest.approx(0.0, abs=1e-9)
    assert hi == pytest.approx(3.8416 / 13.8416, abs=1e-3)          # z²/(n+z²)
    lo, hi = wilson(10, 10)
    assert hi == pytest.approx(1.0, abs=1e-9)


def test_wilson_empty_is_nan():
    assert all(np.isnan(wilson(0, 0)))


def test_wilson_matches_readme_xlmr_trunc():
    # README 6.5 : XLM-R tronqué 32,1 % sur 808 transcriptions uniques, IC95 28,9 à 35,4 %
    k = round(0.321 * 808)
    lo, hi = wilson(k, 808)
    assert lo == pytest.approx(0.289, abs=0.004)
    assert hi == pytest.approx(0.354, abs=0.004)


def test_detection_rate_threshold():
    r = detection_rate([0.1, 0.5, 0.9, 0.4], threshold=0.5)
    assert (r["k"], r["n"], r["rate"]) == (2, 4, 0.5)       # >= seuil : 0.5 et 0.9


def test_mcnemar_readme_case():
    # README 6.5 : 62 appels passent de fraude à non-fraude, aucun dans l'autre sens
    a = np.array([True] * 306)
    b = np.array([False] * 62 + [True] * 244)
    r = mcnemar_exact(a, b)
    assert (r["b_A_seul"], r["c_B_seul"]) == (62, 0)
    assert 1e-20 < r["p_value"] < 1e-18                      # de l'ordre de 10^-19


def test_mcnemar_no_discordant():
    r = mcnemar_exact([True, False], [True, False])
    assert r["p_value"] == 1.0


def test_mcnemar_shape_mismatch():
    with pytest.raises(ValueError):
        mcnemar_exact([True, False], [True])


def test_bootstrap_by_group_widens_vs_calls():
    # 2 campagnes très différentes : l'IC par campagne doit être large
    flags = np.r_[np.ones(100), np.zeros(100)]
    groups = np.r_[np.zeros(100), np.ones(100)]
    r = bootstrap_by_group(flags, groups, n_boot=500)
    assert r["rate"] == 0.5 and r["n_groups"] == 2
    assert r["ci95"][1] - r["ci95"][0] > 0.5


def test_bootstrap_homogeneous_groups_is_tight():
    flags = np.ones(60)
    groups = np.repeat(np.arange(6), 10)
    r = bootstrap_by_group(flags, groups, n_boot=200)
    assert r["ci95"] == (1.0, 1.0)


def test_auc_ci_perfect():
    y = np.r_[np.zeros(30), np.ones(30)]
    base, lo, hi = auc_ci(y, y.astype(float), n_boot=100)
    assert base == 1.0 and lo == 1.0 and hi == 1.0
