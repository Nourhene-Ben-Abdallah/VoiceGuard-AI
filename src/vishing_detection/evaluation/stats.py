"""Statistiques d'évaluation : Wilson, bootstrap par groupe (campagne), McNemar exact, AUC avec IC.

Fonctions reprises des notebooks 03, 06, 07, 08 (wilson, auc_ci) et ajoutées pour les tests appariés
(McNemar) et le bootstrap par campagne cité dans le README (sections 6.5 et 6.8).
"""
from __future__ import annotations

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Intervalle de Wilson à 95 % pour une proportion k/n."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / d
    return float(c - h), float(c + h)


def detection_rate(scores, threshold: float = 0.5) -> dict:
    """Taux de détection (rappel) à seuil fixe, avec IC de Wilson.

    Sur un jeu sans classe légitime (robocalls), c'est la seule mesure valide :
    ni faux positifs, ni précision, ni AUC.
    """
    s = np.asarray(scores, dtype=float)
    n = int(len(s))
    k = int((s >= threshold).sum())
    lo, hi = wilson(k, n)
    return {"k": k, "n": n, "rate": (k / n) if n else float("nan"), "ci95": (lo, hi)}


def bootstrap_by_group(flags, groups, n_boot: int = 2000, seed: int = 42, alpha: float = 0.05) -> dict:
    """IC par bootstrap où l'unité rééchantillonnée est le groupe (campagne), pas l'appel.

    flags : 0/1 par appel (1 = signalé fraude). groups : identifiant de campagne par appel.
    Les appels d'une même campagne sont corrélés ; rééchantillonner les appels sous-estime l'incertitude.
    """
    flags = np.asarray(flags, dtype=float)
    groups = np.asarray(groups)
    labels, inv = np.unique(groups, return_inverse=True)
    sums = np.bincount(inv, weights=flags, minlength=len(labels))
    counts = np.bincount(inv, minlength=len(labels)).astype(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(labels), size=(n_boot, len(labels)))
    rates = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    return {
        "rate": float(sums.sum() / counts.sum()),
        "ci95": (float(np.percentile(rates, 100 * alpha / 2)), float(np.percentile(rates, 100 * (1 - alpha / 2)))),
        "n_groups": int(len(labels)),
        "macro_groups": float((sums / counts).mean()),
    }


def mcnemar_exact(flag_a, flag_b) -> dict:
    """Test de McNemar exact (binomial bilatéral) sur deux classifieurs évalués sur les MÊMES appels.

    flag_a, flag_b : booléens par appel (ex. « signalé fraude » par la tête de référence / augmentée).
    b = A oui et B non ; c = A non et B oui. Seuls les appels discordants comptent.
    """
    a = np.asarray(flag_a, dtype=bool)
    b_ = np.asarray(flag_b, dtype=bool)
    if a.shape != b_.shape:
        raise ValueError("les deux séries doivent porter sur les mêmes appels")
    b = int((a & ~b_).sum())
    c = int((~a & b_).sum())
    n = b + c
    p = 1.0 if n == 0 else float(binomtest(min(b, c), n, 0.5, alternative="two-sided").pvalue)
    return {"b_A_seul": b, "c_B_seul": c, "n_discordants": n, "p_value": p}


def auc_ci(y, score, n_boot: int = 300, seed: int = 0) -> tuple[float, float, float]:
    """AUC et IC95 par bootstrap sur les appels (reprise du notebook 06)."""
    rng = np.random.default_rng(seed)
    y, score = np.asarray(y), np.asarray(score)
    base = float(roc_auc_score(y, score))
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            boots.append(roc_auc_score(y[i], score[i]))
    return base, float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
