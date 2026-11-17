"""Calibration d'un filtre « bande étroite » sur les indicateurs des robocalls réels (notebook 09).

On cherche, parmi une grille de filtres Butterworth, celui qui rapproche les indicateurs spectraux des appels
légitimes VISHGUARD de ceux des robocalls, SANS ajouter de bruit. Le plancher de bruit n'est donc pas calibrable :
la calibration reste partielle (voir README 6.8).
"""
from __future__ import annotations

import itertools

import numpy as np

CAL_FEATS = ["hf_ratio_db", "tel_band_ratio"]
HP_GRID = [0, 100, 150, 200, 300]       # 0 = passe-bas seul
LP_GRID = [3000, 3400, 3800, 4000]
ORDERS = [2, 4]                          # 5 x 4 x 2 = 40 combinaisons


def filter_grid() -> list[dict]:
    return [{"hp": hp, "lp": lp, "order": o} for hp, lp, o in itertools.product(HP_GRID, LP_GRID, ORDERS)]


def grid_distance(medians: dict, target: dict, scale: dict, feats: list[str] = CAL_FEATS) -> float:
    """Somme des écarts de médiane à la cible, chacun divisé par une échelle robuste (IQR des robocalls)."""
    return float(sum(abs(medians[f] - target[f]) / max(scale[f], 1e-9) for f in feats))


def choose_best(rows: list[dict]) -> dict:
    """Ligne de la grille à distance minimale (chaque ligne contient hp, lp, order, distance)."""
    return min(rows, key=lambda r: r["distance"])


def scaled_variants(best: dict, wider: float = 1.25, narrower: float = 0.8) -> dict[str, dict]:
    """Variantes autour du filtre calibré : coupures multipliées (hp et lp) pour tester la sensibilité."""
    def mk(f):
        return {"hp": best["hp"] * f, "lp": min(best["lp"] * f, 7900), "order": best["order"]}
    return {"calibre": {k: best[k] for k in ("hp", "lp", "order")}, "plus_large": mk(wider), "plus_etroit": mk(narrower)}
