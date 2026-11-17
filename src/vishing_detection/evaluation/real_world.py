"""Évaluation sur les robocalls réels : taux de détection, transcriptions uniques, par campagne."""
from __future__ import annotations

import pandas as pd

from vishing_detection.evaluation.stats import bootstrap_by_group, detection_rate, mcnemar_exact


def robocall_summary(scores: pd.DataFrame, cols: dict[str, str], threshold: float = 0.5,
                     campaign_col: str = "campaign", n_boot: int = 2000, seed: int = 42) -> pd.DataFrame:
    """Une ligne par modèle : taux de détection, Wilson, moyenne par campagne, bootstrap par campagne.

    scores : un DataFrame d'appels (idéalement dédupliqués). cols : {nom affiché: colonne de probabilité}.
    """
    rows = []
    for name, col in cols.items():
        d = detection_rate(scores[col], threshold)
        flags = (scores[col] >= threshold).astype(int).to_numpy()
        b = bootstrap_by_group(flags, scores[campaign_col].to_numpy(), n_boot=n_boot, seed=seed)
        rows.append({"modele": name, "n": d["n"], "taux": round(d["rate"], 4),
                     "wilson_bas": round(d["ci95"][0], 4), "wilson_haut": round(d["ci95"][1], 4),
                     "macro_campagnes": round(b["macro_groups"], 4),
                     "boot_campagne_bas": round(b["ci95"][0], 4), "boot_campagne_haut": round(b["ci95"][1], 4),
                     "n_campagnes": b["n_groups"]})
    return pd.DataFrame(rows)


def compare_heads(scores: pd.DataFrame, col_a: str, col_b: str, threshold: float = 0.5) -> dict:
    """McNemar exact entre deux têtes sur les mêmes appels (ex. référence vs augmentée)."""
    return mcnemar_exact(scores[col_a] >= threshold, scores[col_b] >= threshold)
