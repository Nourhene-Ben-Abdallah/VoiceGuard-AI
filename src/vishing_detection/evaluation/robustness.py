"""Évaluation d'une tête audio sous dégradations, au niveau de l'appel (notebooks 05, 07, 09)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from vishing_detection.evaluation.stats import wilson


def call_scores(head, embeddings: np.ndarray, sample_ids, labels) -> pd.DataFrame:
    """Score d'appel = moyenne des scores de segments (comme dans le pipeline)."""
    d = pd.DataFrame({"sample_id": sample_ids, "label": labels, "p": head.predict_proba(embeddings)[:, 1]})
    return d.groupby("sample_id").agg(p=("p", "mean"), label=("label", "first"))


def call_metrics(calls: pd.DataFrame, threshold: float = 0.5) -> dict:
    """Détection de fraude, faux positifs (avec Wilson), accuracy, AUC, p moyenne des légitimes."""
    pred = calls.p >= threshold
    n_leg, n_fr = int((calls.label == 0).sum()), int((calls.label == 1).sum())
    fp, tp = int((pred & (calls.label == 0)).sum()), int((pred & (calls.label == 1)).sum())
    lo, hi = wilson(fp, n_leg)
    return {
        "detection_fraude": round(tp / n_fr, 4),
        "faux_positifs_legit": round(fp / n_leg, 4),
        "fp_ic95": (round(lo, 3), round(hi, 3)),
        "accuracy": round(float((pred == (calls.label == 1)).mean()), 4),
        "auc": round(float(roc_auc_score(calls.label, calls.p)), 4),
        "proba_moy_legit": round(float(calls.p[calls.label == 0].mean()), 3),
        "proba_moy_fraude": round(float(calls.p[calls.label == 1].mean()), 3),
    }


def evaluate_conditions(heads: dict, sub: pd.DataFrame, conditions: dict, embed_fn, clean_emb: np.ndarray | None = None,
                        threshold: float = 0.5) -> tuple[pd.DataFrame, dict]:
    """Évalue plusieurs têtes sous plusieurs conditions sur les MÊMES segments (comparaison appariée).

    sub        : segments (segment_id, sample_id, label, abs_path, start_sec, end_sec).
    conditions : {nom: transform(y, rng) | None}. None = audio propre (utilise clean_emb s'il est fourni).
    embed_fn   : embed_fn(items, transform) -> matrice d'embeddings (items = (chemin, début, fin, clé)).
    La clé de graine est « segment_id|condition » : les deux têtes voient exactement la même dégradation.
    Retourne (tableau long head x condition, {(head, condition): scores d'appel}).
    """
    rows, calls_all = [], {}
    for cond, fn in conditions.items():
        if fn is None and clean_emb is not None:
            E = clean_emb
        else:
            E = embed_fn([(r.abs_path, r.start_sec, r.end_sec, f"{r.segment_id}|{cond}") for r in sub.itertuples()], fn)
        for hname, head in heads.items():
            calls = call_scores(head, E, sub.sample_id.values, sub.label.values)
            calls_all[(hname, cond)] = calls
            rows.append({"tete": hname, "condition": cond, **call_metrics(calls, threshold)})
    return pd.DataFrame(rows), calls_all


def paired_fp_mcnemar(calls_all: dict, head_a: str, head_b: str, condition: str, threshold: float = 0.5) -> dict:
    """McNemar exact sur les faux positifs (appels légitimes) de deux têtes dans une même condition."""
    from vishing_detection.evaluation.stats import mcnemar_exact

    a, b = calls_all[(head_a, condition)], calls_all[(head_b, condition)]
    leg = a.index[a.label == 0]
    return mcnemar_exact((a.loc[leg, "p"] >= threshold).values, (b.loc[leg, "p"] >= threshold).values)
