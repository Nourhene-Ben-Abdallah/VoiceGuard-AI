"""Construction de metrics_text.json (notebooks 02 et 02b) à partir de modèles XLM-R déjà entraînés."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score

from vishing_detection.text.classify import full_metrics, make_tfidf, predict_xlmr, top_features, trunc

DURATION_THRESHOLD, N_NEAR = 18.9, 90


def near_threshold_auc(d: pd.DataFrame, cols: list[str]) -> dict:
    """AUC sur les 90 appels dont la durée est la plus proche du seuil de 18,9 s (analyse à durée contrôlée)."""
    near = d.assign(gap=(d.duration_sec - DURATION_THRESHOLD).abs()).nsmallest(N_NEAR, "gap")
    if near.label.nunique() < 2:
        return {}
    return {c: round(float(roc_auc_score(near.label, near[c])), 4) for c in cols}


def lot_cv(df: pd.DataFrame, text_col: str, n_splits: int = 5, seed: int = 42) -> np.ndarray:
    """Prédictions hors pli, validation croisée groupée par lot de scripts (le lot = préfixe du sample_id)."""
    lots = df.sample_id.str.split("_").str[0]
    oof = np.zeros(len(df))
    for tr, te in GroupKFold(n_splits=n_splits).split(df, df.label, groups=lots):
        m = make_tfidf(seed).fit(df.iloc[tr][text_col], df.iloc[tr].label)
        oof[te] = m.predict_proba(df.iloc[te][text_col])[:, 1]
    return oof


def build_metrics_text(df: pd.DataFrame, dir_full, dir_trunc, noisy: pd.DataFrame | None = None,
                       audio: pd.DataFrame | None = None, seed: int = 42, batch_size: int = 32) -> tuple[dict, pd.DataFrame]:
    """df : sample_id, label, language, split, duration_sec, text. noisy : sample_id, text (test bruité, optionnel).
    audio : score audio par appel (sample_id, split, p_audio), optionnel, pour la fusion tardive.
    Retourne (résultats, prédictions du test).
    """
    df = df.copy()
    df["text"] = df.text.fillna("")
    df["text_trunc"] = df.text.map(trunc)
    train, val, test = (df[df.split == s].reset_index(drop=True) for s in ("train", "validation", "test"))

    val["p_text"] = predict_xlmr(dir_full, val.text, batch_size)
    test["p_text"] = predict_xlmr(dir_full, test.text, batch_size)
    val["p_text_trunc"] = predict_xlmr(dir_trunc, val.text_trunc, batch_size)
    test["p_text_trunc"] = predict_xlmr(dir_trunc, test.text_trunc, batch_size)

    tfidf, tfidf_t = make_tfidf(seed).fit(train.text, train.label), make_tfidf(seed).fit(train.text_trunc, train.label)
    test["p_tfidf"] = tfidf.predict_proba(test.text)[:, 1]
    test["p_tfidf_trunc"] = tfidf_t.predict_proba(test.text_trunc)[:, 1]
    train["n_words"], test["n_words"] = train.text.str.split().str.len(), test.text.str.split().str.len()
    test["p_len"] = LogisticRegression().fit(train[["n_words"]], train.label).predict_proba(test[["n_words"]])[:, 1]
    test["p_dur"] = LogisticRegression().fit(train[["duration_sec"]], train.label).predict_proba(test[["duration_sec"]])[:, 1]

    def by_lang(col):
        return {l: full_metrics(s.label, s[col]) for l, s in test.groupby("language")}

    res: dict = {}
    res["text_xlmr"] = {"global": full_metrics(test.label, test.p_text), "by_language": by_lang("p_text")}
    res["tfidf_lr"] = {"global": full_metrics(test.label, test.p_tfidf)}
    res["n_words_lr"] = {"global": full_metrics(test.label, test.p_len)}
    res["duration_lr"] = {"global": full_metrics(test.label, test.p_dur)}
    res["near_threshold"] = near_threshold_auc(test, ["p_text", "p_tfidf", "p_len", "p_dur"])
    res["text_xlmr_trunc"] = {"global": full_metrics(test.label, test.p_text_trunc), "by_language": by_lang("p_text_trunc")}
    res["tfidf_lr_trunc"] = {"global": full_metrics(test.label, test.p_tfidf_trunc)}
    res["near_threshold_trunc"] = near_threshold_auc(test, ["p_text_trunc", "p_tfidf_trunc", "p_dur"])

    if noisy is not None:
        nz = test[["sample_id"]].merge(noisy[["sample_id", "text"]].rename(columns={"text": "t"}), on="sample_id", how="left")
        nz["t"] = nz.t.fillna("")
        res["text_xlmr_noisy10db"] = {"global": full_metrics(test.label, predict_xlmr(dir_full, nz.t, batch_size))}
        res["text_xlmr_trunc_noisy10db"] = {"global": full_metrics(test.label, predict_xlmr(dir_trunc, nz.t.map(trunc), batch_size))}

    res["top_words"] = {}
    for tag, pipe in (("complet", tfidf), ("tronque_25", tfidf_t)):
        leg, fr = top_features(pipe)
        res["top_words"][tag] = {"legitimate": leg, "vishing": fr}
    res["tfidf_lot_cv"] = {"global": full_metrics(df.label, lot_cv(df, "text", seed=seed))}
    res["tfidf_lot_cv_trunc"] = {"global": full_metrics(df.label, lot_cv(df, "text_trunc", seed=seed))}

    if audio is not None:
        val = val.merge(audio[audio.split == "validation"][["sample_id", "p_audio"]], on="sample_id", how="left")
        test = test.merge(audio[audio.split == "test"][["sample_id", "p_audio"]], on="sample_id", how="left")
        res["audio_xlsr"] = {"global": full_metrics(test.label, test.p_audio)}
        grid = np.round(np.linspace(0, 1, 11), 1)
        for tag, col in (("fusion_late", "p_text"), ("fusion_late_trunc", "p_text_trunc")):
            w = max(grid, key=lambda w: roc_auc_score(val.label, w * val[col] + (1 - w) * val.p_audio))
            test["p_" + tag] = w * test[col] + (1 - w) * test.p_audio
            res[tag] = {"w_text": float(w), "global": full_metrics(test.label, test["p_" + tag])}
    return res, test.drop(columns=["text", "text_trunc"])
