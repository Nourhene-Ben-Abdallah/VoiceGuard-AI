"""Étapes de pipeline issues des notebooks 01, 02, 05, 06 et 07 (à enregistrer à côté de celles de run_stage.py).

Chaque étape lit params.yaml, lit ses entrées sur disque et écrit ses sorties : aucune dépendance à Kaggle.
Les étapes GPU (transcribe, train_text, embeddings XLS-R) sont indiquées dans leur docstring.
"""
from __future__ import annotations

import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from vishing_detection.audio.degradations import augment, rng_for
from vishing_detection.audio.conditions import NB05_CONDITIONS, build_conditions
from vishing_detection.audio.embeddings import XLSR
from vishing_detection.audio.degradations import mix_snr
from vishing_detection.audio.indicators import FEATS, noise_indicators
from vishing_detection.audio.io import load_16k, load_seg
from vishing_detection.evaluation.robustness import evaluate_conditions, paired_fp_mcnemar
from vishing_detection.evaluation.stats import auc_ci
from vishing_detection.pipeline.common import (attach_audio_paths, balanced_test_calls, ensure_parent, load_vishguard,
                                               write_json)
from vishing_detection.text.classify import trunc


# ------------------------------------------------------------------ utilitaires
def fit_head(X, y, seed: int = 42):
    """Tête audio : StandardScaler + régression logistique (C=1), comme dans les notebooks."""
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000, random_state=seed)).fit(X, y)


def _metrics_dir(p) -> Path:
    return Path(p["paths"]["metrics_dir"])


def _stack(emb: pd.DataFrame, seg: pd.DataFrame) -> np.ndarray:
    """Matrice d'embeddings alignée sur l'ordre de `seg` (par segment_id)."""
    e = emb.set_index("segment_id").embedding
    return np.stack(e.loc[seg.segment_id].to_numpy())


def _audio_call_scores(seg: pd.DataFrame, emb: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Score audio par appel (moyenne des segments), tête entraînée sur le train. Pour la fusion texte + audio."""
    d = seg.merge(emb, on="segment_id")
    tr = d[d.split == "train"]
    head = fit_head(np.stack(tr.embedding.to_numpy()), tr.label, seed)
    d["p"] = head.predict_proba(np.stack(d.embedding.to_numpy()))[:, 1]
    return d.groupby("sample_id").agg(p_audio=("p", "mean"), split=("split", "first")).reset_index()


def _load_heads(p, require_aug: bool) -> dict:
    m = Path(p["paths"]["models_dir"])
    heads = {"reference": joblib.load(m / "head_audio_reference.joblib")}
    aug = m / "head_audio_augmentee.joblib"
    if aug.exists():
        heads["augmentee"] = joblib.load(aug)
    elif require_aug:
        raise FileNotFoundError(f"{aug} introuvable : lancer train_audio_augmented")
    return heads


def _xlsr(p) -> XLSR:
    """XLS-R avec le modèle de params.yaml (embeddings.model_name) s'il est défini."""
    name = p.get("embeddings", {}).get("model_name")
    return XLSR(name) if name else XLSR()


def _text_table(p) -> pd.DataFrame:
    man = pd.read_parquet(p["paths"]["manifest"])[["sample_id", "label", "language", "split", "duration_sec"]]
    tr = pd.read_parquet(p["paths"]["transcripts"])[["sample_id", "text"]]
    df = man.merge(tr, on="sample_id", how="inner")
    if len(df) != len(man):
        raise ValueError("des appels du manifest n'ont pas de transcription")
    return df


# ------------------------------------------------------------------ 01 : transcription (GPU)
def stage_transcribe(p, noisy: bool = False):
    """Notebook 01. Whisper via transformers, décodage glouton, reprise sur fichier .partial."""
    import torch
    from transformers import pipeline

    t = p["transcribe"]
    snr = t["noisy_snr_db"] if noisy else None
    man = pd.read_parquet(p["paths"]["manifest"])
    if noisy and t["noisy_test_only"]:
        man = man[man.split == "test"]
    man = attach_audio_paths(man.reset_index(drop=True), p["paths"].get("audio_root"))

    out = Path(p["paths"]["transcripts_noisy" if noisy else "transcripts"])
    part = out.with_suffix(out.suffix + ".partial")
    cuda = torch.cuda.is_available()
    asr = pipeline("automatic-speech-recognition", model=f"openai/whisper-{t['model']}",
                   dtype=torch.float16 if cuda else torch.float32, device=0 if cuda else -1, chunk_length_s=30)

    def prep(r):
        y = load_16k(r.abs_path)
        if snr is not None:
            y = mix_snr(y, rng_for(r.sample_id).standard_normal(len(y)).astype(np.float32), snr)
        return {"raw": y, "sampling_rate": 16000}

    rows = pd.read_parquet(part).to_dict("records") if part.exists() else []
    done = {r["sample_id"] for r in rows}
    todo = [r for r in man.itertuples() if r.sample_id not in done]
    groups = [[r for r in todo if r.language == l] for l in sorted({r.language for r in todo})] if t["force_lang"] else [todo]
    bs, n_done, t0 = t["batch_size"], 0, time.time()
    for g in groups:
        for i in range(0, len(g), bs):
            batch = g[i:i + bs]
            gen = {"task": "transcribe", "num_beams": 1}
            if t["force_lang"]:
                gen["language"] = {"en": "english", "fr": "french"}[batch[0].language]
            outs = asr([prep(r) for r in batch], batch_size=len(batch), generate_kwargs=gen)
            rows += [{"sample_id": r.sample_id, "text": o["text"].strip(), "n_words": len(o["text"].split())}
                     for r, o in zip(batch, outs)]
            n_done += len(batch)
            if n_done % t["checkpoint_every"] < bs:
                ensure_parent(part)
                pd.DataFrame(rows).to_parquet(part, index=False)
                print(f"{len(rows)}/{len(man)} ({time.time() - t0:.0f}s)")
    ensure_parent(out)
    pd.DataFrame(rows).to_parquet(out, index=False)
    part.unlink(missing_ok=True)


# ------------------------------------------------------------------ 02 : texte (GPU)
def stage_train_text(p):
    """Notebook 02. Fine-tune XLM-R (complet et tronqué), puis calcule metrics_text.json et test_predictions.csv."""
    from vishing_detection.text.evaluate import build_metrics_text
    from vishing_detection.text.finetune import finetune_xlmr

    seed, x = p["seed"], p["text"]["xlmr"]
    df = _text_table(p)
    df["text"] = df.text.fillna("")
    df["text_trunc"] = df.text.map(lambda t: trunc(t, p["text"]["trunc_words"]))
    train, val = df[df.split == "train"], df[df.split == "validation"]
    models = Path(p["paths"]["models_dir"])
    kw = dict(model_name=x["model"], epochs=x["epochs"], lr=x["lr"], batch_size=x["batch_size"],
              max_len=p["text"]["max_len"], seed=seed)
    d_full = finetune_xlmr(train.text, train.label, val.text, val.label, models / "xlmr_full", work_dir="runs/xlmr_full", **kw)
    d_trunc = finetune_xlmr(train.text_trunc, train.label, val.text_trunc, val.label, models / "xlmr_trunc",
                            work_dir="runs/xlmr_trunc", **kw)

    noisy = pd.read_parquet(p["paths"]["transcripts_noisy"]) if Path(p["paths"]["transcripts_noisy"]).exists() else None
    audio = None
    if Path(p["paths"]["embeddings"]).exists():
        d = load_vishguard(p)
        audio = _audio_call_scores(d["segments"], d["embeddings"], seed)
    res, preds = build_metrics_text(df.drop(columns="text_trunc"), d_full, d_trunc, noisy, audio, seed)
    write_json(res, _metrics_dir(p) / "metrics_text.json")
    preds.to_csv(ensure_parent(_metrics_dir(p) / "test_predictions.csv"), index=False)


# ------------------------------------------------------------------ 06 : audit acoustique
def stage_audit_acoustic(p):
    """Notebook 06. Indicateurs de bruit/spectre sur le premier segment plein de chaque appel ; AUC un par un ; contrôle durée."""
    d = load_vishguard(p)
    seg, man = d["segments"], d["manifest"][["sample_id", "language", "duration_sec"]]
    full = seg[(seg.end_sec - seg.start_sec) >= 9.99]
    first = full.sort_values("start_sec").groupby("sample_id").head(1).reset_index(drop=True)
    rows = []
    for r in first.itertuples():
        rows.append({"sample_id": r.sample_id, **noise_indicators(load_seg(r.abs_path, r.start_sec, r.end_sec))})
    feats = first[["sample_id", "label", "split"]].merge(pd.DataFrame(rows), on="sample_id").merge(man, on="sample_id")
    feats.to_parquet(ensure_parent(Path(p["paths"]["features_dir"]) / "06_indicateurs_segments.parquet"), index=False)

    # AUC de chaque indicateur seul (fraude = classe positive), signé et orienté
    tab = []
    for f in FEATS + ["duration_sec"]:
        auc = roc_auc_score(feats.label, feats[f])
        tab.append({"indicateur": f, "auc_signe": round(auc, 3), "auc_oriente": round(max(auc, 1 - auc), 3),
                    "mediane_legit": round(float(feats[feats.label == 0][f].median()), 4),
                    "mediane_fraude": round(float(feats[feats.label == 1][f].median()), 4)})
    mdir = _metrics_dir(p)
    pd.DataFrame(tab).to_csv(ensure_parent(mdir / "06_auc_indicateurs_bruit.csv"), index=False)
    (feats.groupby(["label", "language"])[FEATS].median().round(4)
     .to_csv(ensure_parent(mdir / "06_niveaux_bruit_par_groupe.csv")))

    # Régression sur les indicateurs : train -> test, avec contrôle de la durée
    tr, te = feats[feats.split == "train"], feats[feats.split == "test"]
    out = {"n_calls": int(len(feats)), "n_test": int(len(te))}
    for name, cols in (("indicateurs", FEATS), ("duree", ["duration_sec"]), ("indicateurs_plus_duree", FEATS + ["duration_sec"])):
        head = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=p["seed"])).fit(tr[cols], tr.label)
        base, lo, hi = auc_ci(te.label.to_numpy(), head.predict_proba(te[cols])[:, 1], seed=p["seed"])
        out[name] = {"auc": round(base, 4), "ic95": (round(lo, 4), round(hi, 4))}
    write_json(out, mdir / "metrics_audit.json")


# ------------------------------------------------------------------ 07 : augmentation et têtes (GPU pour l'extraction)
def stage_augment_train(p):
    """Notebook 07, étape 1. Embeddings de copies dégradées des segments d'entraînement (recette tirée sans lien avec le label)."""
    d = load_vishguard(p)
    tr = d["segments"][d["segments"].split == "train"].reset_index(drop=True)
    xl, tags = _xlsr(p), []

    def tf(y, rng):
        out, recipe = augment(y, rng)
        tags.append(recipe)
        return out

    parts = []
    for k in range(p["augment"]["n_copies"]):
        n0 = len(tags)
        E = xl.embed_items([(r.abs_path, r.start_sec, r.end_sec, f"{r.segment_id}|aug{k}") for r in tr.itertuples()], tf)
        parts.append(pd.DataFrame({"segment_id": tr.segment_id, "label": tr.label, "copy": k,
                                   "recipe": tags[n0:], "embedding": list(E)}))
    xl.close()
    pd.concat(parts).to_parquet(ensure_parent(Path(p["paths"]["features_dir"]) / "train_aug_embeddings.parquet"), index=False)


def stage_train_audio_augmented(p):
    """Notebook 07, étape 2. Tête de référence (propre) et tête augmentée (propre + copies dégradées)."""
    seed = p["seed"]
    d = load_vishguard(p)
    seg = d["segments"][["segment_id", "sample_id", "label", "split"]].merge(d["embeddings"], on="segment_id")
    tr = seg[seg.split == "train"]
    Xc, yc = np.stack(tr.embedding.to_numpy()), tr.label.to_numpy()
    aug = pd.read_parquet(Path(p["paths"]["features_dir"]) / "train_aug_embeddings.parquet")
    Xa, ya = np.stack(aug.embedding.to_numpy()), aug.label.to_numpy()

    ref = fit_head(Xc, yc, seed)
    augh = fit_head(np.vstack([Xc, Xa]), np.r_[yc, ya], seed)
    m = Path(p["paths"]["models_dir"])
    joblib.dump(ref, ensure_parent(m / "head_audio_reference.joblib"))
    joblib.dump(augh, m / "head_audio_augmentee.joblib")

    te = seg[seg.split == "test"].copy()
    out = {"n_train_clean": int(len(tr)), "n_train_aug": int(len(aug)), "recettes": aug.recipe.value_counts().to_dict()}
    for name, head in (("reference", ref), ("augmentee", augh)):
        te["p"] = head.predict_proba(np.stack(te.embedding.to_numpy()))[:, 1]
        calls = te.groupby("sample_id").agg(p=("p", "mean"), y=("label", "first"))
        out[name] = {"accuracy_test": round(float(accuracy_score(calls.y, calls.p >= .5)), 4),
                     "auc_test": round(float(roc_auc_score(calls.y, calls.p)), 4)}
    write_json(out, _metrics_dir(p) / "metrics_audio_heads.json")


# ------------------------------------------------------------------ 05 / 07 : robustesse (GPU)
def stage_eval_robustness(p):
    """Notebooks 05 et 07. Têtes de référence et augmentée sous dégradations, sur les mêmes appels."""
    r, seed = p["robustness"], p["seed"]
    d = load_vishguard(p)
    seg = d["segments"]
    chosen = balanced_test_calls(seg, r["n_per_class"], seed)
    sub = seg[seg.sample_id.isin(chosen) & (seg.split == "test")].reset_index(drop=True)
    clean = _stack(d["embeddings"], sub) if "embeddings" in d else None

    pool_rows = seg[seg.split == "test"].sample(min(r["babble_pool"], int((seg.split == "test").sum())),
                                                random_state=seed)
    pool = [load_seg(x.abs_path, x.start_sec, x.end_sec) for x in pool_rows.itertuples()]
    conds = build_conditions(pool, r["mulaw_normalize"])
    heads = _load_heads(p, require_aug=True)

    xl = _xlsr(p)
    table, calls = evaluate_conditions(heads, sub, conds, xl.embed_items, clean, p["robustness"]["threshold"])
    xl.close()

    mdir = _metrics_dir(p)
    ref = table[(table.tete == "reference") & table.condition.isin(NB05_CONDITIONS)]
    write_json({"n_calls": len(chosen), "n_segments": len(sub), "mulaw_normalize": r["mulaw_normalize"],
                "results": {row.condition: {k: v for k, v in row._asdict().items() if k not in ("Index", "tete", "condition")}
                            for row in ref.itertuples()}}, mdir / "metrics_channel_robustness.json")
    table.to_csv(ensure_parent(mdir / "07_resultats_robustesse.csv"), index=False)
    write_json({c: paired_fp_mcnemar(calls, "reference", "augmentee", c) for c in conds}, mdir / "robustness_mcnemar.json")


STAGES = {
    "transcribe": stage_transcribe,
    "transcribe_noisy": lambda p: stage_transcribe(p, noisy=True),
    "train_text": stage_train_text,
    "audit_acoustic": stage_audit_acoustic,
    "augment_train": stage_augment_train,
    "train_audio_augmented": stage_train_audio_augmented,
    "eval_robustness": stage_eval_robustness,
}