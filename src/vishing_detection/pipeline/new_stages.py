"""Étapes de pipeline issues des notebooks 01 à 09 (à enregistrer à côté de celles de run_stage.py).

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
from vishing_detection.audio.calibration import (CAL_FEATS, choose_best, filter_grid, grid_distance,
                                                 scaled_variants)
from vishing_detection.audio.conditions import NB05_CONDITIONS, build_conditions, narrowband_conditions
from vishing_detection.audio.embeddings import XLSR
from vishing_detection.audio.degradations import mix_snr, narrowband
from vishing_detection.audio.indicators import FEATS, noise_indicators
from vishing_detection.audio.io import duration_sec, load_16k, load_seg
from vishing_detection.audio.segment import segment_bounds
from vishing_detection.data.robocalls import download_audio, load_metadata, select_audio, unique_transcripts
from vishing_detection.evaluation.real_world import robocall_summary
from vishing_detection.evaluation.robustness import evaluate_conditions, paired_fp_mcnemar
from vishing_detection.evaluation.stats import auc_ci, detection_rate, mcnemar_exact
from vishing_detection.pipeline.common import (attach_audio_paths, balanced_test_calls, ensure_parent, load_vishguard,
                                               write_json)
from vishing_detection.text.classify import make_tfidf, predict_xlmr, trunc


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


def _robocall_meta(p) -> pd.DataFrame:
    """Métadonnées des robocalls : fichier local (external.root + external.metadata) s'il existe, sinon téléchargement."""
    ext = p.get("external", {})
    local = Path(ext["root"]) / ext["metadata"] if "root" in ext and "metadata" in ext else None
    src = str(local) if local is not None and local.exists() else None
    kw = {"trunc_words": p["text"]["trunc_words"]}
    return load_metadata(src, **kw) if src else load_metadata(**kw)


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


# ------------------------------------------------------------------ 03 : robocalls, texte (GPU recommandé)
def stage_eval_robocalls_text(p):
    """Notebook 03. Modèles texte entraînés sur VISHGUARD, testés sur les robocalls FTC (sans classe légitime)."""
    r, thr = p["robocalls"], p["robocalls"]["threshold"]
    rc = _robocall_meta(p)
    en_all, zh = rc[rc.language == "en"].reset_index(drop=True), rc[rc.language == "zh"].reset_index(drop=True)

    vg = _text_table(p)
    vg["text"] = vg.text.fillna("")
    vg["text_trunc"] = vg.text.map(lambda t: trunc(t, p["text"]["trunc_words"]))
    tr = vg[vg.split == "train"]
    tf_full, tf_trunc = make_tfidf(p["seed"]).fit(tr.text, tr.label), make_tfidf(p["seed"]).fit(tr.text_trunc, tr.label)
    models = Path(p["paths"]["models_dir"])
    bs = p["text"].get("batch_size", 64)

    en_all["p_xlmr_full"] = predict_xlmr(models / "xlmr_full", en_all.text, bs)
    en_all["p_xlmr_trunc"] = predict_xlmr(models / "xlmr_trunc", en_all.text_trunc, bs)
    en_all["p_tfidf_full"] = tf_full.predict_proba(en_all.text)[:, 1]
    en_all["p_tfidf_trunc"] = tf_trunc.predict_proba(en_all.text_trunc)[:, 1]
    zh["p_xlmr_full"] = predict_xlmr(models / "xlmr_full", zh.text, bs)
    zh["p_xlmr_trunc"] = predict_xlmr(models / "xlmr_trunc", zh.text_trunc, bs)
    en_u = unique_transcripts(en_all)

    cols = {"XLM-R complet": "p_xlmr_full", "XLM-R tronqué 25": "p_xlmr_trunc",
            "TF-IDF complet": "p_tfidf_full", "TF-IDF tronqué 25": "p_tfidf_trunc"}
    summ = robocall_summary(en_u, cols, thr, n_boot=r["n_boot"], seed=p["seed"])
    summ["taux_tous_appels"] = [round(detection_rate(en_all[c], thr)["rate"], 4) for c in cols.values()]
    write_json({"counts": {"en": len(en_all), "en_unique": len(en_u), "zh": len(zh), "campaigns": int(rc.campaign.nunique())},
                "detection_rate": summ.to_dict("records"),
                "mandarin": {"xlmr_complet": detection_rate(zh.p_xlmr_full, thr)["rate"],
                             "xlmr_tronque": detection_rate(zh.p_xlmr_trunc, thr)["rate"], "n": len(zh)},
                "negatives": None}, _metrics_dir(p) / "metrics_robocall.json")
    en_all.drop(columns=["norm"]).assign(text=lambda d: d.text.str.slice(0, 300)).to_csv(
        ensure_parent(_metrics_dir(p) / "robocall_predictions.csv"), index=False)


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


# ------------------------------------------------------------------ 04 / 08 : robocalls, audio (GPU)
def _robocalls_audio(p, key: str, suffix: str):
    """Protocole commun. `key` choisit la configuration dans params.yaml (robocalls_audio_full = nb 04, _sample = nb 08)."""
    cfg, thr, seed = p[key], p["robocalls"]["threshold"], p["seed"]
    rc = _robocall_meta(p)
    meta = rc[rc.language.isin(cfg["languages"])]
    if cfg.get("suffixes"):
        meta = meta[meta.file_name.str.endswith(tuple(cfg["suffixes"]))]
    if cfg.get("n_files"):
        meta = meta.sample(min(cfg["n_files"], len(meta)), random_state=seed)
    meta = download_audio(meta.reset_index(drop=True), p["paths"]["robocall_audio_dir"])
    meta = meta[meta.wav.notna()].reset_index(drop=True)
    meta["duration"] = [duration_sec(w) for w in meta.wav]
    meta["unique"] = ~meta.duplicated("norm")

    items, owner, first_seg = [], [], {}
    for i, r in enumerate(meta.itertuples()):
        for k, (s, e) in enumerate(segment_bounds(r.duration, cfg["window"], cfg["hop"], cfg["max_segments"], cfg.get("min_tail"))):
            items.append((r.wav, s, e, f"{r.file_name}|{k}"))
            owner.append((i, k))
            if k == 0:
                first_seg[i] = (r.wav, s, e)
    xl = _xlsr(p)
    E = xl.embed_items(items)
    xl.close()
    own = pd.DataFrame(owner, columns=["i", "k"])

    heads = _load_heads(p, require_aug=cfg["use_augmented_head"])
    for hname, head in heads.items():
        if hname == "augmentee" and not cfg["use_augmented_head"]:
            continue
        own["p_" + hname] = head.predict_proba(E)[:, 1]
        g = own.groupby("i")["p_" + hname]
        meta["p_" + hname] = g.mean()
        if hname == "reference":
            meta["p_ref_premier"] = own[own.k == 0].set_index("i")["p_reference"]
            meta["p_ref_max"] = g.max()
    # indicateurs sur la première fenêtre (alimentent la calibration du notebook 09) : calculés AVANT de retirer
    # les fichiers sans segment, car first_seg est indexé par la position dans meta
    ind = pd.DataFrame([{"file_name": meta.file_name.iloc[i], **noise_indicators(load_seg(*seg_i))}
                        for i, seg_i in first_seg.items()])
    ind.to_parquet(ensure_parent(Path(p["paths"]["features_dir"]) / f"robocall_indicators_{suffix}.parquet"), index=False)
    meta = meta.dropna(subset=["p_reference"]).reset_index(drop=True)

    cols = {"Audio référence (moyenne)": "p_reference", "Audio référence (1er segment)": "p_ref_premier",
            "Audio référence (max)": "p_ref_max"}
    if "p_augmentee" in meta:
        cols["Audio augmentée (moyenne)"] = "p_augmentee"
    en = meta[meta.language == "en"]
    en_u = en[en["unique"]]
    res = {"counts": {"fichiers": len(meta), "en": len(en), "en_uniques": len(en_u), "segments": len(items)},
           "tous_en": robocall_summary(en, cols, thr, n_boot=p["robocalls"]["n_boot"], seed=seed).to_dict("records"),
           "uniques_en": robocall_summary(en_u, cols, thr, n_boot=p["robocalls"]["n_boot"], seed=seed).to_dict("records")}
    zh = meta[meta.language == "zh"]
    if len(zh):
        res["mandarin"] = {c: detection_rate(zh[c], thr)["rate"] for c in cols.values()}
    if "p_augmentee" in meta:
        res["mcnemar_ref_vs_aug_uniques"] = mcnemar_exact(en_u.p_reference >= thr, en_u.p_augmentee >= thr)
    write_json(res, _metrics_dir(p) / f"metrics_robocall_audio_{suffix}.json")
    meta.drop(columns=["text", "transcript", "wav"], errors="ignore").to_csv(
        ensure_parent(_metrics_dir(p) / f"scores_robocalls_audio_{suffix}.csv"), index=False)
    np.savez_compressed(Path(p["paths"]["features_dir"]) / f"robocall_embeddings_{suffix}.npz", embeddings=E,
                        file_index=own.i.to_numpy(), seg_index=own.k.to_numpy())


def stage_eval_robocalls_audio(p):
    """Notebook 04 : tous les robocalls, fenêtres chevauchantes, tête de référence."""
    _robocalls_audio(p, "robocalls_audio_full", "full")


def stage_eval_robocalls_audio_sample(p):
    """Notebook 08 : 400 robocalls échantillonnés, fenêtres de 10 s, têtes de référence et augmentée."""
    _robocalls_audio(p, "robocalls_audio_sample", "sample")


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


# ------------------------------------------------------------------ 09 : bande étroite calibrée (GPU)
def stage_eval_narrowband(p):
    """Notebook 09. Filtre choisi parmi 40 combinaisons pour rapprocher les indicateurs des robocalls (sans bruit ajouté)."""
    cfg, seed = p["narrowband"], p["seed"]
    robo = pd.read_parquet(Path(p["paths"]["features_dir"]) / "robocall_indicators_sample.parquet")
    target = {f: float(robo[f].median()) for f in CAL_FEATS}
    scale = {f: float(robo[f].quantile(.75) - robo[f].quantile(.25)) for f in CAL_FEATS}

    d = load_vishguard(p)
    seg = d["segments"]
    full = seg[((seg.end_sec - seg.start_sec) >= 9.99) & (seg.label == 0) & (seg.split == "train")]
    cal = full.sort_values("start_sec").groupby("sample_id").head(1).sample(
        min(cfg["n_calibration_calls"], full.sample_id.nunique()), random_state=seed)
    waves = [load_seg(x.abs_path, x.start_sec, x.end_sec) for x in cal.itertuples()]

    grid = []
    for f in filter_grid():
        meds = pd.DataFrame([noise_indicators(narrowband(y, lp=f["lp"], hp=f["hp"], order=f["order"])) for y in waves]).median()
        row = {**f, **{k: float(meds[k]) for k in FEATS}}
        row["distance"] = grid_distance(row, target, scale)
        grid.append(row)
    best = choose_best(grid)
    variants = scaled_variants(best, cfg["wider"], cfg["narrower"])
    pd.DataFrame(grid).sort_values("distance").to_csv(ensure_parent(_metrics_dir(p) / "calibration_grid.csv"), index=False)

    chosen = balanced_test_calls(seg, cfg["n_per_class"], seed)
    sub = seg[seg.sample_id.isin(chosen) & (seg.split == "test")].reset_index(drop=True)
    clean = _stack(d["embeddings"], sub) if "embeddings" in d else None
    heads = _load_heads(p, require_aug=True)
    xl = _xlsr(p)
    table, calls = evaluate_conditions(heads, sub, narrowband_conditions(variants), xl.embed_items, clean,
                                       p["robustness"]["threshold"])
    xl.close()

    write_json({"filtre_calibre": {k: best[k] for k in ("hp", "lp", "order")},
                "indicateurs_apres_filtre": {k: best[k] for k in FEATS},
                "cible_robocalls": {k: float(robo[k].median()) for k in FEATS},
                "variantes": variants, "n_calls": len(chosen), "resultats": table.to_dict("records"),
                "mcnemar_ref_vs_aug": {c: paired_fp_mcnemar(calls, "reference", "augmentee", c) for c in variants} | {
                    "propre": paired_fp_mcnemar(calls, "reference", "augmentee", "propre")},
                "avertissement": "calibration partielle : le plancher de bruit n'est pas calibrable sans ajouter de bruit"},
               _metrics_dir(p) / "metrics_calibrated_narrowband.json")


STAGES = {
    "transcribe": stage_transcribe,
    "transcribe_noisy": lambda p: stage_transcribe(p, noisy=True),
    "train_text": stage_train_text,
    "eval_robocalls_text": stage_eval_robocalls_text,
    "audit_acoustic": stage_audit_acoustic,
    "augment_train": stage_augment_train,
    "train_audio_augmented": stage_train_audio_augmented,
    "eval_robocalls_audio": stage_eval_robocalls_audio,
    "eval_robocalls_audio_sample": stage_eval_robocalls_audio_sample,
    "eval_robustness": stage_eval_robustness,
    "eval_narrowband": stage_eval_narrowband,
}
