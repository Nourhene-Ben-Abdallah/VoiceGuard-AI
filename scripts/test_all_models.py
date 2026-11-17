"""Teste, SANS rien réentraîner, tous les modèles présents en local sur le jeu de test VISHGUARD.

    python scripts/test_all_models.py                 # audio + texte
    python scripts/test_all_models.py --skip-text     # audio seulement (secondes)

Lit : params.yaml, data/processed/{segments,manifest}.parquet, data/features/*embeddings*.parquet,
      data/processed/transcripts/transcripts.parquet, models/head_audio_*.joblib, models/xlmr_*.
Écrit uniquement : reports/test_models/test_all_models.json (ne touche pas à reports/metrics/).
Compare avec reports/metrics/metrics_text.json (valeurs des notebooks) quand il existe.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from vishing_detection.evaluation.robustness import call_metrics, call_scores
from vishing_detection.pipeline.common import load_params, write_json

EMB_CANDIDATES = ("data/features/embeddings.parquet", "data/features/vishguard_embeddings.parquet")
TEXT_KEYS = ["text_xlmr", "tfidf_lr", "n_words_lr", "duration_lr",
             "text_xlmr_trunc", "tfidf_lr_trunc", "tfidf_lot_cv", "tfidf_lot_cv_trunc"]


def audio_heads(p: dict, emb_path: str) -> dict:
    seg = pd.read_parquet(p["paths"]["segments"])[["segment_id", "sample_id", "label", "split"]]
    emb = pd.read_parquet(emb_path)
    if not {"segment_id", "embedding"} <= set(emb.columns):
        return {"erreur": f"colonnes inattendues : {list(emb.columns)}"}
    d = seg.merge(emb[["segment_id", "embedding"]], on="segment_id")
    test = d[d.split == "test"].reset_index(drop=True)
    if test.empty:
        return {"erreur": "aucun segment de test ne correspond à ces embeddings",
                "segments_total": len(seg), "segments_avec_embedding": len(d)}
    X = np.stack(test.embedding.to_numpy())
    models, out = Path(p["paths"]["models_dir"]), {"segments_sans_embedding": len(seg) - len(d)}
    for name in ("reference", "augmentee"):
        f = models / f"head_audio_{name}.joblib"
        if not f.exists():
            out[name] = "tête absente"
            continue
        try:
            calls = call_scores(joblib.load(f), X, test.sample_id.values, test.label.values)
            out[name] = {"n_appels_test": int(len(calls)), **call_metrics(calls, 0.5)}
        except Exception as e:                       # ex. dimension d'embedding différente
            out[name] = {"erreur": f"{type(e).__name__}: {e}"}
    return out


def text_models(p: dict) -> dict:
    from vishing_detection.pipeline.new_stages import _text_table
    from vishing_detection.text.evaluate import build_metrics_text

    m = Path(p["paths"]["models_dir"])
    for d in ("xlmr_full", "xlmr_trunc"):
        if not (m / d).exists():
            return {"erreur": f"{m / d} introuvable"}
    res, _ = build_metrics_text(_text_table(p), m / "xlmr_full", m / "xlmr_trunc", None, None, p["seed"], batch_size=16)
    return {k: res[k]["global"] for k in TEXT_KEYS if k in res}


def show(title: str, rows: dict, ref: dict | None = None) -> None:
    print(f"\n== {title}")
    for k, v in rows.items():
        if not isinstance(v, dict) or "accuracy" not in v:
            print(f"  {k:22} {v}")
            continue
        extra = ""
        if ref and k in ref and "global" in ref[k]:
            d = v["accuracy"] - ref[k]["global"]["accuracy"]
            extra = f"   (notebooks : {ref[k]['global']['accuracy']:.4f}, écart {d:+.4f})"
        auc = v.get("roc_auc", v.get("auc"))
        print(f"  {k:22} accuracy {v['accuracy']:.4f}   AUC {auc:.4f}{extra}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--params", default="params.yaml")
    ap.add_argument("--skip-text", action="store_true")
    a = ap.parse_args(argv)
    p, report = load_params(a.params), {}

    for emb in EMB_CANDIDATES:
        if Path(emb).exists():
            report[f"audio:{emb}"] = r = audio_heads(p, emb)
            show(f"Têtes audio sur le test, embeddings = {emb}", r)
        else:
            print(f"\n(absent : {emb})")

    if not a.skip_text:
        ref_path = Path(p["paths"]["metrics_dir"]) / "metrics_text.json"
        ref = json.loads(ref_path.read_text(encoding="utf-8")) if ref_path.exists() else None
        report["texte"] = r = text_models(p)
        show("Modèles texte sur le test (413 appels attendus)", r, ref)

    out = write_json(report, "reports/test_models/test_all_models.json")
    print(f"\nRapport : {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
