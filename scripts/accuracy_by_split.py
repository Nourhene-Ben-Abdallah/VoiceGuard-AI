"""Accuracy de VISHGUARD sur train / validation / test, SANS réentraîner les têtes audio.

  python scripts/accuracy_by_split.py
- Têtes audio (référence, augmentée) : rejouées depuis models/*.joblib sur les embeddings de data/features/,
  score d'appel = moyenne des scores de segments, seuil 0,5 (comme test_all_models.py).
- Texte : TF-IDF + LR et « nombre de mots seul », RÉ-ENTRAÎNÉS ici sur le train (recette de classify.make_tfidf),
  sur le texte de data/processed/transcripts/transcripts.parquet (scripts d'origine, pas la sortie Whisper).
Une accuracy de train très au-dessus de celle de validation/test signale du surapprentissage.
"""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ORDER = ["train", "val", "validation", "test"]


def acc(y, p, thr=0.5):
    return float(((np.asarray(p) >= thr).astype(int) == np.asarray(y)).mean())


def splits_in(df):
    s = [x for x in ORDER if x in set(df.split)]
    return s + sorted(set(df.split) - set(s))


def audio(args, rows):
    seg = pd.read_parquet(args.segments)[["segment_id", "sample_id", "label", "split"]]
    emb_path = next((p for p in args.embeddings if Path(p).exists()), None)
    if emb_path is None:
        print("(embeddings absents :", args.embeddings, ")"); return
    emb = pd.read_parquet(emb_path)[["segment_id", "embedding"]]
    d = seg.merge(emb, on="segment_id")
    print(f"audio : {len(d)}/{len(seg)} segments avec embedding ({emb_path})")
    for name in ("reference", "augmentee"):
        f = Path(args.models_dir) / f"head_audio_{name}.joblib"
        if not f.exists():
            print(f"(tête absente : {f})"); continue
        head = joblib.load(f)
        d = d.assign(p=head.predict_proba(np.stack(d.embedding.to_numpy()))[:, 1])
        calls = d.groupby("sample_id").agg(p=("p", "mean"), label=("label", "first"), split=("split", "first"))
        for s in splits_in(calls):
            c = calls[calls.split == s]
            rows.append(dict(modele=f"audio XLS-R + LR ({name})", split=s, n_appels=len(c), accuracy=acc(c.label, c.p)))


def text(args, rows):
    t = pd.read_parquet(args.transcripts); m = pd.read_parquet(args.manifest)
    tc = next(x for x in ("text", "transcript", "script") if x in t.columns)
    d = t[["sample_id", tc]].rename(columns={tc: "txt"}).merge(m[["sample_id", "label", "split"]], on="sample_id")
    d["txt"] = d.txt.fillna("").astype(str)
    d["nw"] = d.txt.str.split().str.len().astype(float)
    tr = d[d.split == "train"]
    tf = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                       LogisticRegression(max_iter=1000, random_state=42)).fit(tr.txt, tr.label)
    nw = make_pipeline(StandardScaler(), LogisticRegression()).fit(tr[["nw"]], tr.label)
    maj = int(tr.label.mean() >= 0.5)
    for s in splits_in(d):
        c = d[d.split == s]
        rows.append(dict(modele="texte TF-IDF + LR (ré-entraîné)", split=s, n_appels=len(c), accuracy=acc(c.label, tf.predict_proba(c.txt)[:, 1])))
        rows.append(dict(modele="texte : nombre de mots seul", split=s, n_appels=len(c), accuracy=acc(c.label, nw.predict_proba(c[["nw"]])[:, 1])))
        rows.append(dict(modele="classe majoritaire du train", split=s, n_appels=len(c), accuracy=float((c.label == maj).mean())))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--segments", default="data/processed/segments.parquet")
    ap.add_argument("--manifest", default="data/processed/manifest.parquet")
    ap.add_argument("--transcripts", default="data/processed/transcripts/transcripts.parquet")
    ap.add_argument("--embeddings", nargs="+", default=["data/features/embeddings.parquet", "data/features/vishguard_embeddings.parquet"])
    ap.add_argument("--models-dir", default="models")
    ap.add_argument("--out", default="reports/accuracy_by_split.csv")
    a = ap.parse_args()
    rows = []
    audio(a, rows); text(a, rows)
    r = pd.DataFrame(rows)
    tab = r.pivot(index="modele", columns="split", values="accuracy")[[s for s in ORDER if s in set(r.split)] + sorted(set(r.split) - set(ORDER))]
    n = r.drop_duplicates("split").set_index("split").n_appels
    print("\nAppels par ensemble (texte) :", n.to_dict())
    print((tab * 100).round(1).to_string())
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    r.to_csv(a.out, index=False)
    print("->", a.out)


if __name__ == "__main__":
    main()
