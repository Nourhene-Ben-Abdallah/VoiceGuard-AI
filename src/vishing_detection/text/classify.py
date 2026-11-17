"""Classification des transcriptions : troncature, TF-IDF + LR, inférence XLM-R, métriques (notebooks 02, 03)."""
from __future__ import annotations

import gc

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.pipeline import make_pipeline

TRUNC_WORDS = 25   # le plus court appel VISHGUARD compte 26 mots : la troncature supprime l'indice de longueur
MAX_LEN = 256


def trunc(text: str, n: int = TRUNC_WORDS) -> str:
    return " ".join(str(text).split()[:n])


def make_tfidf(seed: int = 42):
    return make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                         LogisticRegression(max_iter=1000, random_state=seed))


def top_features(pipe, k: int = 20) -> tuple[list[str], list[str]]:
    """Mots les plus associés à la classe 0 (légitime) et à la classe 1 (vishing)."""
    vec, clf = pipe.steps[0][1], pipe.steps[-1][1]
    names, coef = np.array(vec.get_feature_names_out()), clf.coef_[0]
    order = np.argsort(coef)
    return names[order[:k]].tolist(), names[order[::-1][:k]].tolist()


def full_metrics(y, p, thr: float = 0.5) -> dict:
    y, p = np.asarray(y), np.asarray(p)
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    m = dict(n=int(len(y)), accuracy=accuracy_score(y, pred),
             precision=precision_score(y, pred, zero_division=0), recall=recall_score(y, pred, zero_division=0),
             f1=f1_score(y, pred, zero_division=0), tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))
    m["roc_auc"] = roc_auc_score(y, p) if len(np.unique(y)) == 2 else float("nan")
    return {k: (round(float(v), 4) if isinstance(v, float) else v) for k, v in m.items()}


def predict_xlmr(model_dir, texts, batch_size: int = 32, max_len: int = MAX_LEN, device: str | None = None) -> np.ndarray:
    """Probabilité de la classe 1 pour chaque texte, avec un modèle XLM-R sauvegardé (sans réentraîner)."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(str(model_dir))
    mdl = AutoModelForSequenceClassification.from_pretrained(str(model_dir)).to(device).eval()
    texts, out = list(texts), []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            enc = tok(texts[i:i + batch_size], truncation=True, max_length=max_len,
                      padding=True, return_tensors="pt").to(device)
            out.append(torch.softmax(mdl(**enc).logits.float(), dim=-1)[:, 1].cpu().numpy())
    del mdl
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    return np.concatenate(out) if out else np.array([])
