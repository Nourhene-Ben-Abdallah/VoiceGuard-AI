"""Utilitaires communs aux étapes du pipeline : paramètres, chemins, tables VISHGUARD."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import yaml

AUDIO_EXT = (".wav", ".flac", ".mp3", ".ogg")


def load_params(path: str | Path = "params.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_parent(path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def write_json(obj, path: str | Path) -> Path:
    p = ensure_parent(path)
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    return p


def index_audio(root: str | Path) -> dict[str, str]:
    """{nom de fichier: chemin complet} pour tous les fichiers audio sous root."""
    idx = {}
    for dp, _, fns in os.walk(root):
        for f in fns:
            if f.lower().endswith(AUDIO_EXT):
                idx[f] = os.path.join(dp, f)
    return idx


def attach_audio_paths(df: pd.DataFrame, root: str | Path | None = None, col: str = "audio_path") -> pd.DataFrame:
    """Ajoute `abs_path`.

    1) si le chemin du manifest existe tel quel (relatif au dossier courant ou absolu), il est utilisé ;
    2) sinon, résolution par nom de fichier sous `root` (cas d'un manifest produit sur une autre machine).
    `root` est facultatif : inutile quand les audio_path du manifest sont valides.
    """
    idx = index_audio(root) if root and Path(root).exists() else {}

    def resolve(p):
        if Path(p).exists():
            return str(Path(p))
        return idx.get(os.path.basename(p))

    out = df.copy()
    out["abs_path"] = out[col].map(resolve)
    missing = int(out["abs_path"].isna().sum())
    if missing:
        raise FileNotFoundError(f"{missing} fichiers audio introuvables : vérifier audio_path dans le manifest "
                                f"ou renseigner paths.audio_root (actuellement : {root})")
    return out


def load_vishguard(p: dict) -> dict[str, pd.DataFrame]:
    """manifest (appels), segments, embeddings propres (si présents), avec chemins audio résolus."""
    paths = p["paths"]
    out = {"manifest": pd.read_parquet(paths["manifest"])}
    seg = pd.read_parquet(paths["segments"])
    out["segments"] = attach_audio_paths(seg, paths.get("audio_root"))
    if Path(paths["embeddings"]).exists():
        out["embeddings"] = pd.read_parquet(paths["embeddings"])[["segment_id", "embedding"]]
    return out


def balanced_test_calls(segments: pd.DataFrame, n_per_class: int, seed: int) -> list:
    """Appels de test équilibrés (même tirage que les notebooks 05 et 09 : un seul générateur, classe 0 puis 1)."""
    import numpy as np

    calls = segments[segments.split == "test"].groupby("sample_id").label.first()
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.choice(calls[calls == c].index.values, min(n_per_class, int((calls == c).sum())),
                                      replace=False) for c in (0, 1)]).tolist()
