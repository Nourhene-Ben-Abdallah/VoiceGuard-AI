"""FTC Robocalls (NCSU) : métadonnées, doublons, campagnes, téléchargement. Jeu de test hors domaine uniquement.

Aucune classe légitime : on ne mesure qu'un taux de détection. Les fichiers sont téléchargés à l'exécution
et ne sont jamais redistribués avec le dépôt (voir docs/datasets.md pour la licence).
"""
from __future__ import annotations

import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

BASE_URL = "https://raw.githubusercontent.com/wspr-ncsu/robocall-audio-dataset/main/"


def load_metadata(source: str = BASE_URL + "metadata.csv", trunc_words: int = 25) -> pd.DataFrame:
    """Charge metadata.csv (URL ou chemin local) et ajoute : text, n_words, norm, campaign, text_trunc."""
    from vishing_detection.text.classify import trunc

    rc = pd.read_csv(source)
    rc["text"] = rc.transcript.fillna("").str.strip()
    rc["n_words"] = rc.text.str.split().str.len()
    rc["norm"] = rc.text.str.lower().str.split().str.join(" ")     # clé de déduplication
    rc["campaign"] = rc.case_details
    rc["text_trunc"] = rc.text.map(lambda t: trunc(t, trunc_words))
    return rc


def unique_transcripts(df: pd.DataFrame) -> pd.DataFrame:
    """Une ligne par transcription distincte (≈ 41 % de doublons exacts en anglais)."""
    return df.drop_duplicates("norm").reset_index(drop=True)


def per_campaign_rate(df: pd.DataFrame, score_col: str, threshold: float = 0.5) -> pd.Series:
    """Taux de détection par campagne."""
    return df.groupby("campaign")[score_col].apply(lambda s: float((s >= threshold).mean()))


def select_audio(meta: pd.DataFrame, lang: str = "en", n: int = 400, seed: int = 42) -> pd.DataFrame:
    """Échantillon aléatoire (graine fixe) des fichiers audio d'une langue."""
    m = meta[(meta.language == lang) & meta.file_name.str.endswith(("_normalized.wav", "_left.wav"))]
    return m.sample(min(n, len(m)), random_state=seed).reset_index(drop=True)


def download_audio(meta: pd.DataFrame, dst_dir: str | Path, workers: int = 8, tries: int = 3,
                   base_url: str = BASE_URL) -> pd.DataFrame:
    """Télécharge les WAV et ajoute la colonne `wav` (None si échec)."""
    import soundfile as sf

    dst_dir = Path(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    def one(fn: str):
        dst = dst_dir / Path(fn).name
        if dst.exists() and dst.stat().st_size > 1000:
            return str(dst)
        for k in range(tries):
            try:
                urllib.request.urlretrieve(base_url + urllib.parse.quote(fn), dst)
                sf.info(str(dst))      # vérifie que le fichier est un WAV valide
                return str(dst)
            except Exception:
                time.sleep(1.5 * (k + 1))
        return None

    with ThreadPoolExecutor(workers) as ex:
        paths = list(ex.map(one, meta.file_name))
    out = meta.copy()
    out["wav"] = paths
    return out
