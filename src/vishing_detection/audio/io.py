"""Chargement audio : segments et fichiers complets, mono, 16 kHz, float32 (notebooks 04 à 09)."""
from __future__ import annotations

import numpy as np
import soundfile as sf

SR = 16000


def _to_mono_16k(y: np.ndarray, file_sr: int, sr: int = SR) -> np.ndarray:
    y = y.mean(axis=1)
    if file_sr != sr:
        import librosa

        y = librosa.resample(y, orig_sr=file_sr, target_sr=sr)
    return y.astype(np.float32)


def load_seg(path, start_sec: float, end_sec: float, sr: int = SR) -> np.ndarray:
    """Charge [start_sec, end_sec] d'un fichier, mono, rééchantillonné à `sr`."""
    info = sf.info(str(path))
    y, file_sr = sf.read(str(path), start=int(start_sec * info.samplerate), stop=int(end_sec * info.samplerate),
                         dtype="float32", always_2d=True)
    return _to_mono_16k(y, file_sr, sr)


def load_16k(path, sr: int = SR) -> np.ndarray:
    """Charge un fichier entier, mono, 16 kHz."""
    y, file_sr = sf.read(str(path), dtype="float32", always_2d=True)
    return _to_mono_16k(y, file_sr, sr)


def duration_sec(path) -> float:
    info = sf.info(str(path))
    return info.frames / info.samplerate
