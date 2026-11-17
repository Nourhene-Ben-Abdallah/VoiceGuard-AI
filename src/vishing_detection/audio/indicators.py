"""Indicateurs de bruit et de spectre par segment (notebooks 06, 08, 09 : définition identique).

Ce sont des mesures de NIVEAU et d'équilibre spectral, pas des détecteurs de bruit : le notebook 06 montre
que seuls le pic et le niveau séparent les classes, et que le bruit lui-même n'est pas un raccourci.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import welch

SR = 16000
FEATS = ["noise_floor_db", "dyn_range_db", "level_db", "digital_silence",
         "hf_ratio_db", "tel_band_ratio", "spec_flatness", "peak"]


def noise_indicators(y: np.ndarray, sr: int = SR) -> dict[str, float]:
    import librosa

    y = np.asarray(y, dtype=np.float32)
    if len(y) < 2048:
        y = np.pad(y, (0, 2048 - len(y)))
    rms = librosa.feature.rms(y=y, frame_length=400, hop_length=160)[0]
    db = 20 * np.log10(rms + 1e-9)
    f, p = welch(y, fs=sr, nperseg=1024)
    tot = p.sum() + 1e-18
    flat = librosa.feature.spectral_flatness(y=y, n_fft=512, hop_length=160)[0]
    return {
        "noise_floor_db": float(np.percentile(db, 10)),      # niveau des moments les plus calmes
        "dyn_range_db": float(np.percentile(db, 95) - np.percentile(db, 10)),
        "level_db": float(20 * np.log10(np.sqrt(np.mean(y**2)) + 1e-9)),
        "digital_silence": float((rms < 1e-4).mean()),       # pauses exactement nulles (typique du TTS)
        "hf_ratio_db": float(10 * np.log10(p[f >= 4000].sum() / tot + 1e-18)),
        "tel_band_ratio": float(p[(f >= 300) & (f <= 3400)].sum() / tot),
        "spec_flatness": float(flat.mean()),
        "peak": float(np.abs(y).max()),
    }
