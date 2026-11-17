"""Dégradations audio (canal téléphonique, bruit, égalisation) et recettes d'augmentation.

Module NOUVEAU, distinct de audio/augment.py (existant, non touché) pour ne rien casser des étapes déjà en place.

Regroupe ce qui était dupliqué dans les notebooks 05, 07 et 09. Tout travaille à 16 kHz, en float32.

ATTENTION µ-law : le notebook 05 normalisait le pic avant la compression, le notebook 07 non. Les deux
donnent des résultats différents (faux positifs 10,7 % contre 48,7 % pour la tête de référence). Le
paramètre `normalize` rend le choix explicite : False = notebook 07, True = notebook 05.
"""
from __future__ import annotations

import zlib

import numpy as np
from scipy.signal import butter, resample_poly, sosfilt

SR = 16000


def rng_for(key: str) -> np.random.Generator:
    """Générateur déterministe par clé (identifiant de segment + condition)."""
    return np.random.default_rng(zlib.crc32(key.encode()))


# ---------------- Canal téléphonique ----------------
def telephone(y: np.ndarray, sr: int = SR, low: float = 300.0, high: float = 3400.0) -> np.ndarray:
    """Bande 300-3400 Hz, passage par 8 kHz, retour à 16 kHz."""
    sos = butter(4, [low, high], btype="band", fs=sr, output="sos")
    y = sosfilt(sos, y)
    y = resample_poly(y, 1, 2)
    y = resample_poly(y, 2, 1)
    return y.astype(np.float32)


def mu_law(y: np.ndarray, mu: float = 255.0, normalize: bool = False) -> np.ndarray:
    """Compression/quantification µ-law 8 bits (G.711). Voir l'avertissement du module sur `normalize`."""
    if normalize:
        y = y / (np.max(np.abs(y)) + 1e-9)
    y = np.clip(y, -1, 1)
    c = np.sign(y) * np.log1p(mu * np.abs(y)) / np.log1p(mu)
    q = np.round((c + 1) / 2 * 255) / 255 * 2 - 1
    return (np.sign(q) * ((1 + mu) ** np.abs(q) - 1) / mu).astype(np.float32)


def narrowband(y: np.ndarray, lp: float, hp: float = 0.0, order: int = 4, sr: int = SR) -> np.ndarray:
    """Filtre Butterworth passe-bande (hp > 0) ou passe-bas (notebook 09, sans bruit ajouté)."""
    if hp > 0:
        sos = butter(order, [hp, lp], btype="bandpass", fs=sr, output="sos")
    else:
        sos = butter(order, lp, btype="lowpass", fs=sr, output="sos")
    return sosfilt(sos, y).astype(np.float32)


# ---------------- Bruit ----------------
def colored_noise(n: int, beta: float, rng: np.random.Generator) -> np.ndarray:
    """beta = 0 blanc, 1 rose, 2 brun. Normalisé à écart-type 1."""
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n)
    f[0] = f[1]
    x = np.fft.irfft(spec / f ** (beta / 2), n)
    return (x / (x.std() + 1e-12)).astype(np.float32)


def mix_snr(y: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    """Ajoute `noise` à `y` pour obtenir le rapport signal/bruit demandé.

    Identique à add_noise de audio/augment.py (y compris la répétition d'un bruit trop court via np.resize).
    """
    noise = np.resize(noise, y.shape)
    p_y, p_n = np.mean(y**2) + 1e-12, np.mean(noise**2) + 1e-12
    return (y + np.sqrt(p_y / (p_n * 10 ** (snr_db / 10))) * noise).astype(np.float32)


def measured_snr(clean: np.ndarray, noise_part: np.ndarray) -> float:
    return float(10 * np.log10((np.mean(clean**2) + 1e-12) / (np.mean(noise_part**2) + 1e-12)))


# ---------------- Réverbération, égalisation, gain ----------------
def reverb(y: np.ndarray, rng: np.random.Generator, sr: int = SR) -> np.ndarray:
    rt60 = rng.uniform(0.2, 0.7)
    t = np.arange(int(rt60 * sr)) / sr
    ir = rng.standard_normal(len(t)) * np.exp(-6.9 * t / rt60)
    ir[0] = 1.0
    out = np.convolve(y, ir / np.abs(ir).sum() * 3)[: len(y)]
    return (out * (np.std(y) + 1e-9) / (np.std(out) + 1e-9)).astype(np.float32)


def spectral_tilt(y: np.ndarray, db_per_oct: float, ref: float = 1000.0, sr: int = SR) -> np.ndarray:
    """Pente spectrale (dB/octave autour de ref), gain borné à ±20 dB, énergie conservée."""
    Y = np.fft.rfft(y)
    f = np.fft.rfftfreq(len(y), 1 / sr)
    f[0] = f[1]
    g = np.clip(db_per_oct * np.log2(f / ref), -20, 20)
    out = np.fft.irfft(Y * 10 ** (g / 20), len(y))
    return (out * (np.std(y) + 1e-9) / (np.std(out) + 1e-9)).astype(np.float32)


def random_eq(y: np.ndarray, rng: np.random.Generator, sr: int = SR) -> np.ndarray:
    """Pente aléatoire (±3 dB/oct) + 1 à 3 bosses/creux gaussiens (150-6000 Hz, ±8 dB)."""
    Y = np.fft.rfft(y)
    f = np.fft.rfftfreq(len(y), 1 / sr)
    f[0] = f[1]
    g = rng.uniform(-3, 3) * np.log2(f / 1000.0)
    for _ in range(rng.integers(1, 4)):
        f0 = np.exp(rng.uniform(np.log(150), np.log(6000)))
        w, amp = rng.uniform(0.3, 1.0), rng.uniform(-8, 8)
        g = g + amp * np.exp(-0.5 * (np.log2(f / f0) / w) ** 2)
    out = np.fft.irfft(Y * 10 ** (np.clip(g, -20, 20) / 20), len(y))
    return (out * (np.std(y) + 1e-9) / (np.std(out) + 1e-9)).astype(np.float32)


def random_gain(y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Normalise le pic à une valeur aléatoire 0,5-1,0 : pic et niveau ne doivent pas signaler la classe."""
    return (y / (np.abs(y).max() + 1e-9) * rng.uniform(0.5, 1.0)).astype(np.float32)


# ---------------- Recettes d'augmentation d'entraînement (notebook 07) ----------------
RECIPES = ["propre", "tel", "mulaw", "tel+mulaw", "blanc", "rose", "brun", "reverb",
           "tel+bruit", "reverb+bruit", "eq", "eq+bruit", "eq+tel"]
_W = np.array([.06, .09, .06, .08, .11, .09, .05, .08, .09, .06, .12, .06, .05])
WEIGHTS = _W / _W.sum()


def _noise_of(kind: str, n: int, rng: np.random.Generator) -> np.ndarray:
    return colored_noise(n, {"blanc": 0, "rose": 1, "brun": 2}[kind], rng)


def augment(y: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, str]:
    """Tire une recette indépendamment du label et l'applique. Retourne (signal, nom de la recette).

    SNR tiré dans 5-30 dB, pente dans ±3 dB/oct : toute condition hors de ces plages est « inédite »
    pour la tête augmentée (bruit blanc 0 dB, pente -8 dB/oct, passe-bas 2,5 kHz...).
    """
    r = RECIPES[rng.choice(len(RECIPES), p=WEIGHTS)]
    snr = rng.uniform(5, 30)
    if r == "propre":
        out = y
    elif r == "tel":
        out = telephone(y)
    elif r == "mulaw":
        out = mu_law(y)
    elif r == "tel+mulaw":
        out = mu_law(telephone(y))
    elif r in ("blanc", "rose", "brun"):
        out = mix_snr(y, _noise_of(r, len(y), rng), snr)
    elif r == "reverb":
        out = reverb(y, rng)
    elif r == "tel+bruit":
        out = mix_snr(telephone(y), _noise_of(rng.choice(["blanc", "rose"]), len(y), rng), snr)
    elif r == "reverb+bruit":
        out = mix_snr(reverb(y, rng), _noise_of(rng.choice(["blanc", "rose"]), len(y), rng), snr)
    elif r == "eq":
        out = random_eq(y, rng)
    elif r == "eq+bruit":
        out = mix_snr(random_eq(y, rng), _noise_of(rng.choice(["blanc", "rose"]), len(y), rng), snr)
    else:  # eq+tel
        out = telephone(random_eq(y, rng))
    return random_gain(out[: len(y)], rng), r


# ---------------- Babillage (notebook 07, condition inédite) ----------------
def babble(y: np.ndarray, pool: list[np.ndarray], rng: np.random.Generator, snr_db: float, k: int = 4) -> np.ndarray:
    """Somme de k extraits de parole d'autres appels, mélangée à y au SNR demandé."""
    n = len(y)
    parts = []
    for i in rng.choice(len(pool), size=min(k, len(pool)), replace=False):
        z = pool[i]
        z = np.tile(z, int(np.ceil(n / len(z))))[:n]
        parts.append(z / (np.std(z) + 1e-9))
    return mix_snr(y, np.sum(parts, axis=0).astype(np.float32), snr_db)
