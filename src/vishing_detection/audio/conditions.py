"""Conditions de dégradation pour l'évaluation de robustesse (notebooks 05, 07, 09)."""
from __future__ import annotations

import numpy as np

from vishing_detection.audio.degradations import (babble, colored_noise, mix_snr, mu_law, narrowband, spectral_tilt,
                                             telephone)

# Conditions du notebook 05, dans l'ordre (utilisées pour metrics_channel_robustness.json)
NB05_CONDITIONS = ["propre", "bande_tel_8k", "bande_tel_8k_mulaw", "bruit_15dB", "tel_mulaw_bruit_15dB"]


def build_conditions(pool: list[np.ndarray], mulaw_normalize: bool = False) -> dict:
    """{nom: transform(y, rng) | None}. None = audio propre.

    Conditions « inédites » pour la tête augmentée (hors recettes d'entraînement) : babillage 10 dB, passe-bas 2,5 kHz.
    Hors plage d'entraînement : bruit blanc 0 dB, pente -8 dB/octave.
    mulaw_normalize : False = convention du notebook 07, True = convention du notebook 05.
    """
    mu = lambda y: mu_law(y, normalize=mulaw_normalize)
    return {
        "propre": None,
        "bande_tel_8k": lambda y, rng: telephone(y),
        "bande_tel_8k_mulaw": lambda y, rng: mu(telephone(y)),
        "bruit_15dB": lambda y, rng: mix_snr(y, colored_noise(len(y), 0, rng), 15),
        "tel_mulaw_bruit_15dB": lambda y, rng: mix_snr(mu(telephone(y)), colored_noise(len(y), 0, rng), 15),
        "babillage_10dB": lambda y, rng: babble(y, pool, rng, 10),
        "passe_bas_2500": lambda y, rng: narrowband(y, 2500),
        "bruit_0dB": lambda y, rng: mix_snr(y, colored_noise(len(y), 0, rng), 0),
        "pente_-8dB_oct": lambda y, rng: spectral_tilt(y, -8.0),
    }


def narrowband_conditions(variants: dict[str, dict]) -> dict:
    """{nom: transform} pour les filtres du notebook 09 (variants = sortie de calibration.scaled_variants)."""
    out = {"propre": None}
    for name, f in variants.items():
        out[name] = (lambda hp, lp, order: (lambda y, rng: narrowband(y, lp=lp, hp=hp, order=order)))(f["hp"], f["lp"], f["order"])
    return out
