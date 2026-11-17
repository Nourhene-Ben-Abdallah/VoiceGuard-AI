"""Découpage en fenêtres de 10 s (README 5.3 ; notebooks 04 et 08)."""
from __future__ import annotations


def segment_bounds(duration: float, seg: float = 10.0, hop: float = 5.0, max_segments: int | None = None,
                   min_tail: float | None = None) -> list[tuple[float, float]]:
    """Bornes (début, fin) des fenêtres.

    - Protocole du notebook 04 : seg=10, hop=5 (chevauchement), min_tail=None. Un appel plus court qu'une fenêtre
      donne une seule fenêtre [0, durée].
    - Protocole du notebook 08 : seg=10, hop=10, min_tail=3. Une dernière fenêtre plus courte est gardée
      seulement si elle dure au moins min_tail secondes (sinon elle est ignorée, y compris pour un appel très court).
    """
    if duration <= 0:
        return []
    bounds, start = [], 0.0
    while start + seg <= duration + 1e-9:
        bounds.append((round(start, 3), round(start + seg, 3)))
        start += hop
    if min_tail is not None:
        last_end = bounds[-1][1] if bounds else 0.0
        if duration - last_end >= min_tail:
            bounds.append((round(last_end, 3), round(duration, 3)))
    elif not bounds:
        bounds = [(0.0, round(duration, 3))]
    return bounds[:max_segments] if max_segments else bounds
