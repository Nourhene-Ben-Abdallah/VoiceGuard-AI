"""Embeddings Wav2Vec2 XLS-R 300M : moyenne de last_hidden_state par segment, fp32 (README 5.4)."""
from __future__ import annotations

import time
from typing import Callable, Iterable

import numpy as np

from vishing_detection.audio.degradations import rng_for
from vishing_detection.audio.io import SR, load_seg

MODEL_NAME = "facebook/wav2vec2-xls-r-300m"
Item = tuple  # (chemin, début_s, fin_s, clé) ; la clé fixe la graine des dégradations


class XLSR:
    def __init__(self, model_name: str = MODEL_NAME, device: str | None = None):
        import torch
        from transformers import AutoFeatureExtractor, AutoModel

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.extractor = AutoFeatureExtractor.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device).eval()   # fp32, comme le pipeline

    def embed_waveform(self, y: np.ndarray) -> np.ndarray:
        with self.torch.no_grad():
            inp = self.extractor(y, sampling_rate=SR, return_tensors="pt").to(self.device)
            return self.model(**inp).last_hidden_state.mean(dim=1).squeeze(0).cpu().numpy().astype(np.float32)

    def embed_items(self, items: Iterable[Item], transform: Callable | None = None, log_every: int = 250) -> np.ndarray:
        return embed_items(self.embed_waveform, items, transform, log_every)

    def close(self) -> None:
        import gc

        del self.model
        gc.collect()
        if self.device == "cuda":
            self.torch.cuda.empty_cache()


def embed_items(embed_waveform: Callable, items: Iterable[Item], transform: Callable | None = None,
                log_every: int = 250) -> np.ndarray:
    """Charge chaque segment, applique éventuellement transform(y, rng), puis embed_waveform.

    Séparé de la classe XLSR pour pouvoir tester la logique avec un faux extracteur (sans GPU).
    """
    items = list(items)
    vecs, t0 = [], time.time()
    for i, (path, start, end, key) in enumerate(items, 1):
        y = load_seg(path, start, end)
        if transform is not None:
            y = transform(y, rng_for(str(key)))
        vecs.append(embed_waveform(y))
        if log_every and i % log_every == 0:
            print(f"  {i}/{len(items)} segments ({time.time() - t0:.0f}s)")
    return np.stack(vecs) if vecs else np.zeros((0, 0), dtype=np.float32)
