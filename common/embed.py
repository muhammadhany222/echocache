"""Embedding helper (David's module). float32, L2-normalized rows -> inner product == cosine."""
from __future__ import annotations
import numpy as np
from . import config

_models = {}


def get_model(name: str = "minilm"):
    from sentence_transformers import SentenceTransformer
    if name not in _models:
        _models[name] = SentenceTransformer(config.EMB_MODELS.get(name, name))
    return _models[name]


def embed(texts, model_name: str = "minilm", batch_size: int = 256, show_progress: bool = False) -> np.ndarray:
    m = get_model(model_name)
    return m.encode(list(texts), batch_size=batch_size, normalize_embeddings=True,
                    show_progress_bar=show_progress, convert_to_numpy=True).astype("float32")
