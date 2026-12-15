"""Shared cache interface (Part A / A5). Owner: Shahd."""
from __future__ import annotations
import time
from dataclasses import dataclass
import numpy as np
import faiss


@dataclass
class Decision:
    hit: bool                 # reused a cached answer?
    matched_qid: int | None   # cached entry reused / nearest entry
    similarity: float | None  # cosine similarity to nearest entry
    band: str                 # "exact"|"high"|"borderline_accept"|"borderline_reject"|"low"|"miss"
    overhead_ms: float        # time spent in lookup (+ verifier)


class SemanticCache:
    """Interface. Subclasses implement lookup/insert. FaissStore below is a reusable helper."""
    def lookup(self, qid: int, text: str, emb: np.ndarray) -> Decision:
        raise NotImplementedError

    def insert(self, qid: int, text: str, emb: np.ndarray, response: str | None = None) -> None:
        raise NotImplementedError


class FaissStore:
    """Exact inner-product index over L2-normalized embeddings (inner product == cosine)."""
    def __init__(self, dim: int):
        self.index = faiss.IndexFlatIP(dim)
        self.qids: list[int] = []
        self.texts: list[str] = []
        self.responses: list[str | None] = []

    def search(self, emb, k: int = 1):
        if self.index.ntotal == 0:
            return np.zeros(0, np.float32), np.zeros(0, np.int64)
        s, i = self.index.search(np.asarray(emb, dtype="float32").reshape(1, -1), min(k, self.index.ntotal))
        return s[0], i[0]

    def add(self, qid, text, emb, response=None):
        self.index.add(np.asarray(emb, dtype="float32").reshape(1, -1))
        self.qids.append(qid); self.texts.append(text); self.responses.append(response)


def timer():
    t0 = time.perf_counter()
    return lambda: (time.perf_counter() - t0) * 1000
