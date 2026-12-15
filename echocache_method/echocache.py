"""EchoCache: 3-band semantic cache with borderline verification (task Y1).

    s = cosine similarity to the nearest cached prompt
    s >= tau_high              -> reuse                        (band "high")
    tau_low <= s < tau_high    -> verifier on top-k candidates above tau_low:
                                   best score >= gamma -> reuse ("borderline_accept")
                                   else                -> LLM   ("borderline_reject")
    s <  tau_low               -> LLM                          (band "low")

Follows the shared interface in Part A / A5. Subclasses Shahd's SemanticCache when it exists;
otherwise uses a compatible local fallback so development is not blocked.
"""
from __future__ import annotations
import time
from dataclasses import dataclass
import numpy as np
import faiss

try:  # shared interface (Shahd)
    from common.cache_base import SemanticCache as _Base, Decision
except Exception:  # pragma: no cover - fallback until common/cache_base.py is merged
    _Base = object

    @dataclass
    class Decision:
        hit: bool
        matched_qid: int | None
        similarity: float | None
        band: str
        overhead_ms: float


class EchoCache(_Base):
    def __init__(self, dim: int, tau_low: float, tau_high: float, gamma: float,
                 verifier=None, top_k: int = 3):
        assert tau_low <= tau_high
        self.tau_low, self.tau_high, self.gamma, self.top_k = tau_low, tau_high, gamma, top_k
        self.verifier = verifier
        self.index = faiss.IndexFlatIP(dim)
        self.qids: list[int] = []
        self.texts: list[str] = []
        self.responses: list[str | None] = []
        self.verifier_calls = 0

    # --- interface ---
    def lookup(self, qid: int, text: str, emb: np.ndarray) -> Decision:
        t0 = time.perf_counter()
        if self.index.ntotal == 0:
            return Decision(False, None, None, "miss", (time.perf_counter() - t0) * 1000)
        k = min(self.top_k, self.index.ntotal)
        sims, ids = self.index.search(np.asarray(emb, dtype="float32").reshape(1, -1), k)
        sims, ids = sims[0], ids[0]
        s0, i0 = float(sims[0]), int(ids[0])
        if s0 >= self.tau_high:
            return Decision(True, self.qids[i0], s0, "high", (time.perf_counter() - t0) * 1000)
        if s0 < self.tau_low or self.verifier is None:
            band = "low" if s0 < self.tau_low else "borderline_reject"
            return Decision(False, self.qids[i0], s0, band, (time.perf_counter() - t0) * 1000)
        cand = [(float(s), int(i)) for s, i in zip(sims, ids) if s >= self.tau_low]
        scores = self.verifier.score([(text, self.texts[i]) for _, i in cand])
        self.verifier_calls += 1
        j = int(np.argmax(scores))
        s, i = cand[j]
        ms = (time.perf_counter() - t0) * 1000
        if scores[j] >= self.gamma:
            return Decision(True, self.qids[i], s, "borderline_accept", ms)
        return Decision(False, self.qids[i0], s0, "borderline_reject", ms)

    def insert(self, qid: int, text: str, emb: np.ndarray, response: str | None = None) -> None:
        self.index.add(np.asarray(emb, dtype="float32").reshape(1, -1))
        self.qids.append(qid); self.texts.append(text); self.responses.append(response)

    def response_for(self, qid: int):
        return self.responses[self.qids.index(qid)]
