"""EchoCache live demo API (Mohamed, task M4).

Run on the VM:
    cd ~/echocache && source /opt/echocache/venv/bin/activate
    uvicorn demo.api:app --host 0.0.0.0 --port 8000
Endpoints:
    POST /ask    {"prompt": "...", "mode": "no_cache|exact|threshold|echocache"}
    GET  /stats  running hit rate, latency and $ saved per mode
    POST /reset  empty all caches

Until Shahd's baselines and Youssef's EchoCache are merged, this file uses small built-in
versions with the same rules (marked FALLBACK). Swap them in via `_build_caches()`.
"""
import os, time, threading
from dataclasses import dataclass, field
import numpy as np
import faiss
from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer, CrossEncoder
from common import config
from common.llm_client import ask_llm, api_equivalent_cost

EMB_MODEL = config.EMB_MODELS["minilm"]
TAU = float(os.getenv("DEMO_TAU", 0.85))          # fixed-threshold baseline
TAU_LOW = float(os.getenv("DEMO_TAU_LOW", 0.75))  # EchoCache band (replace with calibrated values)
TAU_HIGH = float(os.getenv("DEMO_TAU_HIGH", 0.92))
GAMMA = float(os.getenv("DEMO_GAMMA", 0.6))
VERIFIER = os.getenv("DEMO_VERIFIER", "cross-encoder/stsb-distilroberta-base")

embedder = SentenceTransformer(EMB_MODEL)
verifier = CrossEncoder(VERIFIER)


def normalize(t: str) -> str:
    return " ".join(t.lower().strip().rstrip("?.! ").split())


# ---------------- FALLBACK caches (replace with baselines/ + echocache_method/) ----------------
class _Store:
    def __init__(self):
        self.index = faiss.IndexFlatIP(embedder.get_embedding_dimension() if hasattr(embedder,'get_embedding_dimension') else embedder.get_sentence_embedding_dimension())
        self.texts, self.answers = [], []

    def nearest(self, emb, k=3):
        if self.index.ntotal == 0:
            return []
        sims, ids = self.index.search(emb[None, :].astype("float32"), min(k, self.index.ntotal))
        return [(float(s), int(i)) for s, i in zip(sims[0], ids[0])]

    def add(self, text, emb, answer):
        self.index.add(emb[None, :].astype("float32")); self.texts.append(text); self.answers.append(answer)


class NoCache:
    def lookup(self, text, emb): return dict(hit=False, band="miss")
    def insert(self, text, emb, answer): pass


class ExactCache:
    def __init__(self): self.d = {}
    def lookup(self, text, emb):
        k = normalize(text)
        return dict(hit=True, band="exact", answer=self.d[k], matched=text, similarity=1.0) if k in self.d \
            else dict(hit=False, band="miss")
    def insert(self, text, emb, answer): self.d[normalize(text)] = answer


class ThresholdCache:
    def __init__(self, tau): self.tau, self.s = tau, _Store()
    def lookup(self, text, emb):
        nn = self.s.nearest(emb, 1)
        if nn and nn[0][0] >= self.tau:
            s, i = nn[0]
            return dict(hit=True, band="high", answer=self.s.answers[i], matched=self.s.texts[i], similarity=s)
        return dict(hit=False, band="miss", similarity=nn[0][0] if nn else None,
                    matched=self.s.texts[nn[0][1]] if nn else None)
    def insert(self, text, emb, answer): self.s.add(text, emb, answer)


class EchoCacheDemo:
    def __init__(self, lo, hi, gamma): self.lo, self.hi, self.gamma, self.s = lo, hi, gamma, _Store()
    def lookup(self, text, emb):
        nn = self.s.nearest(emb, 3)
        if not nn:
            return dict(hit=False, band="miss")
        s0, i0 = nn[0]
        if s0 >= self.hi:
            return dict(hit=True, band="high", answer=self.s.answers[i0], matched=self.s.texts[i0], similarity=s0)
        if s0 < self.lo:
            return dict(hit=False, band="low", similarity=s0, matched=self.s.texts[i0])
        cands = [(s, i) for s, i in nn if s >= self.lo]
        scores = verifier.predict([(text, self.s.texts[i]) for _, i in cands])
        j = int(np.argmax(scores))
        s, i = cands[j]
        if scores[j] >= self.gamma:
            return dict(hit=True, band="borderline_accept", answer=self.s.answers[i], matched=self.s.texts[i],
                        similarity=s, verifier_score=float(scores[j]))
        return dict(hit=False, band="borderline_reject", similarity=s0, matched=self.s.texts[i0],
                    verifier_score=float(scores[j]))
    def insert(self, text, emb, answer): self.s.add(text, emb, answer)


def _build_caches():
    # TODO: once merged, replace with
    #   from baselines.no_cache import NoCache; from baselines.exact_cache import ExactCache
    #   from baselines.threshold_cache import ThresholdCache; from echocache_method.echocache import EchoCache
    return {"no_cache": NoCache(), "exact": ExactCache(), "threshold": ThresholdCache(TAU),
            "echocache": EchoCacheDemo(TAU_LOW, TAU_HIGH, GAMMA)}
# ----------------------------------------------------------------------------------------------


@dataclass
class Stats:
    requests: int = 0
    hits: int = 0
    llm_ms: float = 0.0
    saved_ms: float = 0.0
    saved_api_usd: float = 0.0
    total_ms: list = field(default_factory=list)


app = FastAPI(title="EchoCache demo")
lock = threading.Lock()
caches = _build_caches()
stats = {m: Stats() for m in caches}
mean_llm_ms, mean_cost = 7000.0, 7e-5   # updated with every real LLM call

# Warm-up: load the LLM and models into memory so the first demo request is not a 25 s cold start
ask_llm("warm-up", max_tokens=1)
embedder.encode("warm-up"); verifier.predict([("a", "b")])


class Ask(BaseModel):
    prompt: str
    mode: str = "echocache"


@app.post("/ask")
def ask(req: Ask):
    global mean_llm_ms, mean_cost
    t0 = time.perf_counter()
    emb = embedder.encode(req.prompt, normalize_embeddings=True)
    with lock:
        d = caches[req.mode].lookup(req.prompt, emb)
    lookup_ms = (time.perf_counter() - t0) * 1000
    llm_ms = 0.0
    if d["hit"]:
        answer = d["answer"]
    else:
        r = ask_llm(req.prompt)
        answer, llm_ms = r.text, r.latency_ms
        c = api_equivalent_cost(r.prompt_tokens, r.completion_tokens)
        mean_llm_ms, mean_cost = 0.8 * mean_llm_ms + 0.2 * llm_ms, 0.8 * mean_cost + 0.2 * c
        with lock:
            caches[req.mode].insert(req.prompt, emb, answer)
    total = lookup_ms + llm_ms
    st = stats[req.mode]
    with lock:
        st.requests += 1; st.total_ms.append(total)
        if d["hit"]:
            st.hits += 1; st.saved_ms += mean_llm_ms; st.saved_api_usd += mean_cost
        else:
            st.llm_ms += llm_ms
    return {"answer": answer, "mode": req.mode, "hit": d["hit"], "band": d["band"],
            "similarity": d.get("similarity"), "matched_prompt": d.get("matched"),
            "verifier_score": d.get("verifier_score"),
            "latency_ms": {"lookup": round(lookup_ms, 1), "llm": round(llm_ms, 1), "total": round(total, 1)}}


@app.get("/stats")
def get_stats():
    out = {}
    for m, s in stats.items():
        out[m] = {"requests": s.requests, "hits": s.hits,
                  "hit_rate": round(s.hits / s.requests, 3) if s.requests else 0,
                  "mean_latency_ms": round(float(np.mean(s.total_ms)), 1) if s.total_ms else 0,
                  "time_saved_s": round(s.saved_ms / 1000, 1), "api_usd_saved": round(s.saved_api_usd, 6)}
    return out


class Warm(BaseModel):
    items: list[dict]          # [{"prompt": ..., "answer": ...}]
    modes: list[str] = ["exact", "threshold", "echocache"]


@app.post("/warm")
def warm(req: Warm):
    """Pre-fill caches without LLM calls (used by the load test; answers are placeholders)."""
    embs = embedder.encode([it["prompt"] for it in req.items], normalize_embeddings=True, batch_size=64)
    with lock:
        for m in req.modes:
            for it, e in zip(req.items, embs):
                caches[m].insert(it["prompt"], e, it.get("answer", "[warm-up answer]"))
    return {"inserted": len(req.items), "modes": req.modes}


@app.post("/reset")
def reset():
    global caches, stats
    with lock:
        caches = _build_caches(); stats = {m: Stats() for m in caches}
    return {"ok": True}


@app.get("/health")
def health():
    return {"ok": True, "llm": config.LLM_MODEL, "embedder": EMB_MODEL}
