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
from sentence_transformers import SentenceTransformer
from common import config
from common.llm_client import ask_llm, api_equivalent_cost

EMB_MODEL = config.EMB_MODELS["minilm"]
TAU = float(os.getenv("DEMO_TAU", 0.85))          # fixed-threshold baseline
TAU_LOW = float(os.getenv("DEMO_TAU_LOW", 0.75))  # EchoCache band (replace with calibrated values)
TAU_HIGH = float(os.getenv("DEMO_TAU_HIGH", 0.92))
GAMMA = float(os.getenv("DEMO_GAMMA", 0.6))

embedder = SentenceTransformer(EMB_MODEL)


def normalize(t: str) -> str:
    return " ".join(t.lower().strip().rstrip("?.! ").split())


# ---------------- Real project caches (baselines/ + echocache_method/) with calibrated settings ----------------
import json
from pathlib import Path
from baselines.no_cache import NoCache
from baselines.exact_cache import ExactCache
from baselines.threshold_cache import ThresholdCache
from echocache_method.echocache import EchoCache
from echocache_method.verifier import make_verifier

DELTA = os.getenv("DEMO_DELTA", "0.01")                      # error budget whose calibrated settings are used
_CHOSEN = Path("results/calibration/qqp_minilm_nli/chosen.json")
if not _CHOSEN.exists():   # fresh Auto Scaling instance: fetch the calibrated settings from S3
    try:
        from common import blob_io
        blob_io.download("results/calibration/qqp_minilm_nli/chosen.json", _CHOSEN)
    except Exception as e:
        print("[api] calibrated settings not found, using defaults:", e)
if _CHOSEN.exists():
    _c = json.loads(_CHOSEN.read_text())[DELTA]
    TAU = _c["b3"]["tau"]; TAU_LOW, TAU_HIGH, GAMMA = (_c["echocache"][k] for k in ("tau_low", "tau_high", "gamma"))
verifier = make_verifier("nli")
DIM = embedder.get_embedding_dimension() if hasattr(embedder, "get_embedding_dimension") \
    else embedder.get_sentence_embedding_dimension()


class Served:
    """Adapter: the project caches return a Decision; the demo also needs the stored answer and prompt text."""
    def __init__(self, cache):
        self.cache, self.answers, self.texts, self.next_qid = cache, {}, {}, 0

    def lookup(self, text, emb):
        d = self.cache.lookup(-1, text, emb)
        out = dict(hit=d.hit, band=d.band, similarity=d.similarity,
                   matched=self.texts.get(d.matched_qid), verifier_ms=round(d.overhead_ms, 1))
        if d.hit:
            out["answer"] = self.answers.get(d.matched_qid, "")
        return out

    def insert(self, text, emb, answer):
        q = self.next_qid; self.next_qid += 1
        self.answers[q], self.texts[q] = answer, text
        self.cache.insert(q, text, emb, answer)


def _build_caches():
    return {"no_cache": Served(NoCache()), "exact": Served(ExactCache()),
            "threshold": Served(ThresholdCache(DIM, TAU)),
            "echocache": Served(EchoCache(DIM, TAU_LOW, TAU_HIGH, GAMMA, verifier, top_k=3))}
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
embedder.encode("warm-up"); verifier.score([("a", "b")])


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
            "lookup_ms": d.get("verifier_ms"),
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


@app.get("/healthz")
def healthz():                      # cheap target for the load balancer health check
    return {"ok": True}


@app.get("/health")
def health():
    import socket
    return {"ok": True, "host": socket.gethostname(), "llm": config.LLM_MODEL, "embedder": EMB_MODEL, "delta": DELTA,
            "b3_tau": TAU, "echocache": {"tau_low": TAU_LOW, "tau_high": TAU_HIGH, "gamma": GAMMA}}
