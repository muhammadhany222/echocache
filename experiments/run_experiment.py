"""Shared stream runner (Shahd). Protocol (A5): empty cache; for each query in order: lookup ->
on miss charge the LLM (trace-driven from the measured profile, or real) and insert. Metrics on test split.

    python -m experiments.run_experiment --approach threshold --tau 0.85 --dataset qqp --emb minilm
    python -m experiments.run_experiment --approach echocache ... (use experiments.run_echocache instead)
    --mode real --limit 500   -> actually calls the LLM for every miss (validation of trace mode)
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
from common import config, blob_io
from common.metrics import summarize


def load_profile():
    p = pd.read_csv(blob_io.fetch("results/llm_profile/profile.csv"))
    return p.latency_ms.to_numpy(), p.prompt_tokens.to_numpy(), p.completion_tokens.to_numpy()


def make_cache(approach, dim, tau=None):
    if approach == "no_cache":
        from baselines.no_cache import NoCache; return NoCache()
    if approach == "exact":
        from baselines.exact_cache import ExactCache; return ExactCache()
    if approach == "threshold":
        from baselines.threshold_cache import ThresholdCache; return ThresholdCache(dim, tau)
    raise ValueError(approach)


def run_stream(cache, df, E, seed, mode="trace", profile=None):
    rng = np.random.default_rng(seed)
    g = df.group_id.to_numpy() if "group_id" in df else None
    if mode == "real":
        from common.llm_client import ask_llm
    lat, pt, ct = profile if profile is not None else (None, None, None)
    recs = []
    for q in range(len(df)):
        qid, text = int(df.qid.iat[q]), df.text.iat[q]
        d = cache.lookup(qid, text, E[q])
        llm_ms = ptok = ctok = 0
        if not d.hit:
            if mode == "real":
                r = ask_llm(text); llm_ms, ptok, ctok = r.latency_ms, r.prompt_tokens, r.completion_tokens
            else:
                j = rng.integers(len(lat)); llm_ms, ptok, ctok = lat[j], pt[j], ct[j]
            cache.insert(qid, text, E[q], None)
        correct = bool(g[q] == g[qid_index[d.matched_qid]]) if (d.hit and g is not None) else None
        recs.append(dict(qid=qid, split=df.split.iat[q], hit=d.hit, band=d.band, matched_qid=d.matched_qid,
                         similarity=d.similarity, correct=correct, overhead_ms=d.overhead_ms, llm_ms=llm_ms,
                         prompt_tokens=ptok, completion_tokens=ctok))
    return pd.DataFrame(recs)


qid_index: dict = {}


def prepare(df):
    """qid -> row position (correctness lookup). Call once per stream."""
    global qid_index
    qid_index = {int(q): i for i, q in enumerate(df.qid)}


def main(a):
    from echocache_method.data_access import load_stream
    df, E = load_stream(a.dataset, a.emb)
    if a.limit:
        df, E = df.iloc[: a.limit].reset_index(drop=True), E[: a.limit]
    prepare(df)
    prof = load_profile()
    out = Path("results/runs") / f"{a.dataset}_{a.emb}_{a.approach}_{a.mode}"; out.mkdir(parents=True, exist_ok=True)
    dec = run_stream(make_cache(a.approach, E.shape[1], a.tau), df, E, a.seed, a.mode, prof)
    dec.to_parquet(out / f"decisions_s{a.seed}.parquet")
    r = summarize(dec, a.approach, {"tau": a.tau, "mode": a.mode, "limit": a.limit}, a.dataset, a.emb, a.seed)
    pd.DataFrame([r]).to_csv(out / f"summary_s{a.seed}.csv", index=False)
    blob_io.upload(out / f"summary_s{a.seed}.csv", f"{out}/summary_s{a.seed}.csv".replace("\\", "/"))
    print(json.dumps(r, indent=2, default=float))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--approach", default="threshold", choices=["no_cache", "exact", "threshold"])
    ap.add_argument("--tau", type=float, default=0.85)
    ap.add_argument("--dataset", default="qqp"); ap.add_argument("--emb", default="minilm")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--mode", default="trace", choices=["trace", "real"])
    ap.add_argument("--limit", type=int, default=0)
    main(ap.parse_args())
