"""Protocol-faithful online evaluation of EchoCache vs calibrated B3 (task Y4).
Empty cache -> for each query in stream order: lookup -> (miss) charge LLM cost + insert.
Metrics on split=='test'. LLM latency/tokens: trace-driven from results/llm_profile/profile.csv (seeded).
Writes results/echocache/<tag>/summary.csv + decisions_<approach>_<seed>.parquet (A5 format), uploads to Blob.

    python -m experiments.run_echocache --dataset qqp --emb minilm            [--dev]
Uses Shahd's ThresholdCache/runner when merged; the built-in loop below follows the same protocol.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
from common import config
from echocache_method.data_access import load_stream
from echocache_method.echocache import EchoCache
from echocache_method.verifier import make_verifier

try:
    from baselines.threshold_cache import ThresholdCache  # Shahd
except Exception:
    class ThresholdCache(EchoCache):  # fallback: B3 == EchoCache with tau_low = tau_high and no verifier
        def __init__(self, dim, tau):
            super().__init__(dim, tau, tau, 1.0, verifier=None, top_k=1)


def load_profile():
    from common import blob_io
    p = pd.read_csv(blob_io.fetch("results/llm_profile/profile.csv"))
    return p.latency_ms.to_numpy(), p.prompt_tokens.to_numpy(), p.completion_tokens.to_numpy()


def run(cache, df, E, prof, seed):
    rng = np.random.default_rng(seed)
    lat, pt, ct = prof
    g = df.group_id.to_numpy() if "group_id" in df else None
    recs = []
    for q in range(len(df)):
        d = cache.lookup(int(df.qid[q]), df.text[q], E[q])
        llm_ms = ptok = ctok = 0
        if not d.hit:
            j = rng.integers(len(lat)); llm_ms, ptok, ctok = lat[j], pt[j], ct[j]
            cache.insert(int(df.qid[q]), df.text[q], E[q], None)
        correct = (g[q] == g[d.matched_qid]) if (d.hit and g is not None) else None
        recs.append(dict(qid=int(df.qid[q]), split=df.split[q], hit=d.hit, band=d.band,
                         matched_qid=d.matched_qid, similarity=d.similarity, correct=correct,
                         overhead_ms=d.overhead_ms, llm_ms=llm_ms, prompt_tokens=ptok, completion_tokens=ctok))
    return pd.DataFrame(recs)


def summarize(dec, approach, params, a, seed):
    t = dec[dec.split == "test"]
    N = len(t); hits = t.hit.sum()
    wrong = (t.hit & (t.correct == False)).sum()
    lat = t.overhead_ms + t.llm_ms
    vm_usd = t.llm_ms.sum() / 1000 / 3600 * config.VM_PRICE_PER_HOUR_USD
    api_usd = (t.prompt_tokens.sum() * config.API_PRICE_INPUT_PER_1M +
               t.completion_tokens.sum() * config.API_PRICE_OUTPUT_PER_1M) / 1e6
    return dict(approach=approach, dataset=a.dataset, emb_model=a.emb, params=json.dumps(params), seed=seed,
                N=N, hit_rate=hits / N, error_rate=wrong / N, precision=(hits - wrong) / hits if hits else np.nan,
                llm_calls=int((~t.hit).sum()), tokens=int(t.prompt_tokens.sum() + t.completion_tokens.sum()),
                mean_latency_ms=lat.mean(), p95_latency_ms=lat.quantile(0.95),
                mean_overhead_ms=t.overhead_ms.mean(), cost_vm_usd=vm_usd, cost_api_usd=api_usd)


def main(a):
    df, E = load_stream(a.dataset, a.emb, dev=a.dev)
    tag = f"{a.dataset}_{a.emb}_{a.verifier}" + ("_DEV" if a.dev else "")
    chosen = json.loads(Path(f"results/calibration/{tag}/chosen.json").read_text())
    prof = load_profile()
    ver = make_verifier(a.verifier)
    out = Path("results/echocache") / tag; out.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in config.SEEDS:
        for d, cfg in chosen.items():
            jobs = []
            if cfg["b3"]:
                jobs.append(("threshold", {"tau": cfg["b3"]["tau"], "delta": float(d)},
                             lambda c=cfg: ThresholdCache(E.shape[1], c["b3"]["tau"])))
            if cfg["echocache"]:
                e = cfg["echocache"]
                jobs.append(("echocache", {k: e[k] for k in ("tau_low", "tau_high", "gamma")} | {"delta": float(d)},
                             lambda e=e: EchoCache(E.shape[1], e["tau_low"], e["tau_high"], e["gamma"], ver, a.top_k)))
                jobs.append(("echocache_noverifier", {k: e[k] for k in ("tau_low", "tau_high")} | {"delta": float(d)},
                             lambda e=e: EchoCache(E.shape[1], e["tau_low"], e["tau_high"], e["gamma"], None, a.top_k)))
            for name, params, make in jobs:
                dec = run(make(), df, E, prof, seed)
                dec.to_parquet(out / f"decisions_{name}_d{d}_s{seed}.parquet")
                r = summarize(dec, name, params, a, seed); rows.append(r)
                print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    s = pd.DataFrame(rows); s.to_csv(out / "summary.csv", index=False)
    if not a.dev:
        from common import blob_io
        blob_io.upload(out / "summary.csv", f"results/echocache/{tag}/summary.csv")
    agg = s.groupby(["approach", "params"])[["hit_rate", "error_rate", "precision", "mean_latency_ms",
                                              "cost_api_usd"]].agg(["mean", "std"])
    print(agg.to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="qqp"); ap.add_argument("--emb", default="minilm")
    ap.add_argument("--top_k", type=int, default=3); ap.add_argument("--dev", action="store_true")
    ap.add_argument("--verifier", default="nli", choices=["nli", "stsb"])
    main(ap.parse_args())
