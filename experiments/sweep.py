"""Threshold sweep (Shahd, task S5): B1, B2 and B3 for every tau x embedding model x seed, online protocol,
trace-driven LLM cost. Seeds change only the sampled LLM latency/tokens (stream order is fixed), so hit and
error rates are deterministic per stream; latency/cost get mean +- std.
    nohup python -m experiments.sweep --dataset qqp > sweep.log 2>&1 &
"""
import argparse
from pathlib import Path
import pandas as pd
from common import config, blob_io
from common.metrics import summarize
from echocache_method.data_access import load_stream
from experiments.run_experiment import load_profile, make_cache, run_stream, prepare


def main(a):
    prof = load_profile(); rows = []
    out = Path("results/sweep") / a.dataset; out.mkdir(parents=True, exist_ok=True)
    for emb in a.embs:
        df, E = load_stream(a.dataset, emb); prepare(df)
        jobs = [("no_cache", None), ("exact", None)] + [("threshold", t) for t in config.THRESHOLDS]
        for seed in config.SEEDS:
            for appr, tau in jobs:
                if appr != "threshold" and emb != a.embs[0]:
                    continue  # B1/B2 do not depend on the embedding model
                dec = run_stream(make_cache(appr, E.shape[1], tau), df, E, seed, "trace", prof)
                r = summarize(dec, appr, {"tau": tau}, a.dataset, emb, seed); rows.append(r)
                print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()
                       if k in ("approach", "emb_model", "seed", "params", "hit_rate", "error_rate",
                                "precision", "mean_latency_ms")}, flush=True)
    s = pd.DataFrame(rows); s.to_csv(out / "summary.csv", index=False)
    blob_io.upload(out / "summary.csv", f"results/sweep/{a.dataset}/summary.csv")
    print(s.groupby(["approach", "emb_model", "params"])[["hit_rate", "error_rate", "precision",
          "mean_latency_ms", "cost_api_usd"]].mean().to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="qqp"); ap.add_argument("--embs", nargs="+", default=["minilm", "bge"])
    main(ap.parse_args())
