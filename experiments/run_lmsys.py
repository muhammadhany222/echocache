"""LMSYS-Chat-1M evaluation (no human duplicate labels).
Runs B1, B2, B3 (QQP-calibrated tau per delta) and EchoCache (QQP-calibrated config per delta) with the online
protocol + trace-driven LLM cost, seed 42. Hit rate / latency / cost are exact; correctness is unknown here and is
ESTIMATED afterwards by data/judge_lmsys.py on a sample of hits (LLM judge + manual check).
Transfer setting: thresholds are calibrated on QQP and applied unchanged to LMSYS (reported as such).
    python -m experiments.run_lmsys --emb minilm --verifier nli
"""
import argparse, json
from pathlib import Path
import pandas as pd
from common import blob_io, config
from common.metrics import summarize
from echocache_method.data_access import load_stream
from echocache_method.echocache import EchoCache
from echocache_method.verifier import make_verifier
from experiments.run_experiment import load_profile, make_cache, run_stream, prepare


def main(a):
    df, E = load_stream("lmsys", a.emb); prepare(df)
    chosen = json.loads(Path(f"results/calibration/qqp_{a.emb}_{a.verifier}/chosen.json").read_text())
    prof, ver = load_profile(), make_verifier(a.verifier)
    out = Path(f"results/lmsys/{a.emb}_{a.verifier}"); out.mkdir(parents=True, exist_ok=True)
    jobs = [("no_cache", {}, lambda: make_cache("no_cache", E.shape[1])),
            ("exact", {}, lambda: make_cache("exact", E.shape[1]))]
    for d, cfg in chosen.items():
        t = cfg["b3"]["tau"]; e = cfg["echocache"]
        jobs.append(("threshold", {"tau": t, "delta": float(d)}, lambda t=t: make_cache("threshold", E.shape[1], t)))
        jobs.append(("echocache", {k: e[k] for k in ("tau_low", "tau_high", "gamma")} | {"delta": float(d)},
                     lambda e=e: EchoCache(E.shape[1], e["tau_low"], e["tau_high"], e["gamma"], ver, 3)))
    rows = []
    for name, params, make in jobs:
        dec = run_stream(make(), df, E, a.seed, "trace", prof)
        tag = name + (f"_d{params['delta']}" if "delta" in params else "")
        dec.to_parquet(out / f"decisions_{tag}.parquet")
        r = summarize(dec, name, params, "lmsys", a.emb, a.seed)
        r.pop("error_rate"); r.pop("precision"); r.pop("quality_adjusted_hit_rate")  # unknown without labels
        rows.append(r); print({k: r[k] for k in ("approach", "params", "hit_rate", "mean_latency_ms", "cost_api_usd")}, flush=True)
    s = pd.DataFrame(rows); s.to_csv(out / "summary.csv", index=False)
    blob_io.upload(out / "summary.csv", f"results/lmsys/{a.emb}_{a.verifier}/summary.csv")
    for f in out.glob("decisions_*.parquet"):
        blob_io.upload(f, f"results/lmsys/{a.emb}_{a.verifier}/{f.name}")
    print(s[["approach", "params", "hit_rate", "llm_calls", "mean_latency_ms", "cost_api_usd"]].to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", default="minilm"); ap.add_argument("--verifier", default="nli")
    ap.add_argument("--seed", type=int, default=42)
    main(ap.parse_args())
