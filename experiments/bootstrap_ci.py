"""Paired bootstrap 95% confidence intervals for EchoCache vs B3 on the QQP test split.
Resamples test queries with replacement (same indices for both methods), 2000 times.
Also reports the matched-error comparison: B3 hit rate interpolated on the tau-sweep frontier at EchoCache's error.
    python -m experiments.bootstrap_ci
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
from common import blob_io

D = Path("results/echocache/qqp_minilm_nli")
B, rng = 2000, np.random.default_rng(42)


def load(appr, d):
    t = pd.read_parquet(D / f"decisions_{appr}_d{d}_s42.parquet")
    t = t[t.split == "test"].sort_values("qid")
    hit = t.hit.to_numpy().astype(float)
    wrong = (t.hit & (t.correct == False)).to_numpy().astype(float)
    lat = (t.overhead_ms + t.llm_ms).to_numpy()
    return hit, wrong, lat


def ci(x):
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def main():
    sw = pd.read_csv("results/sweep/qqp/summary.csv")
    b3 = sw[(sw.approach == "threshold") & (sw.emb_model == "minilm")].groupby("params")[["hit_rate", "error_rate"]].mean()
    b3 = b3.sort_values("error_rate")
    out, rows = {}, []
    for d in ("0.01", "0.02", "0.05"):
        hb, wb, lb = load("threshold", d); he, we, le = load("echocache", d)
        n = len(hb); idx = rng.integers(0, n, size=(B, n))
        dh = he[idx].mean(1) - hb[idx].mean(1)
        rel = he[idx].mean(1) / hb[idx].mean(1) - 1
        dw = we[idx].mean(1) - wb[idx].mean(1)
        dl = le[idx].mean(1) - lb[idx].mean(1)
        matched = float(np.interp(we.mean(), b3.error_rate, b3.hit_rate))
        r = dict(delta=float(d), n_test=n,
                 b3_hit=hb.mean(), echo_hit=he.mean(), hit_diff_pp=100 * dh.mean(), hit_diff_pp_ci=[100 * v for v in ci(dh)],
                 hit_rel_gain_pct=100 * rel.mean(), hit_rel_gain_ci=[100 * v for v in ci(rel)],
                 b3_err=wb.mean(), echo_err=we.mean(), err_diff_pp=100 * dw.mean(), err_diff_pp_ci=[100 * v for v in ci(dw)],
                 latency_diff_ms=dl.mean(), latency_diff_ms_ci=ci(dl),
                 matched_error_b3_hit_interp=matched, matched_error_gain_pp=100 * (he.mean() - matched))
        out[d] = r; rows.append(r)
        print(f"delta={float(d):.0%}: hits {100*hb.mean():.1f}% -> {100*he.mean():.1f}%  "
              f"diff {r['hit_diff_pp']:+.2f} pp [{r['hit_diff_pp_ci'][0]:+.2f}, {r['hit_diff_pp_ci'][1]:+.2f}]  "
              f"rel {r['hit_rel_gain_pct']:+.1f}% [{r['hit_rel_gain_ci'][0]:+.1f}, {r['hit_rel_gain_ci'][1]:+.1f}] | "
              f"err {100*wb.mean():.2f}% -> {100*we.mean():.2f}% | latency {r['latency_diff_ms']:+.0f} ms | "
              f"matched-error gain {r['matched_error_gain_pp']:+.2f} pp")
    p = Path("results/bootstrap"); p.mkdir(parents=True, exist_ok=True)
    (p / "ci.json").write_text(json.dumps(out, indent=2, default=float))
    pd.DataFrame(rows).to_csv(p / "ci.csv", index=False)
    blob_io.upload(p / "ci.json", "results/bootstrap/ci.json"); blob_io.upload(p / "ci.csv", "results/bootstrap/ci.csv")


if __name__ == "__main__":
    main()
