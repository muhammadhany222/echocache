"""All result figures (Shahd, task S6) -> report/figures/*.png (300 dpi). Skips a figure if its inputs are missing.
    python -m experiments.plots
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

FIG = Path("report/figures"); FIG.mkdir(parents=True, exist_ok=True)
C = {"no_cache": "#7f7f7f", "exact": "#8c564b", "threshold": "#1f77b4", "echocache": "#d62728",
     "echocache_noverifier": "#ff9896", "minilm": "#1f77b4", "bge": "#2ca02c"}
plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": .3, "axes.spines.top": False,
                     "axes.spines.right": False})


def tau(p):
    return json.loads(p).get("tau")


def save(fig, name):
    fig.tight_layout(); fig.savefig(FIG / name, dpi=300); plt.close(fig); print("saved", FIG / name)


def fig1_threshold_sweep(sw):
    b3 = sw[sw.approach == "threshold"].assign(tau=lambda d: d.params.map(tau))
    g = b3.groupby(["emb_model", "tau"])[["hit_rate", "error_rate"]].mean().reset_index()
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for emb, d in g.groupby("emb_model"):
        ax[0].plot(d.tau, 100 * d.hit_rate, marker="o", color=C.get(emb), label=emb)
        ax[1].plot(d.tau, 100 * d.error_rate, marker="o", color=C.get(emb), label=emb)
    ax[0].set(xlabel="Similarity threshold τ", ylabel="Hit rate (%)", title="Hit rate vs threshold")
    ax[1].set(xlabel="Similarity threshold τ", ylabel="Wrong-hit rate (% of queries)", title="Error rate vs threshold")
    for x in ax: x.legend(title="Embedding")
    save(fig, "fig_threshold_sweep.png")


def fig2_frontier(sw, ec, emb="minilm"):
    b3 = sw[(sw.approach == "threshold") & (sw.emb_model == emb)].groupby("params")[["hit_rate", "error_rate"]].mean()
    b3 = b3.sort_values("error_rate")
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.plot(100 * b3.error_rate, 100 * b3.hit_rate, "-o", color=C["threshold"], label="B3 fixed threshold (τ sweep)")
    for (p, t), r in zip(b3.index.map(lambda s: (s, tau(s))), b3.itertuples()):
        ax.annotate(f"{t:.2f}", (100 * r.error_rate, 100 * r.hit_rate), fontsize=7, xytext=(3, -9),
                    textcoords="offset points", color=C["threshold"])
    if ec is not None:
        for appr, mk in [("echocache", "*"), ("echocache_noverifier", "^")]:
            e = ec[ec.approach == appr].groupby("params")[["hit_rate", "error_rate"]].mean()
            if len(e):
                ax.scatter(100 * e.error_rate, 100 * e.hit_rate, marker=mk, s=160 if mk == "*" else 60,
                           color=C[appr], zorder=5, label={"echocache": "EchoCache (calibrated, δ=1/2/5%)",
                                                           "echocache_noverifier": "EchoCache without verifier"}[appr])
        for d in (1, 2, 5):
            ax.axvline(d, ls=":", color="grey", lw=.8)
    ax.set(xlabel="Wrong-hit rate (% of test queries)", ylabel="Hit rate (% of test queries)",
           title=f"Hit rate vs error trade-off (QQP test, {emb})", xlim=(0, None))
    ax.legend(fontsize=8, loc="lower right")
    save(fig, "fig_frontier.png")


def fig3_bars(sw, ec, delta="0.02"):
    rows = []
    for a in ("no_cache", "exact"):
        d = sw[sw.approach == a]
        if len(d): rows.append((a.replace("_", " "), d))
    if ec is not None:
        for a, lab in (("threshold", f"B3 (δ={float(delta):.0%})"), ("echocache", f"EchoCache (δ={float(delta):.0%})")):
            d = ec[(ec.approach == a) & ec.params.map(lambda p: abs(json.loads(p)["delta"] - float(delta)) < 1e-9)]
            if len(d): rows.append((lab, d))
    if not rows: return
    mets = [("llm_calls", "LLM calls"), ("mean_latency_ms", "Mean latency (s)"), ("cost_api_usd", "API-equiv. cost ($)")]
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))
    for k, (m, lab) in enumerate(mets):
        mean = [d[m].mean() / (1000 if m == "mean_latency_ms" else 1) for _, d in rows]
        std = [d[m].std() / (1000 if m == "mean_latency_ms" else 1) for _, d in rows]
        ax[k].bar([r[0] for r in rows], mean, yerr=std, capsize=3,
                  color=[C["no_cache"], C["exact"], C["threshold"], C["echocache"]][:len(rows)])
        ax[k].set(title=lab); ax[k].tick_params(axis="x", rotation=20)
    save(fig, "fig_approach_bars.png")


def fig4_latency_box(ec_dir, delta="0.02", seed=42):
    """Per-request latency is bimodal (hit ~ms, miss ~7-8 s), so show the empirical CDF on a log axis."""
    fig, ax = plt.subplots(figsize=(6.4, 3.8)); found = False
    for a, lab in (("threshold", "B3 fixed threshold"), ("echocache", "EchoCache"),
                   ("echocache_noverifier", "EchoCache without verifier")):
        f = ec_dir / f"decisions_{a}_d{delta}_s{seed}.parquet"
        if not f.exists():
            continue
        d = pd.read_parquet(f); d = d[d.split == "test"]
        lat = np.sort(np.maximum((d.overhead_ms + d.llm_ms).to_numpy(), 0.01))
        ax.step(lat, np.arange(1, len(lat) + 1) / len(lat) * 100, where="post", label=lab, color=C[a]); found = True
    if not found:
        plt.close(fig); return
    ax.set(xscale="log", xlabel="Per-request latency (ms, log scale)", ylabel="Requests served within (%)",
           title=f"Latency CDF (QQP test, δ={float(delta):.0%}): hits in ms, misses ~7-8 s")
    ax.legend(fontsize=8, loc="lower right")
    save(fig, "fig_latency_cdf.png")


def fig5_similarity_hist(npz):
    z = np.load(npz); S, Cc = z["S"][:, 0], z["C"][:, 0]
    ok = S > -1
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    bins = np.linspace(0.4, 1.0, 61)
    ax.hist(S[ok & Cc], bins, alpha=.6, label="nearest is a true duplicate (correct hit if reused)", color="#2ca02c")
    ax.hist(S[ok & ~Cc], bins, alpha=.6, label="nearest is NOT a duplicate (wrong hit if reused)", color="#d62728")
    ax.set(xlabel="Cosine similarity to nearest earlier question", ylabel="Queries",
           title="Correct vs wrong nearest matches (QQP, MiniLM)")
    ax.legend(fontsize=8)
    save(fig, "fig_similarity_hist.png")


def main():
    sw = pd.read_csv("results/sweep/qqp/summary.csv") if Path("results/sweep/qqp/summary.csv").exists() else None
    ec_dir = Path("results/echocache/qqp_minilm_nli")
    ec = pd.read_csv(ec_dir / "summary.csv") if (ec_dir / "summary.csv").exists() else None
    if sw is not None:
        fig1_threshold_sweep(sw); fig2_frontier(sw, ec); fig3_bars(sw, ec)
    fig4_latency_box(ec_dir)
    npz = Path("results/calibration/qqp_minilm_nli/precomputed.npz")
    if npz.exists(): fig5_similarity_hist(npz)
    from common import blob_io
    for f in FIG.glob("fig_*.png"):
        blob_io.upload(f, f"results/figures/{f.name}")


if __name__ == "__main__":
    main()
