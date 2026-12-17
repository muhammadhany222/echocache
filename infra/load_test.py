"""Cloud performance test of the demo API (Mohamed, task M5 -> report section VII-B).

Two workloads at concurrency 1, 2, 4, 8:
  * no_cache  : every request goes to the LLM (baseline B1)       -> few requests (each ~7 s)
  * echocache : cache pre-filled with QQP question1s; requests are their human-labelled
                duplicates (question2), i.e. a paraphrase-heavy workload
Measures throughput (req/s), p50/p95 latency, hit rate. Saves results/cloud_perf/ and uploads to Blob.
Take an Azure Monitor CPU screenshot of the VM while it runs (evidence).

Run on the VM (API must be running on :8000):
    nohup python -m infra.load_test > load_test.log 2>&1 &
"""
import argparse, asyncio, json, random, time
from pathlib import Path
import httpx, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from datasets import load_dataset
from common import blob_io

import os
API = os.getenv("API_URL", "http://localhost:8000")


def qqp_duplicate_pairs(n, seed):
    ds = load_dataset("nyu-mll/glue", "qqp", split="validation")
    pairs = [(r["question1"].strip(), r["question2"].strip()) for r in ds if r["label"] == 1
             and 10 <= len(r["question1"]) <= 200 and 10 <= len(r["question2"]) <= 200]
    return random.Random(seed).sample(pairs, n)


async def run_level(client, prompts, mode, conc):
    sem = asyncio.Semaphore(conc)
    res = []

    async def one(p):
        async with sem:
            t = time.perf_counter()
            r = (await client.post(f"{API}/ask", json={"prompt": p, "mode": mode}, timeout=600)).json()
            res.append(dict(latency_ms=(time.perf_counter() - t) * 1000, hit=r["hit"], band=r["band"]))

    t0 = time.perf_counter()
    await asyncio.gather(*(one(p) for p in prompts))
    wall = time.perf_counter() - t0
    lat = np.array([r["latency_ms"] for r in res])
    return dict(mode=mode, concurrency=conc, n=len(res), wall_s=round(wall, 2),
                throughput_rps=round(len(res) / wall, 3), p50_ms=round(float(np.percentile(lat, 50)), 1),
                p95_ms=round(float(np.percentile(lat, 95)), 1), mean_ms=round(float(lat.mean()), 1),
                hit_rate=round(float(np.mean([r["hit"] for r in res])), 3))


async def main(a):
    levels = [1, 2, 4, 8]
    pairs = qqp_duplicate_pairs(a.n_pairs, a.seed)
    rows = []
    async with httpx.AsyncClient() as c:
        for conc in levels:
            # fresh, identically warmed cache for every level -> levels are independent and comparable
            await c.post(f"{API}/reset")
            await c.post(f"{API}/warm", json={"items": [{"prompt": q1} for q1, _ in pairs]}, timeout=600)
            qs = [q2 for _, q2 in pairs][: a.n_cached]
            r = await run_level(c, qs, "echocache", conc); rows.append(r); print(r, flush=True)
        if a.skip_nocache:
            old = pd.read_csv("results/cloud_perf/load_test.csv")
            rows += old[old["mode"] == "no_cache"].to_dict("records")
            levels_nc = []
        else:
            levels_nc = levels
        miss_prompts = [q2 for _, q2 in pairs][-a.n_nocache * len(levels):]
        for k, conc in enumerate(levels_nc):
            qs = miss_prompts[k * a.n_nocache:(k + 1) * a.n_nocache]
            r = await run_level(c, qs, "no_cache", conc); rows.append(r); print(r, flush=True)

    df = pd.DataFrame(rows)
    out = Path("results/cloud_perf"); out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "load_test.csv", index=False)
    meta = dict(seed=a.seed, n_pairs=a.n_pairs, n_cached=a.n_cached, n_nocache=a.n_nocache,
                vm="Standard_D4s_v5", region="swedencentral", llm="qwen2.5:1.5b")
    (out / "meta.json").write_text(json.dumps(meta, indent=2))

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for m, g in df.groupby("mode"):
        ax[0].plot(g.concurrency, g.throughput_rps, marker="o", label=m)
        ax[1].plot(g.concurrency, g.p95_ms / 1000, marker="o", label=m)
    ax[0].set(xlabel="Concurrent clients", ylabel="Throughput (requests/s)", yscale="log", xticks=levels)
    ax[1].set(xlabel="Concurrent clients", ylabel="p95 latency (s)", yscale="log", xticks=levels)
    for x in ax: x.grid(alpha=.3); x.legend()
    fig.suptitle("Demo API on Azure VM (Standard_D4s_v5): with vs without semantic cache")
    fig.tight_layout(); fig.savefig(out / "load_test.png", dpi=200)
    for f in ["load_test.csv", "meta.json", "load_test.png"]:
        blob_io.upload(out / f, f"results/cloud_perf/{f}")
    print(df.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_pairs", type=int, default=300)
    ap.add_argument("--n_cached", type=int, default=200)
    ap.add_argument("--n_nocache", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip_nocache", action="store_true", help="reuse no_cache rows from the previous run")
    asyncio.run(main(ap.parse_args()))
