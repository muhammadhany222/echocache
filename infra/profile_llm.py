"""LLM profiling run (Mohamed, task M3).
Measures real latency and token counts of the LLM on the Azure VM for a seeded sample of prompts.
Shahd/Youssef use results/llm_profile/profile.csv to charge cache misses in trace-driven runs.

Run on the VM:
    cd ~/echocache && source /opt/echocache/venv/bin/activate
    nohup python -m infra.profile_llm --n_qqp 300 --n_lmsys 200 > profile.log 2>&1 &
"""
import argparse, json, os, platform, random, time
from pathlib import Path
import pandas as pd
from datasets import load_dataset
from common import config, blob_io
from common.llm_client import ask_llm, api_equivalent_cost


def qqp_prompts(n, seed):
    ds = load_dataset("nyu-mll/glue", "qqp", split="train")
    rng = random.Random(seed)
    idx = rng.sample(range(len(ds)), n * 3)
    seen, out = set(), []
    for i in idx:
        q = ds[i]["question1"].strip()
        if 10 <= len(q) <= 300 and q.lower() not in seen:
            seen.add(q.lower()); out.append(q)
        if len(out) == n:
            break
    return out


def lmsys_prompts(n, seed):
    if not os.getenv("HF_TOKEN"):
        print("[lmsys] HF_TOKEN not set - skipping LMSYS (gated dataset).")
        return []
    ds = load_dataset("lmsys/lmsys-chat-1m", split="train", streaming=True, token=os.getenv("HF_TOKEN"))
    pool = []
    for row in ds:
        if row["language"] != "English":
            continue
        p = row["conversation"][0]["content"].strip()
        if 10 <= len(p) <= 500 and "NAME_" not in p:
            pool.append(p)
        if len(pool) >= n * 10:
            break
    return random.Random(seed).sample(pool, min(n, len(pool)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_qqp", type=int, default=300)
    ap.add_argument("--n_lmsys", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    prompts = [("qqp", p) for p in qqp_prompts(a.n_qqp, a.seed)] + \
              ([("lmsys", p) for p in lmsys_prompts(a.n_lmsys, a.seed)] if a.n_lmsys > 0 else [])
    print(f"Profiling {len(prompts)} prompts on {config.LLM_MODEL} ...")
    ask_llm("warm-up")  # load model into memory; not measured

    rows, t_start = [], time.time()
    for i, (src, p) in enumerate(prompts):
        r = ask_llm(p)
        rows.append(dict(i=i, source=src, prompt=p, prompt_tokens=r.prompt_tokens,
                         completion_tokens=r.completion_tokens, latency_ms=round(r.latency_ms, 1),
                         api_cost_usd=api_equivalent_cost(r.prompt_tokens, r.completion_tokens)))
        if i % 25 == 0:
            print(f"  {i}/{len(prompts)}  last {r.latency_ms:.0f} ms")
    wall = time.time() - t_start

    df = pd.DataFrame(rows)
    out = Path("results/llm_profile"); out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "profile.csv", index=False)
    summ = {
        "model": config.LLM_MODEL, "vm_size": config.VM_SIZE, "region": config.AZURE_REGION,
        "host": platform.node(), "seed": a.seed, "n": len(df), "wall_seconds": round(wall, 1),
        "by_source": {s: {"n": int(len(g)),
                          "latency_ms_mean": round(g.latency_ms.mean(), 1),
                          "latency_ms_p50": round(g.latency_ms.median(), 1),
                          "latency_ms_p95": round(g.latency_ms.quantile(0.95), 1),
                          "prompt_tokens_mean": round(g.prompt_tokens.mean(), 1),
                          "completion_tokens_mean": round(g.completion_tokens.mean(), 1),
                          "api_cost_usd_per_call_mean": g.api_cost_usd.mean(),
                          "vm_cost_usd_per_call_mean": g.latency_ms.mean() / 1000 * config.VM_PRICE_PER_HOUR_USD / 3600}
                      for s, g in df.groupby("source")},
    }
    (out / "summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=2))
    blob_io.upload(out / "profile.csv", "results/llm_profile/profile.csv")
    blob_io.upload(out / "summary.json", "results/llm_profile/summary.json")


if __name__ == "__main__":
    main()
