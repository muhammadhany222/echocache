"""Estimate wrong-hit rate on LMSYS (task D4).
Samples hits (non-exact) from the LMSYS runs at a given delta, stratified by approach, and asks the VM's LLM
a strict yes/no question. Writes processed/lmsys_judge_labels.parquet and a CSV for a MANUAL check of 50 pairs
(fill the 'human' column with 1/0, then run with --score to get judge-vs-human agreement + estimated error rates).
    python -m data.judge_lmsys --delta 0.02 --n 300
    python -m data.judge_lmsys --score       (after filling results/lmsys/manual_check.csv)
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
from common import blob_io
from common.llm_client import ask_llm
from echocache_method.verifier import JUDGE_PROMPT

BASE = Path("results/lmsys/minilm_nli")


def sample(a):
    df = pd.read_parquet(blob_io.fetch("processed/lmsys_stream.parquet")).set_index("qid")
    parts = []
    for appr in ("threshold", "echocache"):
        d = pd.read_parquet(BASE / f"decisions_{appr}_d{a.delta}.parquet")
        d = d[(d.split == "test") & d.hit & (d.band != "exact") & d.matched_qid.notna()]
        d = d[[df.text[int(q)].strip().lower() != df.text[int(m)].strip().lower() for q, m in zip(d.qid, d.matched_qid)]]
        parts.append(d.assign(approach=appr))
    hits = pd.concat(parts)
    # one label per unique (query, match) pair; sample stratified by approach
    pairs = hits.drop_duplicates(["qid", "matched_qid"])
    smp = pairs.groupby("approach", group_keys=False).apply(lambda g: g.sample(min(len(g), a.n // 2), random_state=42))
    labels = []
    for i, r in enumerate(smp.itertuples()):
        q, m = df.text[int(r.qid)], df.text[int(r.matched_qid)]
        out = ask_llm(JUDGE_PROMPT.format(a=q, b=m), max_tokens=3).text.strip().upper()
        labels.append(dict(qid=r.qid, matched_qid=int(r.matched_qid), approach=r.approach, band=r.band,
                           similarity=r.similarity, query=q, matched=m, judge_same=int(out.startswith("YES"))))
        if i % 25 == 0: print(i, len(smp), flush=True)
    lab = pd.DataFrame(labels)
    Path("results/lmsys").mkdir(parents=True, exist_ok=True)
    lab.to_parquet("results/lmsys/judge_labels.parquet")
    blob_io.upload("results/lmsys/judge_labels.parquet", "processed/lmsys_judge_labels.parquet")
    lab.sample(min(50, len(lab)), random_state=1).assign(human="")[
        ["qid", "matched_qid", "approach", "similarity", "query", "matched", "human"]].to_csv(
        "results/lmsys/manual_check.csv", index=False)
    print(lab.groupby("approach").judge_same.agg(["mean", "count"]))
    print("Now fill results/lmsys/manual_check.csv column 'human' (1 = same request, 0 = different), then --score")


def score(a):
    lab = pd.read_parquet("results/lmsys/judge_labels.parquet")
    man = pd.read_csv("results/lmsys/manual_check.csv").dropna(subset=["human"])
    m = man.merge(lab[["qid", "matched_qid", "judge_same"]], on=["qid", "matched_qid"])
    res = {"manual_n": len(m), "judge_human_agreement": float((m.judge_same == m.human).mean()),
           "human_wrong_share_of_hits": float(1 - m.human.mean())}
    for appr, g in lab.groupby("approach"):
        s = pd.read_csv(BASE / "summary.csv")
        hr = s[(s.approach == appr) & s.params.str.contains(f'"delta": {a.delta}')].hit_rate.iloc[0]
        wrong_share = 1 - g.judge_same.mean()
        res[appr] = {"hit_rate": hr, "judged_pairs": len(g), "judge_wrong_share_of_hits": wrong_share,
                     "estimated_error_rate": hr * wrong_share}
    Path("results/lmsys/judge_summary.json").write_text(json.dumps(res, indent=2, default=float))
    blob_io.upload("results/lmsys/judge_summary.json", "results/lmsys/judge_summary.json")
    print(json.dumps(res, indent=2, default=float))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--delta", default="0.02"); ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--score", action="store_true")
    a = ap.parse_args(); score(a) if a.score else sample(a)
