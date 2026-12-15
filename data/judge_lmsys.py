"""Estimate wrong-hit rate on LMSYS (task D4).
Samples hits (non-exact) from the LMSYS runs at a given delta, stratified by approach, and asks the VM's LLM
a strict yes/no question. Writes processed/lmsys_judge_labels.parquet and a CSV for a MANUAL check of 50 pairs
(fill the 'human' column with 1/0, then run with --score to get judge-vs-human agreement + estimated error rates).
    python -m data.judge_lmsys --delta 0.02 --n 300
    python -m data.judge_lmsys --score       (after filling results/lmsys/manual_check.csv)
    python -m data.judge_lmsys --rejudge qwen2.5:7b   (second, independent judge on the same pairs)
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
    # Strata by BAND (not by approach): "high" band is shared by B3 and EchoCache; "borderline_accept"
    # exists only in EchoCache. Per-approach error is estimated afterwards from per-band wrong shares.
    pairs = hits.drop_duplicates(["qid", "matched_qid"])
    smp = pairs.groupby("band", group_keys=False).apply(lambda g: g.sample(min(len(g), a.n // 2), random_state=42))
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
    lab.groupby("band", group_keys=False).apply(lambda g: g.sample(min(len(g), 25), random_state=1)).assign(human="")[
        ["qid", "matched_qid", "band", "similarity", "query", "matched", "human"]].to_csv(
        "results/lmsys/manual_check.csv", index=False)
    print(lab.groupby("band").judge_same.agg(["mean", "count"]))
    print("Now fill results/lmsys/manual_check.csv column 'human' (1 = same request, 0 = different), then --score")


def rejudge(a):
    """Label the SAME pairs with a second (larger) judge model; store as column judge_same_<model>."""
    lab = pd.read_parquet("results/lmsys/judge_labels.parquet")
    col = "judge_same_" + a.rejudge.replace(":", "_").replace(".", "_")
    ask_llm("warm-up", max_tokens=1, model=a.rejudge)
    out = []
    for i, r in enumerate(lab.itertuples()):
        t = ask_llm(JUDGE_PROMPT.format(a=r.query, b=r.matched), max_tokens=3, model=a.rejudge).text.strip().upper()
        out.append(int(t.startswith("YES")))
        if i % 25 == 0: print(i, len(lab), flush=True)
    lab[col] = out
    lab.to_parquet("results/lmsys/judge_labels.parquet")
    blob_io.upload("results/lmsys/judge_labels.parquet", "processed/lmsys_judge_labels.parquet")
    print(lab.groupby("band")[["judge_same", col]].mean())
    print("agreement with first judge:", float((lab.judge_same == lab[col]).mean()))


def score(a):
    """Per-band wrong share (judge; optionally human) -> estimated error rate per approach:
       error = (non-identical high-band hits * wrong_high + borderline_accept hits * wrong_accept) / N_test.
       Hits whose text is identical (after lower/strip) are counted as correct."""
    lab = pd.read_parquet("results/lmsys/judge_labels.parquet")
    df = pd.read_parquet(blob_io.fetch("processed/lmsys_stream.parquet")).set_index("qid")
    judges = ["judge_same"] + [c for c in lab.columns if c.startswith("judge_same_")]
    wrongs = {j: (1 - lab.groupby("band")[j].mean()).to_dict() for j in judges}
    wrong = wrongs["judge_same"]
    res = {"judge_pairs_per_band": lab.band.value_counts().to_dict(), "judge_wrong_share_per_band": wrongs}
    for j in judges[1:]:
        res[f"agreement_judge_same_vs_{j}"] = float((lab.judge_same == lab[j]).mean())
        res[f"agreement_per_band_{j}"] = lab.assign(ag=lab.judge_same == lab[j]).groupby("band").ag.mean().to_dict()
    man_path = Path("results/lmsys/manual_check.csv")
    if man_path.exists():
        man = pd.read_csv(man_path)
        man = man[pd.to_numeric(man.human, errors="coerce").notna()]
        if len(man):
            m = man.merge(lab[["qid", "matched_qid", "band", "judge_same"]], on=["qid", "matched_qid"])
            m["human"] = m.human.astype(int)
            res["manual"] = {"n": int(len(m)), "judge_human_agreement": float((m.judge_same == m.human).mean()),
                             "human_wrong_share_per_band": (1 - m.groupby("band").human.mean()).to_dict()}
    for appr in ("threshold", "echocache"):
        d = pd.read_parquet(BASE / f"decisions_{appr}_d{a.delta}.parquet"); t = d[d.split == "test"]
        h = t[t.hit & t.matched_qid.notna()]
        same_text = [df.text[int(q)].strip().lower() == df.text[int(m)].strip().lower()
                     for q, m in zip(h.qid, h.matched_qid)]
        h = h[[not x for x in same_text]]
        counts = h.band.value_counts().to_dict()
        res[appr] = {"N_test": int(len(t)), "hit_rate": float(t.hit.mean()), "identical_text_hits": int(sum(same_text)),
                     "non_identical_hits_per_band": counts,
                     "estimated_error_rate": {j: float(sum(n * w.get(b, np.nan) for b, n in counts.items()) / len(t))
                                              for j, w in wrongs.items()}}
    Path("results/lmsys/judge_summary.json").write_text(json.dumps(res, indent=2, default=float))
    blob_io.upload("results/lmsys/judge_summary.json", "results/lmsys/judge_summary.json")
    print(json.dumps(res, indent=2, default=float))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--delta", default="0.02"); ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--rejudge", default=None, help="second judge model, e.g. qwen2.5:7b")
    a = ap.parse_args()
    rejudge(a) if a.rejudge else (score(a) if a.score else sample(a))
