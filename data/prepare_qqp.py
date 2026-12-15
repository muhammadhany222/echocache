"""QQP download, cleaning and stream construction (task D1). Contract: Part A / A5.

Output processed/qqp_stream.parquet  [qid, text, group_id, split]  (~20k rows, arrival order)
       processed/qqp_stats.json
Steps
 1. Load QQP train (nyu-mll/glue, ~364k labelled pairs); save raw copy to Blob raw/qqp/.
 2. Clean: strip, drop <10 or >300 chars; normalized form used for identity.
 3. Union-find over is_duplicate==1 pairs -> group_id per unique normalized question.
 4. Stream: sample multi-member groups (paraphrases -> potential correct hits) + singletons, preferring
    singletons that were labelled NOT duplicate with a stream question (hard negatives -> potential wrong hits).
    Shuffle (seed 42) so duplicates are spread through the stream.
 5. split by group hash: 30% calib / 70% test.
Run on the VM:  python -m data.prepare_qqp
"""
from __future__ import annotations
import argparse, json, zlib
from collections import defaultdict
from pathlib import Path
import numpy as np, pandas as pd
from datasets import load_dataset
from common import blob_io
from common.text import normalize


class UF:
    def __init__(self): self.p = {}
    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]; x = self.p[x]
        return x
    def union(self, a, b): self.p[self.find(a)] = self.find(b)


def main(a):
    rng = np.random.default_rng(a.seed)
    out = Path("local_data/qqp"); out.mkdir(parents=True, exist_ok=True)

    raw = load_dataset("nyu-mll/glue", "qqp", split="train").to_pandas()
    raw.to_parquet(out / "qqp_train_raw.parquet")
    blob_io.upload(out / "qqp_train_raw.parquet", "raw/qqp/qqp_train_raw.parquet")
    n_raw = len(raw)

    raw["q1"], raw["q2"] = raw.question1.str.strip(), raw.question2.str.strip()
    ok = raw.q1.str.len().between(10, 300) & raw.q2.str.len().between(10, 300)
    pairs = raw[ok].copy()
    pairs["n1"], pairs["n2"] = pairs.q1.map(normalize), pairs.q2.map(normalize)
    pairs = pairs[pairs.n1 != pairs.n2]

    # original text = first occurrence of each normalized question
    text_of = {}
    for n, t in zip(pd.concat([pairs.n1, pairs.n2]), pd.concat([pairs.q1, pairs.q2])):
        text_of.setdefault(n, t)
    uf = UF()
    for n in text_of: uf.find(n)
    dup = pairs[pairs.label == 1]
    for x, y in zip(dup.n1, dup.n2): uf.union(x, y)
    members = defaultdict(list)
    for n in text_of: members[uf.find(n)].append(n)
    roots = list(members); gid_of_root = {r: i for i, r in enumerate(roots)}
    sizes = np.array([len(members[r]) for r in roots])

    nonDup = defaultdict(set)   # hard-negative partners
    for x, y in zip(pairs[pairs.label == 0].n1, pairs[pairs.label == 0].n2):
        nonDup[x].add(y); nonDup[y].add(x)

    # 4. sample the stream
    multi = [r for r in roots if len(members[r]) >= 2]
    rng.shuffle(multi)
    chosen, budget_multi = [], int(a.n_queries * a.multi_share)
    for r in multi:
        ms = list(members[r]); rng.shuffle(ms)
        take = ms[: min(len(ms), a.max_per_group)]
        chosen += take
        if len(chosen) >= budget_multi:
            break
    in_stream = set(chosen)
    hard = [p for q in chosen for p in nonDup[q] if p not in in_stream and len(members[uf.find(p)]) == 1]
    hard = list(dict.fromkeys(hard)); rng.shuffle(hard)
    n_single = a.n_queries - len(chosen)
    n_hard = min(len(hard), n_single // 2)
    singles_pool = [r for r in roots if len(members[r]) == 1 and r not in in_stream]
    extra = list(rng.choice(singles_pool, size=n_single - n_hard, replace=False))
    stream = chosen + hard[:n_hard] + [members[r][0] for r in extra]
    stream = list(dict.fromkeys(stream))
    rng.shuffle(stream)

    df = pd.DataFrame({"qid": range(len(stream)), "text": [text_of[n] for n in stream],
                       "group_id": [gid_of_root[uf.find(n)] for n in stream]})
    df["split"] = ["calib" if zlib.crc32(str(g).encode()) % 10 < 3 else "test" for g in df.group_id]
    seen, has_earlier = set(), []
    for g in df.group_id:
        has_earlier.append(g in seen); seen.add(g)
    df.to_parquet(out / "qqp_stream.parquet", index=False)

    stats = dict(raw_pairs=n_raw, pairs_after_cleaning=int(len(pairs)), duplicate_pairs=int(len(dup)),
                 unique_questions=len(text_of), groups=len(roots), groups_size_ge2=int((sizes >= 2).sum()),
                 max_group_size=int(sizes.max()), group_size_counts={str(k): int(v) for k, v in
                 zip(*np.unique(np.minimum(sizes, 10), return_counts=True))},
                 stream_queries=len(df), stream_groups=int(df.group_id.nunique()),
                 stream_share_with_earlier_duplicate=round(float(np.mean(has_earlier)), 4),
                 stream_hard_negatives=n_hard, calib_queries=int((df.split == "calib").sum()),
                 test_queries=int((df.split == "test").sum()), seed=a.seed)
    (out / "qqp_stats.json").write_text(json.dumps(stats, indent=2))
    blob_io.upload(out / "qqp_stream.parquet", "processed/qqp_stream.parquet")
    blob_io.upload(out / "qqp_stats.json", "processed/qqp_stats.json")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_queries", type=int, default=20000)
    ap.add_argument("--multi_share", type=float, default=0.6)
    ap.add_argument("--max_per_group", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    main(ap.parse_args())
