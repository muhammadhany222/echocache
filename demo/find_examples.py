"""Find real QQP demo pairs from the δ=1% online runs (seed 42):
  A) paraphrase B3 MISSES but EchoCache's verifier ACCEPTS correctly (the gain)
  B) look-alike EchoCache's verifier REJECTS correctly (true non-duplicate in the borderline band)
  C) wrong hit of B3 at a looser threshold that EchoCache's verifier rejects (illustrates the risk)
Writes demo/examples.json with (cached question, new question, similarity, labels).
    python -m demo.find_examples
"""
import json
import pandas as pd
from common import blob_io

D = "results/echocache/qqp_minilm_nli"
df = pd.read_parquet(blob_io.fetch("processed/qqp_stream.parquet")).set_index("qid")
g = df.group_id


def load(a, d="0.01"):
    t = pd.read_parquet(f"{D}/decisions_{a}_d{d}_s42.parquet"); return t[t.split == "test"].set_index("qid")


b3, ec = load("threshold"), load("echocache")
j = ec.join(b3[["hit", "band"]], rsuffix="_b3")
short = lambda q: len(df.text[q]) < 90


def pick(rows, n=5):
    out = []
    for q, r in rows.iterrows():
        m = int(r.matched_qid)
        if short(q) and short(m):
            out.append(dict(cached=df.text[m], new=df.text[q], similarity=round(float(r.similarity), 3),
                            true_duplicate=bool(g[q] == g[m]), echocache=r.band, b3=r.band_b3))
        if len(out) == n: break
    return out


A = j[(j.band == "borderline_accept") & (j.correct == True) & (~j.hit_b3)].sort_values("similarity")
Bc = j[(j.band == "borderline_reject") & j.matched_qid.notna()].copy()
Bc = Bc[[g[q] != g[int(m)] for q, m in zip(Bc.index, Bc.matched_qid)]].sort_values("similarity", ascending=False)
ex = {"A_paraphrase_rescued_by_verifier": pick(A), "B_lookalike_rejected_by_verifier": pick(Bc)}
json.dump(ex, open("demo/examples.json", "w"), indent=2, ensure_ascii=False)
for k, v in ex.items():
    print("\n==", k)
    for e in v: print(f"  sim={e['similarity']}  dup={e['true_duplicate']}\n    cached: {e['cached']}\n    new:    {e['new']}")
