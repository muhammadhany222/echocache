"""Calibration of EchoCache to a target wrong-hit rate delta (task Y3).

Fast path: precompute, for every query, its top-k nearest *earlier* queries (cache = all previous
queries, an approximation of the online protocol) + verifier scores for candidates above the lowest
tau_low; then grid-search on arrays. On the calib split pick, for each delta, the config with the
highest hit rate whose calib error <= delta; do the same for fixed-threshold B3 (fair baseline).
Final numbers come from protocol-faithful online runs (experiments/run_echocache.py).

    python -m echocache_method.calibrate --dataset qqp --emb minilm --verifier nli   [--dev]
"""
from __future__ import annotations
import argparse, itertools, json, time
from pathlib import Path
import numpy as np, pandas as pd, faiss
from common import config
from echocache_method.data_access import load_stream
from echocache_method.verifier import make_verifier

TAU_LOW = [0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]
TAU_HIGH = [0.75, 0.80, 0.82, 0.84, 0.85, 0.86, 0.87, 0.88, 0.89, 0.90, 0.91, 0.92, 0.93, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99, 1.01]  # 1.01 = no direct reuse
GAMMA = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 1.01]  # 1.01 = verifier accepts nothing (== B3 at tau_high)
B3_TAUS = sorted(set(config.THRESHOLDS + [0.86, 0.87, 0.89, 0.91, 0.93, 0.94, 0.96, 0.98]))


def precompute(df, E, k=3, min_sim=min(TAU_LOW), verifier=None):
    n = len(df)
    index = faiss.IndexFlatIP(E.shape[1])
    S = np.full((n, k), -1.0, dtype=np.float32); I = np.full((n, k), -1, dtype=np.int64)
    for q in range(n):
        if index.ntotal:
            s, i = index.search(E[q:q + 1], min(k, index.ntotal))
            S[q, :s.shape[1]], I[q, :i.shape[1]] = s[0], i[0]
        index.add(E[q:q + 1])
    g = df.group_id.to_numpy()
    C = np.where(I >= 0, g[np.clip(I, 0, None)] == g[:, None], False)       # candidate is a true duplicate
    V = np.full((n, k), -1.0, dtype=np.float32)
    mask = S >= min_sim
    if verifier is not None and mask.any():
        rows, cols = np.nonzero(mask)
        texts = df.text.to_numpy()
        t = time.time()
        V[rows, cols] = verifier.score([(texts[r], texts[I[r, c]]) for r, c in zip(rows, cols)])
        print(f"[verifier] scored {len(rows)} pairs in {time.time() - t:.0f}s")
    return S, I, C, V


def eval_b3(S, C, rows, tau):
    hit = S[rows, 0] >= tau
    wrong = hit & ~C[rows, 0]
    return hit.mean(), wrong.mean()


def eval_echo(S, C, V, rows, lo, hi, gamma):
    s, c, v = S[rows], C[rows], V[rows]
    high = s[:, 0] >= hi
    border = (s[:, 0] >= lo) & ~high
    vv = np.where(s >= lo, v, -1.0)
    j = vv.argmax(1)
    best = vv[np.arange(len(rows)), j]
    acc = border & (best >= gamma)
    hit = high | acc
    correct = np.where(high, c[:, 0], c[np.arange(len(rows)), j])
    wrong = hit & ~correct
    return hit.mean(), wrong.mean(), border.mean()


def main(a):
    df, E = load_stream(a.dataset, a.emb, dev=a.dev)
    tag = f"{a.dataset}_{a.emb}_{a.verifier}" + ("_DEV" if a.dev else "")
    cached = Path("results/calibration") / tag / "precomputed.npz"
    if a.reuse and cached.exists():
        z = np.load(cached); S, I, C, V = z["S"], z["I"], z["C"], z["V"]
        print(f"[reuse] loaded {cached}")
    else:
        S, I, C, V = precompute(df, E, k=a.top_k, verifier=make_verifier(a.verifier))
    calib = np.nonzero(df.split.to_numpy() == "calib")[0]
    test = np.nonzero(df.split.to_numpy() == "test")[0]

    b3 = pd.DataFrame([dict(tau=t, **dict(zip(["calib_hit", "calib_err"], eval_b3(S, C, calib, t))),
                            **dict(zip(["test_hit", "test_err"], eval_b3(S, C, test, t)))) for t in B3_TAUS])
    grid = []
    for lo, hi, gm in itertools.product(TAU_LOW, TAU_HIGH, GAMMA):
        if lo > hi:
            continue
        ch, ce, cb = eval_echo(S, C, V, calib, lo, hi, gm)
        th, te, tb = eval_echo(S, C, V, test, lo, hi, gm)
        grid.append(dict(tau_low=lo, tau_high=hi, gamma=gm, calib_hit=ch, calib_err=ce, calib_border=cb,
                         test_hit=th, test_err=te, test_border=tb))
    grid = pd.DataFrame(grid)

    chosen = {}
    for d in config.TARGET_DELTAS:
        e = grid[grid.calib_err <= d].sort_values(["calib_hit", "tau_high"], ascending=[False, False]).head(1)
        b = b3[b3.calib_err <= d].sort_values("calib_hit", ascending=False).head(1)
        chosen[str(d)] = {"echocache": e.iloc[0].to_dict() if len(e) else None,
                          "b3": b.iloc[0].to_dict() if len(b) else None}
        print(f"delta={d:.0%}  B3: {chosen[str(d)]['b3']}\n          Echo: {chosen[str(d)]['echocache']}")

    out = Path("results/calibration") / tag; out.mkdir(parents=True, exist_ok=True)
    grid.to_csv(out / "echocache_grid.csv", index=False); b3.to_csv(out / "b3_grid.csv", index=False)
    (out / "chosen.json").write_text(json.dumps(chosen, indent=2))
    np.savez_compressed(out / "precomputed.npz", S=S, I=I, C=C, V=V)
    if not a.dev:
        from common import blob_io
        for f in ["echocache_grid.csv", "b3_grid.csv", "chosen.json"]:
            blob_io.upload(out / f, f"results/calibration/{tag}/{f}")
    print(f"saved to {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="qqp"); ap.add_argument("--emb", default="minilm")
    ap.add_argument("--top_k", type=int, default=3); ap.add_argument("--dev", action="store_true")
    ap.add_argument("--verifier", default="nli", choices=["nli", "stsb"])
    ap.add_argument("--reuse", action="store_true", help="reuse saved similarities + verifier scores")
    main(ap.parse_args())
