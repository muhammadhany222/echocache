"""Load the QQP/LMSYS stream + embeddings (David's contract), or build a small DEV stream from
Hugging Face so the method can be developed before the real data lands. DEV results are never reported."""
from __future__ import annotations
import zlib
import numpy as np
import pandas as pd
from common import config


def load_stream(dataset: str = "qqp", emb: str = "minilm", dev: bool = False):
    if dev:
        return _dev_stream(emb)
    from common import blob_io
    df = pd.read_parquet(blob_io.fetch(f"processed/{dataset}_stream.parquet"))
    E = np.load(blob_io.fetch(f"processed/emb/{dataset}_{emb}.npy")).astype("float32")
    assert len(df) == len(E), "stream and embeddings must align row by row"
    return df.sort_values("qid").reset_index(drop=True), E


def _dev_stream(emb: str, n_pairs: int = 3000, seed: int = 42):
    """Small stream from the QQP *validation* split: union-find over duplicate pairs -> group_id."""
    from datasets import load_dataset
    from sentence_transformers import SentenceTransformer
    ds = load_dataset("nyu-mll/glue", "qqp", split="validation").shuffle(seed=seed).select(range(n_pairs))
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x

    texts = []
    for r in ds:
        a, b = r["question1"].strip(), r["question2"].strip()
        for t in (a, b):
            if t not in parent:
                find(t); texts.append(t)
        if r["label"] == 1:
            parent[find(a)] = find(b)
    rng = np.random.default_rng(seed)
    rng.shuffle(texts)
    roots = {}
    gid = [roots.setdefault(find(t), len(roots)) for t in texts]
    df = pd.DataFrame({"qid": range(len(texts)), "text": texts, "group_id": gid})
    df["split"] = ["calib" if zlib.crc32(str(g).encode()) % 10 < 3 else "test" for g in df.group_id]
    model = SentenceTransformer(config.EMB_MODELS[emb])
    E = model.encode(df.text.tolist(), normalize_embeddings=True, batch_size=256,
                     show_progress_bar=True).astype("float32")
    print(f"[dev] stream of {len(df)} questions, {df.group_id.nunique()} groups")
    return df, E
