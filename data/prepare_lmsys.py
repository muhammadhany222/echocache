"""LMSYS-Chat-1M stream (task D3). Gated dataset: HF_TOKEN must be in .env.

Output processed/lmsys_stream.parquet [qid, text, conversation_id, split]  (no group_id: no human labels)
       processed/lmsys_stats.json
Keeps: language == English, first user turn, 10-500 chars, not dominated by redaction tokens (NAME_x).
Takes the first --n prompts in dataset order (keeps natural repetition, e.g. repeated test prompts).
split by conversation_id hash 30/70.
    python -m data.prepare_lmsys --n 20000
"""
import argparse, json, os, re, zlib
from pathlib import Path
import pandas as pd
from datasets import load_dataset
from common import blob_io
from common.text import normalize

RED = re.compile(r"NAME_\d+")


def main(a):
    ds = load_dataset("lmsys/lmsys-chat-1m", split="train", streaming=True, token=os.environ["HF_TOKEN"])
    rows, seen = [], 0
    for r in ds:
        seen += 1
        if r["language"] != "English" or not r["conversation"]:
            continue
        p = r["conversation"][0]["content"].strip()
        if not (10 <= len(p) <= 500) or len(RED.findall(p)) * 6 > 0.2 * len(p):
            continue
        rows.append(dict(text=p, conversation_id=r["conversation_id"], model=r["model"]))
        if len(rows) >= a.n:
            break
    df = pd.DataFrame(rows)
    df.insert(0, "qid", range(len(df)))
    df["split"] = ["calib" if zlib.crc32(c.encode()) % 10 < 3 else "test" for c in df.conversation_id]
    out = Path("local_data/lmsys"); out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / "lmsys_stream.parquet", index=False)
    norm = df.text.map(normalize)
    stats = dict(rows_scanned=seen, stream_queries=len(df), unique_normalized=int(norm.nunique()),
                 exact_repeat_share=round(1 - norm.nunique() / len(df), 4),
                 mean_chars=round(df.text.str.len().mean(), 1),
                 calib_queries=int((df.split == "calib").sum()), test_queries=int((df.split == "test").sum()),
                 top_models=df.model.value_counts().head(5).to_dict())
    (out / "lmsys_stats.json").write_text(json.dumps(stats, indent=2))
    blob_io.upload(out / "lmsys_stream.parquet", "processed/lmsys_stream.parquet")
    blob_io.upload(out / "lmsys_stats.json", "processed/lmsys_stats.json")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=20000)
    main(ap.parse_args())
