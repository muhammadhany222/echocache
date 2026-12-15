"""Embed the streams with both models and upload (task D2). Logs throughput on the VM (report evidence).
    python -m data.embed_streams --datasets qqp            (add lmsys when its stream exists)"""
import argparse, json, time
from pathlib import Path
import numpy as np, pandas as pd
from common import blob_io, config
from common.embed import embed


def main(a):
    out = Path("local_data/emb"); out.mkdir(parents=True, exist_ok=True)
    log = {}
    for ds in a.datasets:
        df = pd.read_parquet(blob_io.fetch(f"processed/{ds}_stream.parquet")).sort_values("qid")
        for m in config.EMB_MODELS:
            t = time.time()
            E = embed(df.text.tolist(), m, show_progress=True)
            secs = time.time() - t
            np.save(out / f"{ds}_{m}.npy", E)
            blob_io.upload(out / f"{ds}_{m}.npy", f"processed/emb/{ds}_{m}.npy")
            log[f"{ds}_{m}"] = dict(rows=len(df), dim=int(E.shape[1]), seconds=round(secs, 1),
                                    sentences_per_s=round(len(df) / secs, 1))
            print(log[f"{ds}_{m}"], flush=True)
    Path("results/embedding").mkdir(parents=True, exist_ok=True)
    Path("results/embedding/throughput.json").write_text(json.dumps(log, indent=2))
    blob_io.upload("results/embedding/throughput.json", "results/embedding/throughput.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--datasets", nargs="+", default=["qqp"])
    main(ap.parse_args())
