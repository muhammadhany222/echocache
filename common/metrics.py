"""Metric definitions (Part A / A5). Owner: Shahd. Over the N test queries of a stream run."""
from __future__ import annotations
import json
import numpy as np
import pandas as pd
from . import config


def summarize(dec: pd.DataFrame, approach: str, params: dict, dataset: str, emb: str, seed: int) -> dict:
    """dec: per-query decisions with columns hit, correct, overhead_ms, llm_ms, prompt_tokens,
    completion_tokens, split.  correct is None/NaN when unknown (e.g. LMSYS)."""
    t = dec[dec.split == "test"]
    N = len(t); hits = int(t.hit.sum())
    wrong = int((t.hit & (t.correct == False)).sum())
    lat = t.overhead_ms + t.llm_ms
    vm_usd = t.llm_ms.sum() / 1000 / 3600 * config.VM_PRICE_PER_HOUR_USD
    api_usd = (t.prompt_tokens.sum() * config.API_PRICE_INPUT_PER_1M +
               t.completion_tokens.sum() * config.API_PRICE_OUTPUT_PER_1M) / 1e6
    return dict(approach=approach, dataset=dataset, emb_model=emb, params=json.dumps(params), seed=seed, N=N,
                hit_rate=hits / N,
                error_rate=wrong / N,                                  # vCache definition: wrong hits / all
                precision=(hits - wrong) / hits if hits else np.nan,   # Baral et al.: correct hits / hits
                quality_adjusted_hit_rate=(hits - wrong) / N,          # Kulkarni et al.: only correct hits count
                llm_calls=int((~t.hit).sum()), llm_calls_saved_pct=100 * hits / N,
                tokens=int(t.prompt_tokens.sum() + t.completion_tokens.sum()),
                mean_latency_ms=float(lat.mean()), p50_latency_ms=float(lat.median()),
                p95_latency_ms=float(lat.quantile(0.95)), mean_overhead_ms=float(t.overhead_ms.mean()),
                cost_vm_usd=vm_usd, cost_api_usd=api_usd)
