# EchoCache — Adaptive-Threshold Semantic Caching on Microsoft Azure

CS489 Cloud Computing (MSA University), Phase 2.
Team: Mohamed Hany, David Nashaat, Youssef Adel, Shahd Mahmoud. Supervisor: Dr. Rabab Nabawy.

A three-band semantic cache for LLM serving: high-similarity prompts reuse a cached answer, borderline ones are
checked by an NLI cross-encoder verifier, low-similarity ones go to the LLM. Band thresholds are calibrated to a
target wrong-hit rate δ. Compared against no cache, exact match and a fixed similarity threshold.

## Azure resources (Sweden Central, resource group `rg-echocache`)
| Resource | Use |
|---|---|
| Blob Storage `echocache30526`, container `echocache` | `raw/` datasets · `processed/` streams + embeddings · `results/` all outputs |
| VM `vm-echocache` (Standard_D4s_v5, Ubuntu 22.04) | all processing, experiments, Ollama LLM, demo API |
| Ollama `qwen2.5:1.5b` (and `qwen2.5:7b` as 2nd judge) | LLM for cache misses / LLM judge |
| Microsoft Foundry `echocache-foundry` | Azure OpenAI attempt — 0 quota on free trial |
Setup commands: `infra/azure_commands.md`, `infra/setup_vm.sh`.

## Configuration
Secrets in `/opt/echocache/.env` on the VM (never committed), see `.env.example`:
`AZURE_STORAGE_CONNECTION_STRING`, `BLOB_CONTAINER`, `LLM_BASE_URL`, `LLM_MODEL`, `HF_TOKEN` (LMSYS is gated).

## Reproduce (on the VM, in this order)
```bash
cd ~/echocache && source /opt/echocache/venv/bin/activate
python -m infra.profile_llm --n_qqp 300                         # 1. measure LLM latency/tokens  (~35 min)
python -m data.prepare_qqp && python -m data.embed_streams --datasets qqp      # 2. QQP stream + embeddings
python -m data.prepare_lmsys --n 20000 ; python -m data.embed_streams --datasets lmsys   # 3. LMSYS
python -m echocache_method.calibrate --verifier nli               # 4. calibrate B3 + EchoCache (δ = 1/2/5%)
python -m echocache_method.calibrate --verifier stsb              #    verifier ablation
python -m experiments.run_echocache --verifier nli                # 5. online runs, 3 seeds -> Table III
python -m experiments.sweep && python -m experiments.plots        # 6. B1/B2/B3 sweep, 2 embeddings + figures
python -m experiments.bootstrap_ci                                # 7. 95% CIs
python -m experiments.run_lmsys                                   # 8. LMSYS transfer
python -m data.judge_lmsys --delta 0.02 --n 300                   # 9. LLM judge (1.5B) on LMSYS hits
python -m data.judge_lmsys --rejudge qwen2.5:7b && python -m data.judge_lmsys --score --delta 0.02
python -m experiments.run_experiment --approach threshold --tau 0.92 --mode real  --limit 500   # 10. trace validation
python -m experiments.run_experiment --approach threshold --tau 0.92 --mode trace --limit 500
python -m infra.load_test --skip_nocache                          # 11. load test (demo API must be running)
python -m pytest -q tests/
```
Seeds 42/43/44. Long jobs: prefix with `nohup … > name.log 2>&1 &`. Every script uploads its outputs to Blob.

## Demo
See `demo/demo_script.md` (FastAPI `demo/api.py` + Streamlit `demo/ui.py`, reached through an SSH tunnel).

## Code map
`common/` config, Blob I/O, LLM client, embeddings, cache interface, metrics · `data/` dataset preparation + LLM judge ·
`baselines/` B1–B3 · `echocache_method/` EchoCache, verifiers, calibration · `experiments/` runners, sweep,
bootstrap, plots · `infra/` VM setup, LLM profiling, load test · `demo/` API, UI, example finder · `report/figures/`.

## Headline results (QQP test, 13,845 queries)
At a 1% wrong-hit budget EchoCache serves 14.2% of requests from cache vs 10.9% for a calibrated fixed threshold
(+30.2%, 95% CI 26.1–34.3%), within budget (0.97% wrong hits). +9.6% at δ = 2%, +1.1% at δ = 5%.
A hit takes ~32 ms vs ~7 s for an LLM call; API throughput ×6 at an 80% paraphrase hit rate.
