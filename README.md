# EchoCache — Adaptive-Threshold Semantic Caching on Azure

CS489 Cloud Computing (MSA University), Phase 2. Team: Mohamed Hany, David Nashaat, Shahd Mahmoud, Youssef Adel.

## Cloud setup (Azure, Sweden Central)
- Resource group `rg-echocache`
- Blob Storage `echocache30526`, container `echocache` (`raw/`, `processed/`, `results/`)
- VM `vm-echocache` (Standard_D4s_v5, Ubuntu 22.04): experiments, embeddings, Ollama `qwen2.5:1.5b`, demo API

## Run on the VM
```bash
ssh <you>@<VM_IP>
cd ~/echocache && git pull
source /opt/echocache/venv/bin/activate
python -m common.llm_client          # smoke test
```
Secrets live in `/opt/echocache/.env` (VM) or a local `.env` (copy `.env.example`). Never commit them.

## Ownership
`common/config.py, blob_io.py, llm_client.py, infra/, demo/` Mohamed · `data/, common/embed.py` David ·
`common/cache_base.py, common/metrics.py, baselines/, experiments/` Shahd · `echocache_method/` Youssef.
Work on your own branch, open a PR to `main`, edit only your folders.

<!-- TODO: full reproduction steps per experiment (David + Mohamed) -->
