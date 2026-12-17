# EchoCache — Adaptive-Threshold Semantic Caching for LLM Serving on AWS

CS489 Cloud Computing (MSA University), Phase 2 · Supervisor: Dr. Rabab Nabawy
Team: Mohamed Hany (247223) · David Nashaat (247687) · Youssef Adel (247121) · Shahd Mahmoud (248459)

A three-band semantic cache for LLM serving: high-similarity prompts reuse a cached answer, borderline ones are
checked by an NLI cross-encoder verifier, low-similarity ones go to the LLM. Band thresholds are calibrated to a
target wrong-hit rate δ. Compared against no cache, exact match and a fixed similarity threshold, on Quora Question
Pairs (human duplicate labels) and LMSYS-Chat-1M.

## AWS architecture (region eu-north-1, deployed with CloudFormation)
Template: [`infra/aws/echocache-stack.yaml`](infra/aws/echocache-stack.yaml) · diagram: `report/figures/echocache_aws_architecture_v3.drawio`

| Resource | Configuration | Purpose |
|---|---|---|
| VPC 10.0.0.0/16, 2 AZs | public subnets 10.0.0.0/24, 10.0.2.0/24 · private 10.0.1.0/24, 10.0.3.0/24 | network isolation |
| Internet gateway + NAT gateway | public route → IGW; private route → NAT | inbound only to the ALB; outbound-only for EC2 |
| S3 gateway endpoint | on the private route table | S3 traffic stays on AWS, skips the NAT |
| Security groups | ALB: 80 from internet, 8000 from `ApiAllowedCidr` · App: 8000/8501 from ALB SG only · Worker: no inbound | least exposure, **no SSH** |
| S3 bucket `echocache-<account>-<region>` | Block Public Access on, versioning, SSE-S3, 30-day non-current expiry | `raw/` `processed/` `results/` |
| IAM role + instance profile | S3 access to this bucket only, SSM core, CloudWatch agent, read `/echocache/*` parameters | **no access keys anywhere** |
| Worker EC2 | m7i-flex.large (2 vCPU, 8 GiB), Ubuntu 22.04, 40 GB gp3 encrypted, private subnet | all preprocessing + experiments |
| Launch template + Auto Scaling group + ALB | m7i-flex.large, min 1 / max 2 across 2 AZs, target tracking CPU 50 % | demo API (:8000) and UI (:80) |
| CloudWatch | dashboard `echocache`, log groups `/echocache/api`, `/echocache/worker`, alarms (ASG CPU, ALB 5xx, worker idle → stop) | monitoring + cost control |
| Lambda `echocache-results-indexer` | triggered by `results/*.csv` in S3, own role + log group | catalogues results in `results/index.json` |
| SSM Parameter Store `/echocache/hf_token` | SecureString | Hugging Face token for the gated LMSYS dataset |

**Instance type choice:** m7i-flex.large has 8 GiB RAM, enough to hold the LLM (Qwen2.5-1.5B, ~1 GB), the
embedding model and the NLI verifier together, and is Free-plan eligible. Smaller types (t3.small, 2 GiB) run out of memory.
**Access:** no key pair is used — instances are in private subnets and administered through SSM Session Manager.
**Per-member access:** the account's organization SCP denies `iam:CreateUser`/`iam:CreateGroup`; members are added with
the console's Team feature instead.

## Deploy (AWS CloudShell)
Full step-by-step guide: [`infra/aws/DEPLOY.md`](infra/aws/DEPLOY.md). Short version:
```bash
git clone https://github.com/muhammadhany222/echocache.git && cd echocache
read -s -p "HF token: " T && aws ssm put-parameter --name /echocache/hf_token --type SecureString --value "$T" --overwrite && unset T
aws cloudformation deploy --stack-name echocache --template-file infra/aws/echocache-stack.yaml --capabilities CAPABILITY_NAMED_IAM
aws cloudformation describe-stacks --stack-name echocache --query "Stacks[0].Outputs" --output table
```
Each instance sets itself up from `infra/aws/bootstrap.sh` (user data): Python env, CloudWatch agent, Ollama + model;
API instances also start the FastAPI and Streamlit services.

## Reproduce every result (on the worker EC2)
```bash
W=<WorkerInstanceId output>; aws ssm start-session --target $W      # shell on the worker, no SSH
sudo -iu ubuntu && cd /opt/echocache/repo && git pull
nohup bash infra/aws/run_all.sh all >/dev/null 2>&1 &              # ~6-8 h, logs -> CloudWatch /echocache/worker
```
`run_all.sh` stages (each can be run alone, e.g. `bash infra/aws/run_all.sh calibrate`):

| Stage | Command(s) | Output in S3 | Report |
|---|---|---|---|
| profile | `python -m infra.profile_llm --n_qqp 300` | `results/llm_profile/` | LLM latency / tokens |
| qqp | `python -m data.prepare_qqp && python -m data.embed_streams --datasets qqp` | `raw/qqp/`, `processed/` | Table I |
| calibrate | `python -m echocache_method.calibrate --verifier nli` (+ `stsb`) | `results/calibration/` | settings per δ |
| echocache | `python -m experiments.run_echocache --verifier nli` | `results/echocache/` | Table III |
| sweep | `python -m experiments.sweep && python -m experiments.plots` | `results/sweep/`, `results/figures/` | Figs. 2–5 |
| ci | `python -m experiments.bootstrap_ci` | `results/bootstrap/` | 95 % CIs |
| lmsys / lmsysrun | `data.prepare_lmsys`, `experiments.run_lmsys`, `data.judge_lmsys` | `results/lmsys/` | transfer test |
| validate | `experiments.run_experiment --mode real/trace --limit 500` | `results/runs/` | simulation check |

Scaling test (from CloudShell): `python3 infra/aws/scale_test.py http://<alb>:8000 --minutes 30 --concurrency 6 --bucket <bucket>`.
Seeds 42/43/44. Unit tests: `python -m pytest -q tests/`.

## Demo
Open the `LoadBalancerUrl` output in a browser (served by the Auto Scaling group). Script: `demo/demo_script.md`.

## Code map
`common/` config, S3 I/O (`blob_io.py`, instance-profile credentials), LLM client, embeddings, cache interface, metrics ·
`data/` dataset preparation + LLM judge · `baselines/` B1–B3 · `echocache_method/` EchoCache, verifiers, calibration ·
`experiments/` runners, sweep, bootstrap, plots · `infra/aws/` CloudFormation, bootstrap, run_all, scale test ·
`demo/` FastAPI + Streamlit · `report/figures/`.

## Cost control and clean-up
≈ $0.10/h per EC2 + $0.045/h NAT + ~$0.02/h ALB. The worker stops itself after 2 h idle. After grading:
`aws cloudformation delete-stack --stack-name echocache` (then empty and delete the retained S3 bucket).

*Development history:* the prototype was first built on Microsoft Azure (VM + Blob Storage); the storage layer keeps an
`azure` backend (`STORAGE_BACKEND=azure`), but all reported results are produced on AWS.
