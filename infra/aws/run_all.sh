#!/bin/bash
# Re-run the whole experimental pipeline on the AWS worker EC2 (run as ubuntu, inside the repo):
#   bash infra/aws/run_all.sh [stage]
# Each stage logs to /var/log/echocache/<stage>.log (shipped to CloudWatch Logs /echocache/worker)
# and writes its outputs to S3. Stages can be run individually; "all" runs them in order.
set -uo pipefail
cd /opt/echocache/repo
set -a; . /etc/echocache.env; set +a
export PYTHONUNBUFFERED=1          
source /opt/echocache/venv/bin/activate
export HF_TOKEN=$(python -c "import boto3,os;print(boto3.client('ssm',region_name=os.environ['AWS_REGION']).get_parameter(Name='/echocache/hf_token',WithDecryption=True)['Parameter']['Value'])" 2>/dev/null || true)
L=/var/log/echocache
run() { echo "=== $1 $(date -u +%FT%TZ)"; shift; "$@"; }
stage() {
  case $1 in
    profile)   run profile   python -m infra.profile_llm --n_qqp 300 --n_lmsys 0 ;;
    qqp)       run qqp       sh -c "python -m data.prepare_qqp && python -m data.embed_streams --datasets qqp" ;;
    lmsys)     run lmsys     sh -c "python -m data.prepare_lmsys --n 20000; python -m data.embed_streams --datasets lmsys" ;;
    calibrate) run calibrate sh -c "python -m echocache_method.calibrate --verifier nli && python -m echocache_method.calibrate --verifier stsb" ;;
    echocache) run echocache python -m experiments.run_echocache --verifier nli ;;
    sweep)     run sweep     sh -c "python -m experiments.sweep --embs minilm bge && python -m experiments.plots" ;;
    ci)        run ci        python -m experiments.bootstrap_ci ;;
    lmsysrun)  run lmsysrun  sh -c "python -m experiments.run_lmsys && python -m data.judge_lmsys --delta 0.02 --n 300 && python -m data.judge_lmsys --score --delta 0.02" ;;
    validate)  run validate  sh -c "python -m experiments.run_experiment --approach threshold --tau 0.92 --mode real --limit 500 && python -m experiments.run_experiment --approach threshold --tau 0.92 --mode trace --limit 500" ;;
  esac
}
if [ "${1:-all}" = "all" ]; then
  for s in profile qqp calibrate echocache sweep ci lmsys lmsysrun validate; do stage $s >> $L/$s.log 2>&1; done
else
  stage $1 >> $L/$1.log 2>&1
fi
echo "=== done ${1:-all} $(date -u +%FT%TZ)" >> $L/run_all.log
