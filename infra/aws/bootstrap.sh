#!/bin/bash
# EC2 first-boot setup, called from user data:  bootstrap.sh <api|worker> <bucket> <region> <instance-type>
# Ubuntu 22.04 AMI. No credentials anywhere: S3 / SSM / CloudWatch access comes from the instance profile role.
set -euxo pipefail
export HOME=${HOME:-/root}          # user data runs without HOME; the ollama CLI needs it
ROLE=$1; BUCKET=$2; REGION=$3; ITYPE=$4
REPO=/opt/echocache/repo; VENV=/opt/echocache/venv; LOG=/var/log/echocache
mkdir -p $LOG /data/echocache
export DEBIAN_FRONTEND=noninteractive

cat > /etc/echocache.env <<ENV
STORAGE_BACKEND=s3
ECHOCACHE_BUCKET=$BUCKET
AWS_REGION=$REGION
AWS_DEFAULT_REGION=$REGION
INSTANCE_TYPE=$ITYPE
INSTANCE_ROLE=$ROLE
LLM_BASE_URL=http://localhost:11434/v1
LLM_MODEL=qwen2.5:1.5b
ENV

apt-get update -y
apt-get install -y python3-venv python3-pip git htop curl

# CloudWatch agent: ships /var/log/echocache/*.log to CloudWatch Logs
curl -fsSL -o /tmp/cwagent.deb https://amazoncloudwatch-agent.s3.amazonaws.com/ubuntu/amd64/latest/amazon-cloudwatch-agent.deb
dpkg -i /tmp/cwagent.deb
GROUP=/echocache/$ROLE
cat > /opt/aws/amazon-cloudwatch-agent/etc/amazon-cloudwatch-agent.json <<CW
{"logs":{"logs_collected":{"files":{"collect_list":[
  {"file_path":"$LOG/*.log","log_group_name":"$GROUP","log_stream_name":"{instance_id}/{file_basename}"},
  {"file_path":"/var/log/echocache-bootstrap.log","log_group_name":"$GROUP","log_stream_name":"{instance_id}/bootstrap"}]}}},
 "metrics":{"namespace":"EchoCache","append_dimensions":{"InstanceId":"\${aws:InstanceId}"},
  "metrics_collected":{"mem":{"measurement":["mem_used_percent"]},"disk":{"measurement":["used_percent"],"resources":["/"]}}}}
CW
/opt/aws/amazon-cloudwatch-agent/bin/amazon-cloudwatch-agent-ctl -a fetch-config -m ec2 -s \
  -c file:/opt/aws/amazon-cloudwatch-agent/etc/amazon-cloudwatch-agent.json

# Python environment
python3 -m venv $VENV
$VENV/bin/pip install -q --upgrade pip
$VENV/bin/pip install -q torch --index-url https://download.pytorch.org/whl/cpu
$VENV/bin/pip install -q -r $REPO/requirements.txt
chown -R ubuntu:ubuntu /opt/echocache /data/echocache $LOG

# LLM server (Ollama) + model
curl -fsSL https://ollama.com/install.sh | sh
systemctl enable --now ollama || true
for i in $(seq 1 60); do curl -s localhost:11434 >/dev/null && break; sleep 2; done
for i in 1 2 3; do ollama pull qwen2.5:1.5b && break; sleep 10; done

if [ "$ROLE" = "api" ]; then
  # pre-download embedding + verifier models so the first request is fast
  sudo -u ubuntu bash -c "cd $REPO && set -a && . /etc/echocache.env && set +a && $VENV/bin/python -c \
    'from sentence_transformers import SentenceTransformer, CrossEncoder; SentenceTransformer(\"sentence-transformers/all-MiniLM-L6-v2\"); CrossEncoder(\"cross-encoder/nli-deberta-v3-small\")'"
  cat > /etc/systemd/system/echocache-api.service <<UNIT
[Unit]
Description=EchoCache API
After=network-online.target ollama.service
[Service]
User=ubuntu
WorkingDirectory=$REPO
EnvironmentFile=/etc/echocache.env
ExecStart=/bin/bash -c '$VENV/bin/uvicorn demo.api:app --host 0.0.0.0 --port 8000 >> $LOG/api.log 2>&1'
Restart=always
[Install]
WantedBy=multi-user.target
UNIT
  cat > /etc/systemd/system/echocache-ui.service <<UNIT
[Unit]
Description=EchoCache UI
After=echocache-api.service
[Service]
User=ubuntu
WorkingDirectory=$REPO
EnvironmentFile=/etc/echocache.env
ExecStart=/bin/bash -c '$VENV/bin/streamlit run demo/ui.py --server.port 8501 --server.address 0.0.0.0 --server.headless true >> $LOG/ui.log 2>&1'
Restart=always
[Install]
WantedBy=multi-user.target
UNIT
  systemctl daemon-reload
  systemctl enable --now echocache-api echocache-ui
fi
echo "BOOTSTRAP DONE role=$ROLE" | tee $LOG/bootstrap-done.log
