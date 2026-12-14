#!/usr/bin/env bash
# Reproducible VM setup (what was run on vm-echocache, 14 Dec 2026). Run as the admin user.
set -e
sudo apt-get update -y && sudo apt-get install -y python3-venv python3-pip git htop
sudo groupadd -f echocache && sudo usermod -aG echocache "$USER"
sudo mkdir -p /opt/echocache /data/echocache
sudo chown -R "$USER":echocache /opt/echocache /data/echocache && sudo chmod -R 2775 /opt/echocache /data/echocache
python3 -m venv /opt/echocache/venv
/opt/echocache/venv/bin/pip install --upgrade pip
/opt/echocache/venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
/opt/echocache/venv/bin/pip install -r "$(dirname "$0")/../requirements.txt"
chmod -R g+w /opt/echocache/venv
curl -fsSL https://ollama.com/install.sh | sh
sleep 5 && ollama pull qwen2.5:1.5b
