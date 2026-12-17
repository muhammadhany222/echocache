"""Shared constants. Owner: Mohamed. Ask before changing."""
import os
from pathlib import Path
from dotenv import load_dotenv

# .env: repo root first, then the shared VM file
REPO_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(REPO_ROOT / ".env")
load_dotenv("/opt/echocache/.env")
load_dotenv("/etc/echocache.env")          # written by EC2 user data on AWS

# Local cache of Blob files (shared folder on the VM, ./local_data elsewhere)
DATA_DIR = Path("/data/echocache") if Path("/data/echocache").exists() else REPO_ROOT / "local_data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

BLOB_CONTAINER = os.getenv("BLOB_CONTAINER", "echocache")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:11434/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:1.5b")
LLM_MAX_TOKENS = 128
LLM_TEMPERATURE = 0.0

SEEDS = [42, 43, 44]
EMB_MODELS = {
    "minilm": "sentence-transformers/all-MiniLM-L6-v2",
    "bge": "BAAI/bge-small-en-v1.5",
}
THRESHOLDS = [0.70, 0.75, 0.80, 0.85, 0.88, 0.90, 0.92, 0.95, 0.97, 0.99]
TARGET_DELTAS = [0.01, 0.02, 0.05]

# --- Cloud config (report Table II) ---
AWS_REGION = os.getenv("AWS_REGION", "us-east-1")
AZURE_REGION = AWS_REGION            # kept for old scripts that print the region
VM_SIZE = os.getenv("INSTANCE_TYPE", "m7i-flex.large")
# On-demand Linux price of the instance type (USD/hour) - verify on the EC2 pricing page and cite in the report
VM_PRICE_PER_HOUR_USD = float(os.getenv("INSTANCE_PRICE_PER_HOUR", "0.0958"))
# API-equivalent reference price, gpt-4o-mini. TODO: verify on Azure OpenAI pricing page and cite
API_PRICE_INPUT_PER_1M = 0.15
API_PRICE_OUTPUT_PER_1M = 0.60
