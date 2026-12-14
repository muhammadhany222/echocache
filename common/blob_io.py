"""Azure Blob helpers. Owner: Mohamed."""
import os
from pathlib import Path
from azure.storage.blob import ContainerClient
from . import config

_client = None

def _container() -> ContainerClient:
    global _client
    if _client is None:
        conn = os.environ.get("AZURE_STORAGE_CONNECTION_STRING")
        if not conn:
            raise RuntimeError("AZURE_STORAGE_CONNECTION_STRING missing - see .env.example")
        _client = ContainerClient.from_connection_string(conn, config.BLOB_CONTAINER)
    return _client

def upload(local_path, blob_path: str, overwrite: bool = True) -> None:
    with open(local_path, "rb") as f:
        _container().upload_blob(blob_path, f, overwrite=overwrite)
    print(f"[blob] uploaded {local_path} -> {blob_path}")

def download(blob_path: str, local_path=None) -> Path:
    """Download to local_path (default: DATA_DIR/blob_path). Returns the local path."""
    local = Path(local_path) if local_path else config.DATA_DIR / blob_path
    local.parent.mkdir(parents=True, exist_ok=True)
    with open(local, "wb") as f:
        f.write(_container().download_blob(blob_path).readall())
    return local

def fetch(blob_path: str) -> Path:
    """Download only if not already cached locally."""
    local = config.DATA_DIR / blob_path
    return local if local.exists() else download(blob_path, local)

def exists(blob_path: str) -> bool:
    return _container().get_blob_client(blob_path).exists()

def list_blobs(prefix: str = "") -> list[str]:
    return [b.name for b in _container().list_blobs(name_starts_with=prefix)]
