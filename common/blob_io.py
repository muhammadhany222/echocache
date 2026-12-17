"""Object-storage helpers. Owner: Mohamed.
Backend is chosen by STORAGE_BACKEND:
  s3    (default on AWS) -> Amazon S3 bucket ECHOCACHE_BUCKET, credentials from the EC2 instance profile (no keys)
  azure                  -> Azure Blob container (original development environment)
The same function names are used everywhere in the code, so experiments are backend-agnostic."""
import os
from pathlib import Path
from . import config

BACKEND = os.getenv("STORAGE_BACKEND", "s3").lower()
_client = None


def _s3():
    global _client
    if _client is None:
        import boto3
        _client = boto3.client("s3", region_name=os.getenv("AWS_REGION", config.AWS_REGION))
    return _client


def _bucket():
    b = os.getenv("ECHOCACHE_BUCKET")
    if not b:
        raise RuntimeError("ECHOCACHE_BUCKET not set (see .env.example / instance user data)")
    return b


def _azure():
    global _client
    if _client is None:
        from azure.storage.blob import ContainerClient
        _client = ContainerClient.from_connection_string(os.environ["AZURE_STORAGE_CONNECTION_STRING"],
                                                         config.BLOB_CONTAINER)
    return _client


def upload(local_path, blob_path: str, overwrite: bool = True) -> None:
    if BACKEND == "s3":
        _s3().upload_file(str(local_path), _bucket(), blob_path)
    else:
        with open(local_path, "rb") as f:
            _azure().upload_blob(blob_path, f, overwrite=overwrite)
    print(f"[{BACKEND}] uploaded {local_path} -> {blob_path}")


def download(blob_path: str, local_path=None) -> Path:
    local = Path(local_path) if local_path else config.DATA_DIR / blob_path
    local.parent.mkdir(parents=True, exist_ok=True)
    if BACKEND == "s3":
        _s3().download_file(_bucket(), blob_path, str(local))
    else:
        with open(local, "wb") as f:
            f.write(_azure().download_blob(blob_path).readall())
    return local


def fetch(blob_path: str) -> Path:
    """Download only if not already cached locally."""
    local = config.DATA_DIR / blob_path
    return local if local.exists() else download(blob_path, local)


def exists(blob_path: str) -> bool:
    if BACKEND == "s3":
        try:
            _s3().head_object(Bucket=_bucket(), Key=blob_path); return True
        except Exception:
            return False
    return _azure().get_blob_client(blob_path).exists()


def list_blobs(prefix: str = "") -> list[str]:
    if BACKEND == "s3":
        out, tok = [], None
        while True:
            kw = dict(Bucket=_bucket(), Prefix=prefix, **({"ContinuationToken": tok} if tok else {}))
            r = _s3().list_objects_v2(**kw)
            out += [o["Key"] for o in r.get("Contents", [])]
            if not r.get("IsTruncated"): return out
            tok = r["NextContinuationToken"]
    return [b.name for b in _azure().list_blobs(name_starts_with=prefix)]
