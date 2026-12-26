"""Copy a dataset folder to an S3 bucket, and prove that both sides hold the same files."""

from __future__ import annotations

import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from app.modules.dataset.common import UsageError, is_junk

WORKERS = 16


def connect():
    endpoint = os.environ.get("AWS_ENDPOINT")
    if not endpoint:
        raise UsageError("set AWS_ENDPOINT, AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY")
    try:
        import boto3
        from botocore.config import Config
    except ImportError:
        raise UsageError("sync needs boto3: pip install boto3")
    return boto3.client("s3", endpoint_url=endpoint, config=Config(
        s3={"addressing_style": "path"}, max_pool_connections=WORKERS, retries={"max_attempts": 8, "mode": "standard"},
        request_checksum_calculation="when_required", response_checksum_validation="when_required"))


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def remote_files(s3, bucket: str, prefix: str) -> dict[str, tuple[int, str]]:
    pages = s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix)
    return {o["Key"]: (o["Size"], o["ETag"].strip('"')) for page in pages for o in page.get("Contents", [])}


def local_files(root: Path, prefix: str) -> dict[str, Path]:
    """Everything below original/ and anonymised/, without locks and half-built copies."""
    files = {}
    for top in ("original", "anonymised"):
        for p in (root / top).rglob("*"):
            parts = p.relative_to(root).parts
            unfinished = parts[1].startswith((".building-", ".index.lock")) or p.name.endswith(".csv.tmp")
            if p.is_file() and not unfinished and not is_junk(p.name):
                files["/".join(parts)] = p
    return {k: v for k, v in files.items() if k.startswith(prefix)}


def sync(a, rules, s3=None) -> int:
    s3 = s3 or connect()
    local = local_files(Path(a.root), a.only)
    if not local:
        raise UsageError("nothing to compare: no dataset files under --root")
    keys = sorted(local)

    def different(there: dict) -> list[str]:
        def differs(key: str) -> bool:
            path = local[key]
            return key not in there or there[key] != (path.stat().st_size, md5(path))
        return [k for k, d in zip(keys, pool.map(differs, keys)) if d]

    def upload(key: str) -> None:
        with open(local[key], "rb") as f:
            s3.put_object(Bucket=a.bucket, Key=key, Body=f)  # a single part, so the ETag is the MD5

    with ThreadPoolExecutor(WORKERS) as pool:
        there = remote_files(s3, a.bucket, a.only)
        todo = different(there)
        if a.upload and todo:
            list(pool.map(upload, todo))
            print(f"uploaded {len(todo)}")
            there = remote_files(s3, a.bucket, a.only)
            todo = different(there)
    extra = sorted(set(there) - set(local))
    print(f"{len(local)} local, {len(there)} in bucket, {len(todo)} missing or different, {len(extra)} only in bucket")
    for key in (todo + extra)[:10]:
        print(f"  {key}")
    return 1 if todo or extra else 0
