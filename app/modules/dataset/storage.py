"""Copy a dataset folder to an S3 bucket, and prove that both sides hold the same files."""

from __future__ import annotations

import csv
import hashlib
import io
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from app.modules.dataset.common import UsageError, is_junk
from app.modules.dataset.registry import read_csv

WORKERS = 16
NOT_SYNCED = "metadata/"  # written by people in the dataset browser, only ever in the bucket
SHARED_TABLES = {"original/index.csv", "original/evidence.csv", "anonymised/index.csv",
                 "standardised/index.csv"}  # rows from every collection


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
    return {o["Key"]: (o["Size"], o["ETag"].strip('"')) for page in pages for o in page.get("Contents", [])
            if not o["Key"].startswith(NOT_SYNCED)}


def local_files(root: Path, prefix: str) -> dict[str, Path]:
    """Everything below original/, anonymised/ and standardised/, without locks and half-built copies."""
    files = {}
    for top in ("original", "anonymised", "standardised"):
        for p in (root / top).rglob("*"):
            parts = p.relative_to(root).parts
            unfinished = parts[1].startswith((".building-", ".index.lock")) or p.name.endswith(".csv.tmp")
            if p.is_file() and not unfinished and not is_junk(p.name):
                files["/".join(parts)] = p
    return {k: v for k, v in files.items() if k.startswith(prefix)}


def unknown_ids(s3, bucket: str, key: str, root: Path) -> set[str]:
    """Samples in the bucket's table that this folder does not know. Withheld or blocked ones are known."""
    text = s3.get_object(Bucket=bucket, Key=key)["Body"].read().decode("utf-8-sig")
    known = {r["id"] for name in ("original/index.csv", key) for r in read_csv(root / name)}
    return {r["id"] for r in csv.DictReader(io.StringIO(text, newline=""))} - known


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
            held = {}
            for key in SHARED_TABLES & set(todo) & set(there):
                if lost := unknown_ids(s3, a.bucket, key, Path(a.root)):
                    held[key] = len(lost)
            ready = [k for k in todo if k not in held]
            list(pool.map(upload, ready))
            print(f"uploaded {len(ready)}")
            for key, count in sorted(held.items()):
                print(f"{key}  NOT UPLOADED: the bucket has {count} samples that are not in the local index.csv")
            there = remote_files(s3, a.bucket, a.only)
            todo = different(there)
    extra = sorted(set(there) - set(local))
    print(f"{len(local)} local, {len(there)} in bucket, {len(todo)} missing or different, {len(extra)} only in bucket")
    for key in (todo + extra)[:10]:
        print(f"  {key}")
    return 1 if todo or extra else 0
