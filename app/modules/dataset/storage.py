"""Copy a dataset folder to an S3 bucket, and prove that both sides hold the same files."""

from __future__ import annotations

import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from app.modules import history
from app.modules.dataset.common import UsageError, is_junk
from app.modules.dataset.registry import read_csv
from app.modules.dataset.tables import merge_table, read_table

WORKERS = 16
CONNECTIONS = 96  # kept open; an import uploads several samples at once
# only ever in the bucket: written by the browser and by commands
NOT_SYNCED = ("metadata/", "quickcheck/", "hose/", "formulas/", "statistics/", "history/", "imports/")
SHARED_TABLES = {"original/index.csv", "original/evidence.csv", "anonymised/index.csv",
                 "standardised/index.csv"}  # rows from every collection


def connect(**options):
    """A client for the bucket. `options` go to botocore's Config, e.g. read_timeout for many small requests."""
    endpoint = os.environ.get("AWS_ENDPOINT")
    if not endpoint:
        raise UsageError("set AWS_ENDPOINT, AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY")
    try:
        import boto3
        from botocore.config import Config
    except ImportError:
        raise UsageError("sync needs boto3: pip install boto3")
    return boto3.client("s3", endpoint_url=endpoint, config=Config(
        s3={"addressing_style": "path"}, max_pool_connections=CONNECTIONS, retries={"max_attempts": 8, "mode": "standard"},
        request_checksum_calculation="when_required", response_checksum_validation="when_required", **options))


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


def own_ids(root: Path, key: str) -> set[str]:
    """The samples whose rows of a shared table this folder decides on: those it lists, and those it took out."""
    ids = {r["id"] for r in read_csv(root / key)}
    gone = {"anonymised": {"blocked", "withheld"}, "standardised": {"withheld"}}.get(key.split("/")[0], set())
    ids |= {r["id"] for r in read_csv(root / "original" / "index.csv") if r.get("anonymised") in gone}
    return ids


def same_rows(s3, bucket: str, key: str, root: Path) -> bool:
    """Whether the bucket's table says the same about this folder's samples. Empty and missing columns are the same."""
    def comparable(rows: list[dict]) -> list:
        return sorted(sorted((k, v) for k, v in r.items() if v) for r in rows)
    ids = own_ids(root, key)
    return comparable([r for r in read_table(s3, bucket, key)[0] if r["id"] in ids]) == comparable(read_csv(root / key))


def upload_table(s3, bucket: str, key: str, root: Path) -> None:
    rows = read_csv(root / key)
    merge_table(s3, bucket, key, rows, own_ids(root, key), list(rows[0]) if rows else ["id"])


def record_uploads(s3, pool, bucket: str, keys: list[str], before: dict, after: dict) -> None:
    """Write in the history of each sample which of its files were uploaded."""
    folders = {"/".join(key.split("/")[:2]) + "/" for key in keys}
    was: dict[str, dict] = {}
    now_is: dict[str, dict] = {}
    for files, found in ((before, was), (after, now_is)):
        for key, content in files.items():
            found.setdefault("/".join(key.split("/")[:2]) + "/", {})[key] = content
    list(pool.map(lambda f: history.record_files(s3, bucket, f.split("/")[1], f, was.get(f, {}), now_is.get(f, {})), sorted(folders)))


def sync(a, rules, s3=None) -> int:
    s3 = s3 or connect()
    local = local_files(Path(a.root), a.only)
    if not local:
        raise UsageError("nothing to compare: no dataset files under --root")
    keys = sorted(local)

    def different(there: dict) -> list[str]:
        def differs(key: str) -> bool:
            path = local[key]
            if key in SHARED_TABLES and key in there:
                return not same_rows(s3, a.bucket, key, Path(a.root))
            return key not in there or there[key] != (path.stat().st_size, md5(path))
        return [k for k, d in zip(keys, pool.map(differs, keys)) if d]

    def upload(key: str) -> None:
        with open(local[key], "rb") as f:
            s3.put_object(Bucket=a.bucket, Key=key, Body=f)  # a single part, so the ETag is the MD5

    with ThreadPoolExecutor(WORKERS) as pool:
        there = remote_files(s3, a.bucket, a.only)
        todo = different(there)
        if a.upload and todo:
            list(pool.map(upload, [k for k in todo if k not in SHARED_TABLES]))
            for key in sorted(SHARED_TABLES & set(todo)):  # last, so that a table never lists missing files
                upload_table(s3, a.bucket, key, Path(a.root))
            before = there
            print(f"uploaded {len(todo)}")
            there = remote_files(s3, a.bucket, a.only)
            record_uploads(s3, pool, a.bucket, [k for k in todo if k not in SHARED_TABLES], before, there)
            todo = different(there)
    extra = sorted(set(there) - set(local))
    print(f"{len(local)} local, {len(there)} in bucket, {len(todo)} missing or different, {len(extra)} only in bucket")
    for key in (todo + extra)[:10]:
        print(f"  {key}")
    return 1 if todo or extra else 0
