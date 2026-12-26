"""Build the bags of a dataset bucket, one sample at a time.

For each sample the anonymised copy is downloaded, packaged and checked. The bucket then copies the spectra
itself, so only the few new files are uploaded. Bags that are up to date are skipped, so a run can be
stopped and started again, and it needs disk space only for the samples it is working on.
"""

from __future__ import annotations

import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from app.modules.dataset.bags import BAG_COLUMNS, BAG_VERSION, make_bag, report
from app.modules.dataset.common import UsageError
from app.modules.dataset.reader import reader_command
from app.modules.dataset.registry import ID_RE
from app.modules.dataset.storage import WORKERS, connect, md5, remote_files
from app.modules.dataset.tables import merge_table, read_table

ORIGINAL, PUBLIC, BAGS = "original/index.csv", "anonymised/index.csv", "standardised/index.csv"
MERGE_EVERY = 50  # samples between two updates of the index


def upload(s3, pool, bucket: str, root: Path, sid: str, there: dict[str, tuple[int, str]]) -> None:
    """Bring the bag into the bucket. What an earlier bag of the sample left behind is removed."""
    folder = f"standardised/{sid}/"
    local = {p.relative_to(root).as_posix(): p for p in (root / folder).rglob("*") if p.is_file()}
    want = {key: (path.stat().st_size, md5(path)) for key, path in local.items()}

    def put(key: str) -> None:
        source = key.replace(f"{folder}data/", "anonymised/", 1)
        if there.get(source) == want[key]:
            s3.copy_object(Bucket=bucket, Key=key, CopySource={"Bucket": bucket, "Key": source})
        else:
            with open(local[key], "rb") as f:
                s3.put_object(Bucket=bucket, Key=key, Body=f)

    list(pool.map(put, local))
    result = remote_files(s3, bucket, folder)
    for key in set(result) - set(want):
        s3.delete_object(Bucket=bucket, Key=key)
    wrong = [key for key in want if result.get(key) != want[key]]
    if wrong:
        raise OSError(f"{len(wrong)} files did not arrive intact")


def choose(a, originals: list[dict], public: list[dict]) -> list[dict]:
    ids = {r["id"] for r in public}
    if unknown := set(a.ids) - ids:
        raise UsageError(f"no anonymised copy: {', '.join(sorted(unknown))}")
    if a.ids:
        ids = set(a.ids)
    elif a.source:
        ids &= {r["id"] for r in originals if r["source"] in a.source}
    elif not a.all:
        raise UsageError("give ids, --source or --all")
    return [r for r in public if r["id"] in ids and ID_RE.match(r["id"])]


def bag_bucket(a, rules, s3=None) -> int:
    s3 = s3 or connect()
    command = reader_command()
    Path(a.root).mkdir(parents=True, exist_ok=True)
    originals = read_table(s3, a.bucket, ORIGINAL)[0]
    checksums = {r["id"]: r["anonymised_sha256"] for r in originals}
    public = read_table(s3, a.bucket, PUBLIC)[0]
    old = {r["id"]: r for r in read_table(s3, a.bucket, BAGS)[0]}
    counts = {"built": 0, "failed": 0, "current": 0}
    finished: list[dict] = []
    todo = []
    for row in choose(a, originals, public):
        before = old.get(row["id"], {})
        if a.force or (before.get("anonymised_sha256"), before.get("bag_version")) != (checksums.get(row["id"]), BAG_VERSION):
            todo.append(row)
            continue
        counts["current"] += 1
        if any((before.get(k) or "") != v for k, v in row.items()):
            finished.append({**before, **row})  # the bag stays, only the index changes
    for sid in sorted(set(old) - {r["id"] for r in public}):
        print(f"{sid}  has a bag but no anonymised copy any more")

    def merge() -> None:
        if finished:
            merge_table(s3, a.bucket, BAGS, finished, {r["id"] for r in finished}, BAG_COLUMNS)
            print(f"{len(finished)} rows written to {BAGS}", flush=True)
            finished.clear()

    with ThreadPoolExecutor(WORKERS) as transfers, ThreadPoolExecutor(max(1, a.jobs)) as pool:

        def one(row: dict) -> tuple[dict, str, list[str]]:
            sid = row["id"]
            with tempfile.TemporaryDirectory(prefix="bag-", dir=a.root) as folder:
                root = Path(folder)
                there = remote_files(s3, a.bucket, f"anonymised/{sid}/")

                def fetch(key: str) -> None:
                    (root / key).parent.mkdir(parents=True, exist_ok=True)
                    s3.download_file(a.bucket, key, str(root / key))

                list(transfers.map(fetch, there))
                row, state, problems = make_bag(root, row, {}, command)
                if not problems and row["anonymised_sha256"] != checksums.get(sid):
                    problems = ["the anonymised copy is not the one in original/index.csv"]
                if not problems:
                    upload(s3, transfers, a.bucket, root, sid, there)
                return row, state, problems

        jobs = {pool.submit(one, row): row for row in todo}
        try:
            for job in as_completed(jobs):
                if error := job.exception():
                    row, state, problems = jobs[job], "", [f"{type(error).__name__}: {error}"]
                else:
                    row, state, problems = job.result()
                counts["failed" if problems else "built"] += 1
                report(row, state, problems)
                if not problems:
                    finished.append(row)
                if len(finished) >= MERGE_EVERY:
                    merge()
        finally:
            pool.shutdown(cancel_futures=True)
            merge()
    print(f"{counts['built']} built, {counts['failed']} failed, {counts['current']} already up to date (bag version {BAG_VERSION})")
    return 1 if counts["failed"] else 0
