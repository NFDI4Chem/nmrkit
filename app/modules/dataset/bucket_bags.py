"""Build the bags of a dataset bucket, one sample at a time.

For each sample the original is downloaded, packaged and checked. The bucket then copies the spectra
itself, so only the new files are uploaded. An older bag is replaced only when the new one is valid.
Bags that are up to date are skipped, so a run can be stopped and started again, and it needs disk
space only for the samples it is working on.
"""

from __future__ import annotations

import contextlib
import json
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from app.modules import history
from app.modules.bag_contents import contents_of, differences
from app.modules.dataset.anonymise import PUBLIC_COLUMNS
from app.modules.dataset.bags import (
    BAG_COLUMNS,
    BAG_VERSION,
    COLLECTIONS,
    COMPOUND_SAMPLES,
    COMPOUNDS,
    WITHOUT_BAG,
    add_structures,
    fingerprint,
    is_current,
    make_bag,
    report,
)
from app.modules.dataset.common import UsageError
from app.modules.dataset.corrections import load_corrections
from app.modules.dataset.reader import Readers, check_viewer, reader_command
from app.modules.dataset.scales import SCALES, by_sample
from app.modules.dataset.storage import WORKERS, connect, md5, remote_files
from app.modules.dataset.tables import merge_table, read_table

ORIGINAL, PUBLIC, BAGS = "original/index.csv", "anonymised/index.csv", "standardised/index.csv"
MERGE_EVERY = 50  # samples between two updates of the index


def upload(s3, pool, bucket: str, root: Path, sid: str, original: dict[str, tuple[int, str]]) -> None:
    """Bring the bag into the bucket. What an earlier bag of the sample left behind is removed last."""
    folder = f"standardised/{sid}/"
    local = {p.relative_to(root).as_posix(): p for p in (root / folder).rglob("*") if p.is_file()}
    want = {key: (path.stat().st_size, md5(path)) for key, path in local.items()}
    there = remote_files(s3, bucket, folder)
    same = {content: key for key, content in original.items()}
    said = {}  # what the old bag says, which is gone once the new one is there
    with contextlib.suppress(ValueError, KeyError, TypeError, AttributeError):  # an old bag can be damaged
        said = contents_of(there, lambda key: s3.get_object(Bucket=bucket, Key=key)["Body"].read())

    def put(key: str) -> None:
        if there.get(key) == want[key]:
            return
        if source := same.get(want[key]):
            s3.copy_object(Bucket=bucket, Key=key, CopySource={"Bucket": bucket, "Key": source})
        else:
            with open(local[key], "rb") as f:
                s3.put_object(Bucket=bucket, Key=key, Body=f)

    list(pool.map(put, local))
    result = remote_files(s3, bucket, folder)
    wrong = [key for key in want if result.get(key) != want[key]]
    if wrong:
        raise OSError(f"{len(wrong)} files did not arrive intact")
    list(pool.map(lambda key: s3.delete_object(Bucket=bucket, Key=key), set(result) - set(want)))
    says = {}
    with contextlib.suppress(ValueError, KeyError, TypeError, AttributeError):  # the bag is valid; only its history is shorter
        says = differences(said, contents_of(local, lambda key: local[key].read_bytes())) if there else {}
    history.record_files(s3, bucket, sid, folder, there, want, values=says)


class StorageFull(Exception):
    """The bag was not uploaded, because the storage refused an earlier one."""


def is_full(error: BaseException | None) -> bool:
    return getattr(error, "response", {}).get("Error", {}).get("Code") == "QuotaExceeded"


def choose(a, originals: list[dict]) -> list[dict]:
    rows = {r["id"]: r for r in originals if r["anonymised"] and r["anonymised"] not in WITHOUT_BAG}
    if unknown := set(a.ids) - set(rows):
        raise UsageError(f"unknown, held or withheld: {', '.join(sorted(unknown))}")
    if a.ids:
        return [rows[sid] for sid in a.ids]
    if not a.source and not a.all:
        raise UsageError("give ids, --source or --all")
    return [r for r in rows.values() if a.all or r["source"] in a.source]


def read_corrections(s3, bucket: str, known: set[str], rules: dict) -> dict[str, dict]:
    with tempfile.TemporaryDirectory() as folder:
        for key in remote_files(s3, bucket, "original/_sources/"):
            if key.endswith("/corrections.json"):
                (Path(folder) / key).parent.mkdir(parents=True, exist_ok=True)
                s3.download_file(bucket, key, str(Path(folder) / key))
        return load_corrections(Path(folder), known, rules)


def read_collections(s3, bucket: str) -> dict[str, dict]:
    try:
        return json.loads(s3.get_object(Bucket=bucket, Key=COLLECTIONS)["Body"].read())
    except s3.exceptions.NoSuchKey:
        return {}


def bag_bucket(a, rules, s3=None) -> int:
    s3 = s3 or connect()
    Path(a.root).mkdir(parents=True, exist_ok=True)
    originals = read_table(s3, a.bucket, ORIGINAL)[0]
    add_structures(originals, read_table(s3, a.bucket, COMPOUNDS)[0], read_table(s3, a.bucket, COMPOUND_SAMPLES)[0])
    public = {r["id"]: r for r in read_table(s3, a.bucket, PUBLIC)[0]}
    old = {r["id"]: r for r in read_table(s3, a.bucket, BAGS)[0]}
    fixes = read_corrections(s3, a.bucket, {r["id"] for r in originals}, rules)
    stated = read_collections(s3, a.bucket)
    listed = by_sample(read_table(s3, a.bucket, SCALES)[0])
    chosen = choose(a, originals)
    todo = [r for r in chosen if a.force or not is_current(
        old.get(r["id"], {}), fingerprint(r, fixes.get(r["id"], {}), stated.get(r["source"], {}), listed.get(r["id"], [])))]
    todo.sort(key=lambda r: not r["smiles"])  # samples with a structure first: they are of more use
    counts = {"built": 0, "failed": 0, "current": len(chosen) - len(todo)}
    finished: list[dict] = []
    for sid in sorted(set(old) - {r["id"] for r in originals if r["anonymised"] not in WITHOUT_BAG}):
        print(f"{sid}  has a bag but may not have one any more")

    def merge() -> None:
        if finished:
            merge_table(s3, a.bucket, BAGS, finished, {r["id"] for r in finished}, BAG_COLUMNS)
            print(f"{len(finished)} rows written to {BAGS}", flush=True)
            finished.clear()

    for sid in {r["id"] for r in chosen} & old.keys() & public.keys():
        # what the clean copy says can change without the bag, for example when it is released
        said = {k: public[sid].get(k) or "" for k in PUBLIC_COLUMNS if k != "sharing"}
        if any(value != (old[sid].get(k) or "") for k, value in said.items()):
            finished.append({**old[sid], **said})
    merge()

    check_viewer()
    refused = threading.Event()
    with (Readers(reader_command()) as readers, ThreadPoolExecutor(max(WORKERS, 6 * a.jobs)) as transfers,
          ThreadPoolExecutor(max(1, a.jobs)) as pool):

        def one(row: dict) -> tuple[dict, list[str]]:
            if refused.is_set():
                raise StorageFull
            sid = row["id"]
            with tempfile.TemporaryDirectory(prefix="bag-", dir=a.root) as folder:
                root = Path(folder)
                there = remote_files(s3, a.bucket, f"original/{sid}/")

                def fetch(key: str) -> None:
                    (root / key).parent.mkdir(parents=True, exist_ok=True)
                    s3.download_file(a.bucket, key, str(root / key))

                list(transfers.map(fetch, there))
                made, problems = make_bag(root, row, public.get(sid, {}), fixes.get(sid, {}), stated.get(row["source"], {}),
                                          listed.get(sid, []), readers, rules)
                if refused.is_set():
                    raise StorageFull
                if not problems:
                    try:
                        upload(s3, transfers, a.bucket, root, sid, there)
                    except Exception as error:
                        if is_full(error):
                            refused.set()  # each further bag would end as a mix of old and new files
                        else:
                            with contextlib.suppress(Exception):  # the error itself matters more
                                history.append(s3, a.bucket, sid, [history.event(
                                    "upload broke off, the folder may hold old and new files", f"standardised/{sid}/", error=str(error))])
                        raise
                return made, problems

        jobs = {pool.submit(one, row): row for row in todo}
        try:
            for job in as_completed(jobs):
                if isinstance(error := job.exception(), StorageFull):
                    continue
                if error:
                    row, problems = jobs[job], [f"{type(error).__name__}: {error}"]
                else:
                    row, problems = job.result()
                counts["failed" if problems else "built"] += 1
                report(row, problems)
                if not problems:
                    finished.append(row)
                if len(finished) >= MERGE_EVERY:
                    merge()
        finally:
            pool.shutdown(cancel_futures=True)
            merge()
    print(f"{counts['built']} built, {counts['failed']} failed, {counts['current']} already up to date (bag version {BAG_VERSION})")
    if refused.is_set():
        print("Stopped: the storage is full. Bags that failed may hold old and new files; build them again with --force when there is room.")
    return 1 if counts["failed"] else 0
