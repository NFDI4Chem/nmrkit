"""Collect the peaks of all samples in a dataset bucket, and keep them there.

They come from the standardised bag where it has good ones, and are picked from the anonymised copy otherwise.
Picking takes most of the time of a quick check, so its result is stored and used again until the
sample or the way of picking changes. Peaks can narrow down the compound, so they are not kept in anonymised/.
"""

from __future__ import annotations

import json
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Semaphore

from app.modules.dataset.storage import WORKERS, remote_files
from app.modules.quickcheck.bag_peaks import READER_VERSION, bag_peaks, is_usable
from app.modules.quickcheck.peaks import PICKER_VERSION, pick_peaks, wanted_folders

PEAKS = "quickcheck/peaks/"


def read_json(s3, bucket: str, key: str) -> dict:
    try:
        return json.loads(s3.get_object(Bucket=bucket, Key=key)["Body"].read())
    except s3.exceptions.NoSuchKey:
        return {}


def write_json(s3, bucket: str, key: str, value: dict) -> None:
    s3.put_object(Bucket=bucket, Key=key, ContentType="application/json",
                  Body=json.dumps(value, ensure_ascii=False, indent=1).encode())


def sample_peaks(s3, bucket: str, sid: str, checksum: str, command: list[str], root: Path) -> dict:
    """Download the 1D spectra of a sample and pick their peaks."""
    prefix = f"anonymised/{sid}/"
    names = [key[len(prefix):] for key in remote_files(s3, bucket, prefix)]

    def read(name: str) -> str:
        return s3.get_object(Bucket=bucket, Key=prefix + name)["Body"].read().decode("utf-8", "replace")

    result = {"spectra": [], "problems": []}
    if wanted := wanted_folders(names, read):
        with tempfile.TemporaryDirectory(prefix="peaks-", dir=root) as folder:
            for name in wanted:
                path = Path(folder) / sid / name
                path.parent.mkdir(parents=True, exist_ok=True)
                s3.download_file(bucket, prefix + name, str(path))
            result = pick_peaks(Path(folder) / sid, command)
    return {"sample_id": sid, "anonymised_sha256": checksum, "picker_version": PICKER_VERSION,
            "picked_with": "nmr-cli parse-spectra -p -d", **result}


def all_peaks(s3, bucket: str, samples: dict[str, str], command: list[str], root: Path, jobs: int, force: bool = False,
              bags: dict[str, dict] | None = None):
    """The peaks of each sample. `samples` maps sample ids to the checksums of their anonymised copies,
    `bags` to the rows of standardised/index.csv.

    Yields (id, peaks). A sample whose files cannot be read is yielded with an error and tried again next time.
    """
    root.mkdir(parents=True, exist_ok=True)
    picking = Semaphore(max(1, jobs))

    def one(sid: str) -> dict:
        key = f"{PEAKS}{sid}.json"
        kept = {} if force else read_json(s3, bucket, key)
        bag = (bags or {}).get(sid) or {}
        if is_usable(bag):
            if (kept.get("manifest_sha256"), kept.get("reader_version")) == (bag["manifest_sha256"], READER_VERSION):
                return kept
            if fresh := bag_peaks(s3, bucket, bag):
                write_json(s3, bucket, key, fresh)
                return fresh
        if (kept.get("anonymised_sha256"), kept.get("picker_version")) == (samples[sid], PICKER_VERSION):
            return kept
        with picking:
            fresh = sample_peaks(s3, bucket, sid, samples[sid], command, root)
        if not any(p.startswith("nmr-cli") for p in fresh["problems"]):  # those are tried again next time
            write_json(s3, bucket, key, fresh)
        return fresh

    pool = ThreadPoolExecutor(WORKERS)
    try:
        tasks = {pool.submit(one, sid): sid for sid in samples}
        for task in as_completed(tasks):
            error = task.exception()
            if error and not isinstance(error, Exception):
                raise error
            yield tasks[task], {"spectra": [], "problems": [f"{type(error).__name__}: {error}"]} if error else task.result()
    finally:
        pool.shutdown(cancel_futures=True)
