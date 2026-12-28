"""Authors' assignments from MestReNova documents, as `dataset mnova` stores them in the bucket."""

from __future__ import annotations

import csv
import gzip
import io
import json
from collections import defaultdict
from collections.abc import Iterable, Iterator

from app.modules.dataset.storage import remote_files
from app.modules.hose.assignments import LIMITS, Assigned, place, read_block

FOLDER = "mnova/"
KIND = "MestReNova document"
FILES = ("assignments.csv.gz", "structures.csv", "documents.csv", "documents.jsonl.gz")
WIDEST = {"13C": 1.0, "1H": 0.4}  # ppm; a wider one was joined from several peaks


def rows(data: bytes) -> list[dict]:
    text = gzip.decompress(data) if data[:2] == b"\x1f\x8b" else data
    return list(csv.DictReader(io.StringIO(text.decode("utf-8-sig"))))


def read(assignments: Iterable[dict], structures: Iterable[dict], documents: Iterable[dict], stored: Iterable[str]) -> Iterator[tuple[str, str, Assigned]]:
    """(sample id, document, assigned spectrum). `stored` are the lines of documents.jsonl.gz, which hold the drawings.

    Left out are molecules that are not the sample's compound, and documents that MestReNova assigned by itself.
    """
    def document(row: dict) -> tuple[str, str, str]:
        return row["sample_id"], row["file"], row["member"]

    fits = {(*document(r), r["molecule"]) for r in structures if r["agrees"] == "yes"}
    by_program = {document(r) for r in documents if r["automatic_assignments"]}
    wanted: dict[tuple, dict[tuple, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for r in assignments:
        if (*document(r), r["molecule"]) in fits and document(r) not in by_program and r["nucleus"] in LIMITS \
                and float(r["high"] or r["shift"]) - float(r["low"] or r["shift"]) <= WIDEST[r["nucleus"]]:
            wanted[document(r)][r["molecule"], r["solvent"]].append(r)
    seen = set()
    for line in stored if wanted else ():
        found = json.loads(line)
        key = document(found)
        for (molecule, solvent), signals in wanted.get(key, {}).items():
            mol = read_block(found["document"]["molecules"][int(molecule) - 1]["molfile"])
            shifts = [place(mol, int(r["atom"]) - 1, r["hydrogen"] != "0", float(r["shift"])) for r in signals] if mol else []
            same = (key[0], tuple(shifts))  # some samples hold a document twice
            if any(shifts) and same not in seen:
                seen.add(same)
                yield key[0], "/".join(filter(None, key[1:])), Assigned(mol, solvent, KIND, [s for s in shifts if s])


def from_bucket(s3, bucket: str) -> list[tuple[str, str, Assigned]]:
    """Nothing if `dataset mnova` was not run."""
    if not {FOLDER + name for name in FILES} <= set(remote_files(s3, bucket, FOLDER)):
        return []
    *tables, stored = (s3.get_object(Bucket=bucket, Key=FOLDER + name)["Body"].read() for name in FILES)
    with gzip.open(io.BytesIO(stored), "rt", encoding="utf-8") as lines:
        return list(read(*map(rows, tables), lines))
