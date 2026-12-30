"""Where the assigned shifts come from: files in the originals of the dataset, and nmrshiftdb2."""

from __future__ import annotations

import hashlib
import io
import json
import re
import zipfile
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from app.modules.dataset.storage import remote_files
from app.modules.hose import bmrb
from app.modules.hose.assignments import Assigned, nmrshiftdb2_entry, read_sdf, records

NMRSHIFTDB2 = "nmrshiftdb2withsignals.sd"
CANDIDATE = re.compile(r"nmredata|\.sdf?$", re.I)
ZIPPED = ("nmrxiv", "bmrb")  # sources with such files inside the sample's archive
MAX_BYTES = 20_000_000
READERS = 32


class Remote(io.RawIOBase):
    """An object in the bucket as a file, so that single members of an archive can be read without the rest."""

    def __init__(self, s3, bucket: str, key: str, size: int) -> None:
        self.s3, self.bucket, self.key, self.size, self.place = s3, bucket, key, size, 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.place

    def seek(self, offset: int, whence: int = 0) -> int:
        self.place = (0, self.place, self.size)[whence] + offset
        return self.place

    def readinto(self, buffer) -> int:
        if self.place >= self.size:
            return 0
        last = min(self.size, self.place + len(buffer)) - 1
        data = self.s3.get_object(Bucket=self.bucket, Key=self.key, Range=f"bytes={self.place}-{last}")["Body"].read()
        buffer[:len(data)] = data
        self.place += len(data)
        return len(data)


def candidates(s3, bucket: str, row: dict) -> dict[str, str]:
    """The files of a sample that may hold assignments: name to text."""
    prefix = f"original/{row['id']}/files/"
    found = {}
    for key, (size, _) in remote_files(s3, bucket, prefix).items():
        name = key[len(prefix):]
        if row["source"] in ZIPPED and name.lower().endswith(".zip"):
            with zipfile.ZipFile(io.BufferedReader(Remote(s3, bucket, key, size), 1 << 18)) as z:
                if row["source"] == "bmrb":
                    found |= bmrb.entry_files(z)
                    continue
                for member in z.infolist():
                    if CANDIDATE.search(member.filename) and member.file_size < MAX_BYTES and not member.is_dir():
                        found[f"{name}/{member.filename}"] = z.read(member).decode("utf-8", "replace")
        elif CANDIDATE.search(name) and size < MAX_BYTES:
            found[name] = s3.get_object(Bucket=bucket, Key=key)["Body"].read().decode("utf-8", "replace")
    return {n: t for n, t in found.items() if "NMREDATA_ASSIGNMENT" in t or "CHEMICAL_SHIFTS." in t or bmrb.SHIFTS in t}


def by_people(s3, bucket: str, rows: list[dict], root: Path) -> Iterator[tuple[str, str, Assigned]]:
    """(sample id, file, assigned spectrum). The files are kept below `root`, so that a second run is quick."""
    folder = root / "assigned"
    folder.mkdir(parents=True, exist_ok=True)

    def one(row: dict) -> dict[str, str]:
        kept = folder / f"{row['id']}-{hashlib.sha256(row['content_sha256'].encode()).hexdigest()[:12]}.json"
        if kept.exists():
            return json.loads(kept.read_text(encoding="utf-8"))
        files = candidates(s3, bucket, row)
        part = kept.with_suffix(".part")
        part.write_text(json.dumps(files), encoding="utf-8")
        part.replace(kept)
        return files

    with ThreadPoolExecutor(READERS) as pool:
        for row, files in zip(rows, pool.map(one, rows)):
            seen = set()
            for name, text in sorted(files.items()):
                if text not in seen:  # some samples hold the same file twice
                    seen.add(text)
                    for spectrum in bmrb.read_entry(text) if bmrb.SHIFTS in text else read_sdf(text):
                        yield row["id"], name, spectrum


def nmrshiftdb2_file() -> Path:
    import pystow

    from app.modules.quickcheck.predictor import SOURCE

    return pystow.ensure("nmrshiftdb2", url=SOURCE.format(NMRSHIFTDB2), name=NMRSHIFTDB2)


def nmrshiftdb2(path: Path) -> Iterator[tuple[str, list[Assigned]]]:
    """(entry number, its assigned spectra)."""
    lines: list[str] = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            lines.append(line)
            if line.startswith("$$$$"):
                for block, data in records("".join(lines)):
                    if spectra := nmrshiftdb2_entry(block, data):
                        yield data.get("nmrshiftdb2 ID", ""), spectra
                lines = []
