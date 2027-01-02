"""Measured spectra of small molecules from Zenodo, from a list of records that a person or Claude has looked at.

zenodo.json names the records and, where the folder names are not enough, how to read them. Everything else comes
from the record itself. An archive is downloaded once, cut into samples, and deleted when the last of them is done.

What a compound number stands for is found by labels.py, from the structure files and documents of the record, and
from the paper if its supporting information was put into papers/<record> in the cache folder. What it cannot
find can be given in structures.csv there (record, label, name, smiles, basis). It names compounds, so it is kept
with the data and not here. A sample whose structure nobody states clearly is kept without a compound.
"""

from __future__ import annotations

import csv
import hashlib
import http.client
import io
import json
import re
import tempfile
import threading
import time
import urllib.error
import urllib.request
import zipfile
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

from app.modules.dataset import labels
from app.modules.dataset.common import JCAMP_EXT, Blocked, UsageError, is_junk
from app.modules.dataset.registry import EVIDENCE_COLUMNS, INDEX_COLUMNS
from app.modules.dataset.sources import Sample, Source, load_source
from app.modules.dataset.sources.zenodo_groups import Group, group, readable
from app.modules.dataset.storage import connect
from app.modules.dataset.tables import merge_table, read_table

API = "https://zenodo.org/api/records/"
RECORDS = Path(__file__).with_name("zenodo.json")
AGENT = {"User-Agent": "nmrkit-dataset-import (https://github.com/NFDI4Chem/nmrkit)"}
SPACING = 0.5  # seconds between requests: Zenodo allows 133 a minute without login
TRIES = 6
CHUNK = 1 << 20
PIECE = 1 << 16  # read at a time from a server, so that little is lost when it breaks off
DOCUMENT = re.compile(r"support|compound|(?:^|[^a-z])e?si(?:[^a-z]|$)|structure|supplement", re.I)
BLOCK = 4 << 20
PART = 48 << 20
CONNECTIONS = 24
AHEAD = 20_000_000_000  # bytes of archives fetched before they are needed
SMALL = 200_000_000  # archives up to this size are downloaded whole
GAP = 4 << 20  # of larger ones only what is needed, and gaps up to this
OPEN_LICENCES = {"cc-zero", "cc0", "cc0-1.0", "cc-by-4.0", "cc-by-sa-4.0", "cc-by-nc-4.0", "mit-license", "mit"}
SHARING = {"-nd": "no derivatives: internal use only", "-sa": "share alike: pass copies on only under the same licence",
           "-nc": "non-commercial use only"}
LOST_COMMA = re.compile(r"(?<=[-(\[])(\d+'?) (?=\d+'?-)")  # 1 3-dioxolane: a comma that a file system did not take
NO_NAME = re.compile(r"(?:\d+ )?(?:additional|complex|compound|figure|references|method|anti|syn|noe)(?: \w)?", re.I)
LETTERS = str.maketrans("0123456789", "abcdefghij")
_lock = threading.Lock()
_downloads = ThreadPoolExecutor(CONNECTIONS)
_next = [0.0]


def request(url: str, start: int = 0, end: int | None = None):
    for attempt in range(TRIES):
        with _lock:
            at = max(time.time(), _next[0])
            _next[0] = at + SPACING
        time.sleep(max(0.0, at - time.time()))
        headers = {**AGENT, "Range": f"bytes={start}-{'' if end is None else end - 1}"} if start or end is not None else AGENT
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120)
        except urllib.error.HTTPError as error:
            if error.code not in {429, 500, 502, 503, 504} or attempt == TRIES - 1:
                raise
            time.sleep(int(error.headers.get("Retry-After") or 0) or 3 * 2 ** attempt)
        except OSError:
            if attempt == TRIES - 1:
                raise
            time.sleep(2 ** attempt)


def get_json(url: str) -> dict:
    with request(url) as answer:
        return json.loads(answer.read())


def fetch_part(url: str, target: Path, start: int, end: int) -> None:
    """Fetch some bytes of a file. Goes on where a connection broke off, and gives up when several in a row bring nothing."""
    failures = 0
    while start < end:
        before = start
        try:
            with request(url, start, end) as answer, open(target, "r+b") as out:
                if answer.status != 206:
                    raise OSError("the server ignores ranges")
                out.seek(start)
                while chunk := answer.read(PIECE):
                    out.write(chunk)
                    start += len(chunk)
            error: Exception | None = None
        except (OSError, http.client.HTTPException) as broken:
            error = broken
        if start == before:
            failures += 1
            if failures == TRIES:  # as an OSError, so that the import goes on with the next record
                raise OSError(f"{target.name} did not arrive complete: {error}") from error
        else:
            failures = 0


def download(url: str, target: Path, size: int, checksum: str, ranges: list[tuple[int, int]] | None = None) -> Path:
    """Fetch a file in parts, several at a time, and compare it with Zenodo's checksum.

    With `ranges` only these bytes are fetched, and the rest of the file stays empty. There is nothing to compare
    then, but zipfile checks each file it reads from an archive.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    with open(part, "wb") as out:
        out.truncate(size)
    pieces = [(at, min(end, at + PART)) for start, end in ranges or [(0, size)] for at in range(start, end, PART)]
    list(_downloads.map(lambda piece: fetch_part(url, part, *piece), pieces))
    if ranges:
        return part.replace(target)
    digest = hashlib.md5()
    with open(part, "rb") as f:
        while chunk := f.read(CHUNK):
            digest.update(chunk)
    if f"md5:{digest.hexdigest()}" != checksum:
        part.unlink()
        raise OSError(f"{target.name} does not have the checksum that its repository states")
    return part.replace(target)


def ranges_of(z: zipfile.ZipFile, size: int, wanted: list[zipfile.ZipInfo]) -> list[tuple[int, int]]:
    """Where in an archive some of its files are, with its list of contents. Short gaps are included."""
    starts = sorted([i.header_offset for i in z.infolist()] + [z.start_dir])
    after = dict(zip(starts, starts[1:]))
    ranges: list[tuple[int, int]] = []
    for start, end in sorted((i.header_offset, after[i.header_offset]) for i in wanted) + [(z.start_dir, size)]:
        if ranges and start - ranges[-1][1] <= GAP:
            ranges[-1] = ranges[-1][0], end
        else:
            ranges.append((start, end))
    return ranges


def walk(z: zipfile.ZipFile, folder: str = "") -> Iterator[tuple[str, zipfile.ZipInfo, bytes]]:
    """Every file of an archive and of the zip files in it."""
    for info in z.infolist():
        name = folder + readable(info.filename)
        if info.is_dir() or any(is_junk(part) for part in PurePosixPath(name).parts):
            continue
        data = z.read(info)
        if name.lower().endswith(".zip") and zipfile.is_zipfile(io.BytesIO(data)):
            with zipfile.ZipFile(io.BytesIO(data)) as inner:
                yield from walk(inner, name[:-4] + "/")
        else:
            yield name, info, data


class RemoteFile(io.RawIOBase):
    """A file on Zenodo whose list of contents zipfile can read without downloading it."""

    def __init__(self, url: str, size: int) -> None:
        self.url, self.size, self.at = url, size, 0
        self.blocks: dict[int, bytes] = {}

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.at

    def seek(self, offset: int, whence: int = 0) -> int:
        self.at = offset + (0, self.at, self.size)[whence]
        return self.at

    def readinto(self, buffer) -> int:
        if self.at >= self.size:
            return 0
        n = self.at // BLOCK
        if n not in self.blocks:
            if len(self.blocks) > 8:
                self.blocks.pop(next(iter(self.blocks)))
            with request(self.url, n * BLOCK, min(self.size, (n + 1) * BLOCK)) as answer:
                self.blocks[n] = answer.read()
        piece = self.blocks[n][self.at % BLOCK:][:len(buffer)]
        buffer[:len(piece)] = piece
        self.at += len(piece)
        return len(piece)


def is_nmr_jcamp(head: bytes) -> bool:
    kind = re.search(rb"^##\s*DATA\s*TYPE\s*=([^\r\n]*)", head, re.M | re.I)
    return bool(kind and b"NMR" in kind[1].upper())


class Zenodo(Source):
    name = "zenodo"
    listed = RECORDS

    def __init__(self, cache: Path | None = None) -> None:
        super().__init__(cache)
        if cache is None:
            raise UsageError(f"{self.name} needs --cache DIR for its archives and structures.csv")
        self.records: dict[str, dict] = json.loads(self.listed.read_text(encoding="utf-8"))["records"]
        self.parts: dict[str, list[tuple[str, Group]]] = {}
        self.archives: dict[str, zipfile.ZipFile] = {}
        self.locks: dict[str, threading.Lock] = {}
        self.structures: dict[tuple[str, str], dict] = {}
        table = cache / "structures.csv"
        if table.is_file():
            with open(table, newline="", encoding="utf-8-sig") as f:
                self.structures = {(r["record"], r["label"]): r for r in csv.DictReader(f)}

    def record(self, rid: str) -> dict:
        path = self.cache / "records" / f"{rid}.json"
        if not path.is_file():
            record = self.look_up(rid)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(record), encoding="utf-8")
        return json.loads(path.read_text(encoding="utf-8"))

    def look_up(self, rid: str) -> dict:
        """What Zenodo says about a record. Another repository has to give the same fields."""
        return get_json(API + rid)

    def groups(self, rid: str, file: dict, known: set[str]) -> tuple[str, dict[str, Group]]:
        """The samples in an archive. It is downloaded only if some are new, and a large one only in part."""
        key = f"{rid}/{file['key']}"
        local = self.cache / "archives" / rid / hashlib.sha256(file["key"].encode()).hexdigest()[:16]
        url = file["links"]["self"]
        source = local if local.is_file() else io.BufferedReader(RemoteFile(url, file["size"]), CHUNK)
        try:
            z = zipfile.ZipFile(source)
        except zipfile.BadZipFile:
            print(f"{self.name}: {rid}: {file['key']} is not a readable zip file", flush=True)
            return key, {}
        members = {readable(i.filename): i for i in z.infolist() if not i.is_dir()}
        nested = self.records[rid].get("nested")  # what is in it shows only after the download
        found = {} if nested else group(list(members), self.records[rid], file["key"][:-4])
        if not nested and all(f"{rid}/{label}" in known for label in found):
            z.close()
            return key, found
        if source is not local:
            parts = tuple({f"{e}/" for g in found.values() for e in g.experiments})
            single = {name for g in found.values() for name in (*g.experiments, *g.files)}
            wanted = [i for name, i in members.items() if name in single or name.startswith(parts) or wanted_document(name, i.file_size)]
            ranges = None if nested or file["size"] < SMALL else ranges_of(z, file["size"], wanted)
            z.close()
            z = zipfile.ZipFile(download(url, local, file["size"], file["checksum"], ranges))
        if self.records[rid].get("nested"):
            z, found = self.unpacked(rid, file, z, local)
        self.archives[key], self.locks[key] = z, threading.Lock()
        return key, found

    def unpacked(self, rid: str, file: dict, z: zipfile.ZipFile, local: Path) -> tuple[zipfile.ZipFile, dict[str, Group]]:
        """The same archive with the zip files in it turned into folders."""
        flat = local.with_name(local.name + ".flat")
        with z, zipfile.ZipFile(flat, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as out:
            for name, info, data in walk(z):
                out.writestr(zipfile.ZipInfo(name, info.date_time), data, zipfile.ZIP_DEFLATED)
        flat.replace(local)
        z = zipfile.ZipFile(local)
        return z, group(z.namelist(), self.records[rid], file["key"][:-4])

    def close(self, key: str) -> None:
        z = self.archives.pop(key)
        z.close()
        Path(z.filename).unlink()

    def read_record(self, rid: str, known: set[str]) -> list[Sample]:
        record = self.record(rid)
        archives = [f for f in record["files"] if f["key"].lower().endswith(".zip")]
        with ThreadPoolExecutor(6) as pool:
            read = list(pool.map(lambda f: self.groups(rid, f, known), archives))
        found: dict[str, list[tuple[str, Group]]] = {}
        for key, groups in read:
            for label, g in groups.items():
                found.setdefault(label, []).append((key, g))
        if all(f"{rid}/{label}" in known for label in found):
            return [Sample(f"{rid}/{label}", version=record.get("modified") or "") for label in found]
        for key, groups in read:
            if groups and key not in self.archives:  # its samples are known, but another archive has more of one that is new
                self.groups(rid, next(f for f in archives if key == f"{rid}/{f['key']}"), set())
        titles = {label: title_of(label, parts) for label, parts in found.items()}
        matches = self.match(record, titles, found) if found else {}
        samples = []
        for label, parts in found.items():
            sample = describe(record, label, titles[label], parts, matches.get(titles[label]), self.structures.get((rid, label)))
            self.parts[sample.path] = parts
            samples.append(sample)
        for sample in samples:
            if sample.path in known:
                self.done(sample.path)
        return samples

    def match(self, record: dict, titles: dict[str, str], found: dict[str, list]) -> dict[str, labels.Match]:
        """What the structure files and documents of a record say about its samples."""
        rid = str(record["id"])
        with tempfile.TemporaryDirectory(dir=self.cache) as folder:
            home = Path(folder)
            for file in record["files"]:
                if wanted_document(file["key"], file["size"]):
                    download(file["links"]["self"], home / "record" / safe(file["key"]), file["size"], file["checksum"])
            for n, (key, z) in enumerate((k, z) for k, z in list(self.archives.items()) if k.startswith(f"{rid}/")):
                for info in z.infolist():
                    name = readable(info.filename)
                    if not info.is_dir() and wanted_document(name, info.file_size):
                        # a letter code, because a folder called 7 would be taken for compound 7
                        target = home / f"archive-{str(n).translate(LETTERS)}" / safe(name)
                        target.parent.mkdir(parents=True, exist_ok=True)
                        with self.locks[key]:
                            target.write_bytes(z.read(info))
            files = [p.relative_to(home) for p in sorted(home.rglob("*")) if p.is_file()]
            papers = sorted((self.cache / "papers" / rid).glob("*.pdf"))
            folders = {titles[label]: [e for _, g in parts for e in g.experiments] for label, parts in found.items()}
            whole = {title: LOST_COMMA.sub(r"\1,", title) for title in titles.values()}
            matches = labels.match_paper(record["doi"], [*(home / p for p in files if p.suffix.lower() == ".pdf"), *papers],
                                         [home / p for p in files if p.suffix.lower() != ".pdf"], list(dict.fromkeys(whole.values())),
                                         folders={whole[title]: experiments for title, experiments in folders.items()}, home=home)
            return {title: matches[name] for title, name in whole.items() if name in matches}

    def samples(self, known: set[str] = frozenset()) -> Iterator[Sample]:
        finished = self.cache / "finished.txt"  # records whose samples were all in the bucket when last read
        skip = set(finished.read_text().split()) if finished.is_file() else set()
        pool = ThreadPoolExecutor(4)  # the next records are fetched while these are worked on
        try:
            records = pool.map(self.record, [r for r in self.records if r not in skip])
            todo = sorted((sum(f["size"] for f in r["files"]), str(r["id"])) for r in records)
            ahead: list = []
            while todo or ahead:
                while todo and len(ahead) < 6 and (not ahead or sum(n for n, _, _ in ahead) + todo[0][0] < AHEAD):
                    size, rid = todo.pop(0)
                    ahead.append((size, rid, pool.submit(self.read_record, rid, known)))
                _, rid, job = ahead.pop(0)
                try:
                    samples = job.result()
                except (OSError, zipfile.BadZipFile) as error:
                    print(f"{self.name}: record {rid} could not be read: {error}", flush=True)
                    continue
                if all(s.path in known for s in samples):
                    with open(finished, "a") as f:
                        f.write(rid + "\n")
                yield from samples
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    def done(self, path: str) -> None:
        """Forget a sample, and an archive with its last one."""
        with _lock:
            keys = [key for key, _ in self.parts.pop(path)]
            unused = [k for k in dict.fromkeys(keys) if not any(k == other for parts in self.parts.values() for other, _ in parts)]
            unused = [k for k in unused if k in self.archives]
        for key in unused:
            self.close(key)

    def fetch(self, sample: Sample, folder: Path) -> None:
        """One zip with the sample's part of each archive, every file as it was."""
        written = 0
        try:
            for n, (key, g) in enumerate(self.parts[sample.path], 1):
                z = self.archives[key]
                members = {readable(i.filename): i for i in z.infolist() if not i.is_dir()}
                inside = tuple(e + "/" for e in g.experiments)
                cut = len(g.folder.rpartition("/")[0]) + 1 if "/" in g.folder else 0
                if cut and not all(name.startswith(g.folder) for name in g.experiments):
                    cut = 0
                with zipfile.ZipFile(folder / f"{sample.path.split('/')[0]}-{n}.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=1) as out:
                    for name, info in members.items():
                        if not (name.startswith(inside) or name in g.experiments or name in g.files):
                            continue
                        with self.locks[key]:
                            data = z.read(info)
                        if PurePosixPath(name).suffix.lower() in JCAMP_EXT and not is_nmr_jcamp(data[:20000]):
                            continue
                        shown = name[cut:] if name.startswith(g.folder) else name
                        out.writestr(zipfile.ZipInfo(shown, info.date_time), data, zipfile.ZIP_DEFLATED)
                        written += name not in g.files
            if not written:
                raise Blocked("no measured NMR data in it")
        finally:
            self.done(sample.path)


NO_STRUCTURE = "no structure stated clearly"
STRUCTURE = ("smiles", "inchi", "inchikey", "formula")
ORIGINAL, EVIDENCE = "original/index.csv", "original/evidence.csv"


def wanted_document(name: str, size: int) -> bool:
    """Structure files, and documents that may list the compounds, but not the many PDF files with one spectrum."""
    path = PurePosixPath(name)
    if any(is_junk(part) for part in path.parts):
        return False
    if path.suffix.lower() == ".pdf":
        return bool(DOCUMENT.search(path.stem)) and size < 100_000_000
    return path.suffix.lower() in labels.STRUCTURE_FILES and 0 < size < 20_000_000


def safe(name: str) -> str:
    """A path from an archive that cannot lead out of its folder."""
    return "/".join(p[:120] for p in name.replace("\\", "/").split("/") if p not in {"", ".", ".."})


def title_of(label: str, parts: list[tuple[str, Group]]) -> str:
    """The most telling folder name of a sample. A title without the label's number belongs to something else."""
    return next((g.title for _, g in parts if g.title and label.lower() in g.title.lower()), label)


def describe(record: dict, label: str, title: str, parts: list[tuple[str, Group]], match: labels.Match | None, given: dict | None) -> Sample:
    about = record["metadata"]
    licence = (about.get("license") or {}).get("id") or ""
    found = labels.read_label(title)
    name = (given or {}).get("name") or name_in(match) or found.name
    if NO_NAME.fullmatch(name):
        name = ""
    names = [title, label, name, found.name, *(g.label for _, g in parts), *(g.title for _, g in parts)]
    sample = Sample(
        path=f"{record['id']}/{label}", title=title, name=name,
        licence=licence, doi=record["doi"], version=record.get("modified") or "",
        credit="; ".join(c["name"] for c in about.get("creators", [])),
        clues=";".join(dict.fromkeys(n.replace(";", " ").strip() for n in names if n)),
        sharing="; ".join(text for mark, text in SHARING.items() if mark in licence))
    if paper := paper_of(about):
        sample.credit += f" (paper: {paper})"
    if not licence:
        sample.hold = "no clear licence"
    elif licence not in OPEN_LICENCES and "-nd" not in licence:
        sample.hold = f"licence does not clearly allow changed copies: {licence}"
    for column, value in structure_of(record, label, match, given).items():
        setattr(sample, column, value)
    return sample


def paper_of(about: dict) -> str:
    """The DOI of the article or preprint about a record. Its other DOIs can be data sets, on Zenodo or nmrXiv."""
    dois = [re.sub(r"^https?://\S*?(?=10\.\d{4,}/)|\s+", "", r["identifier"]) for r in about.get("related_identifiers", [])]
    return next((d for d in dois if d.startswith("10.") and not d.startswith(("10.5281/", "10.57992/"))), "")


def name_in(match: labels.Match | None) -> str:
    """The name that documents give a compound, if they give its structure too: otherwise it can be any text beside the number."""
    return match.name if match and match.inchikey else ""


def structure_of(record: dict, label: str, match: labels.Match | None, given: dict | None) -> dict[str, str]:
    """The structure of a sample if one is certain, and in `review` where it comes from or that there is none."""
    if given and given.get("smiles"):
        from rdkit import Chem

        structure = labels.facts(Chem.MolFromSmiles(given["smiles"]), smallest=1)
        if structure is None:
            raise UsageError(f"structures.csv: the SMILES of {record['id']} {label} does not stand for a compound")
        return {**structure, "review": f"structure from {given['basis']}"}
    review = [match.review] if match else []
    if match and match.inchikey:
        return {**{k: getattr(match, k) for k in STRUCTURE}, "review": "; ".join(filter(None, [f"structure from {match.evidence}", *review]))}
    return {"review": "; ".join(filter(None, [NO_STRUCTURE, *review]))}


def fill_in(a, rules, s3=None) -> int:
    """Look again for the structures of samples that were imported without one.

    Uses structures.csv and the papers in the cache folder, which may have been added since. The spectra are not
    touched, and a structure that a sample already has is never changed.
    """
    s3 = s3 or connect()
    source = load_source(a.source, a.cache)
    if not isinstance(source, Zenodo):
        raise UsageError(f"{a.source} does not take its structures from here")
    rows: dict[str, list[dict]] = {}
    for row in read_table(s3, a.bucket, ORIGINAL)[0]:
        if row["source"] == source.name and not row["inchikey"]:
            rows.setdefault(row["source_path"].partition("/")[0], []).append(row)
    changed, names = [], {}
    for rid, samples in rows.items():
        record = source.record(rid)
        matches = source.match(record, {r["id"]: r["original_name"] for r in samples}, {})
        found = 0
        for row in samples:
            label = row["source_path"].partition("/")[2]
            given, match = source.structures.get((rid, label)), matches.get(row["original_name"])
            facts = structure_of(record, label, match, given)
            if "inchikey" in facts:
                found += 1
                names[row["id"]] = (given or {}).get("name") or name_in(match) or row["compound_name"]
                changed.append({**row, **facts, "compound_name": names[row["id"]]})
        print(f"{rid}  {found} of {len(samples)} found", flush=True)
    if a.dry_run or not changed:
        for row in changed:
            print("\t".join(row[k] for k in ("source_path", "original_name", "compound_name", "smiles", "review")))
        return 0
    ids = set(names)
    evidence = [r for r in read_table(s3, a.bucket, EVIDENCE)[0] if r["id"] in ids]
    evidence += [dict(zip(EVIDENCE_COLUMNS, [r["id"], "name", names[r["id"]], "", "1", r["review"].partition("; ")[0]])) for r in changed]
    merge_table(s3, a.bucket, EVIDENCE, evidence, ids, EVIDENCE_COLUMNS)
    merge_table(s3, a.bucket, ORIGINAL, changed, ids, INDEX_COLUMNS)
    print(f"{len(ids)} samples have a structure now")
    return 0
