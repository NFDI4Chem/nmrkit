"""Measured spectra of NP-MRD, the Natural Products Magnetic Resonance Database, from its bulk downloads.

NP-MRD offers a few large archives, each with the spectra of many compounds. They are downloaded once into the
cache folder and read from there. Its simulated and predicted spectra are in other archives, which are not used.

A sample is what NP-MRD lists under one compound, in one solvent and from one of the two collections (deposited, or
taken over from other databases). NP-MRD has no record of physical samples. A spectrum that is listed under several
compounds makes a sample of its own that names all of them, because only one of the labels can be right.
"""

from __future__ import annotations

import collections
import dataclasses
import hashlib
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
from pathlib import Path

from app.modules.dataset.common import JCAMP_EXT, UsageError, norm
from app.modules.dataset.sources import Sample, Source

SITE = "https://np-mrd.org/system/downloads/current/"
OLDER = "https://moldb.np-mrd.org/downloads/exports/hmdb/fid_files/"
RANGES = [f"NP{n * 50000 + 1:07d}_NP{(n + 1) * 50000:07d}" for n in range(7)]
ARCHIVES = [("deposited", f"{SITE}experimental_spectra.zip"), ("backfilled", f"{SITE}jcamp.zip"),
            *(("backfilled", f"{OLDER}NP-MRD_fid_files_{r}.zip") for r in RANGES)]
METADATA = [f"{SITE}npmrd_natural_products_{r}_json.zip" for r in RANGES]
PAGE = "https://np-mrd.org/natural_products/"
LICENCE = "Creative Commons Attribution-NonCommercial 4.0 International License"
CREDIT = "NP-MRD, Natural Products Magnetic Resonance Database, np-mrd.org"
SHARING = "non-commercial use only, with credit to NP-MRD"
DOI = "10.1093/nar/gkab1052"
FIELDS = ("name", "cas_registry_number", "smiles", "inchi", "inchikey", "chemical_formula", "iupac_name",
          "traditional_iupac", "synonyms")
ACCESSION = re.compile(r"(?:^|/)(NP\d{7})_[^/]*$")
SOLVENT = re.compile(rb"^##\$?(?:\.SOLVENT ?NAME|SOLVENT)= *<?([^>\r\n]*)|^solvent .*\r?\n\d+ \"([^\"\n]*)\"", re.M)
# Only the spellings NP-MRD uses. The sample's address contains the solvent, so a change here gives new addresses.
SAME_SOLVENT = {"cdcl3": "CDCl3", "chloroformd": "CDCl3", "chloroform": "CDCl3", "dmso": "DMSO", "dmsod6": "DMSO",
                "meod": "MeOD", "methanold4": "MeOD", "cd3od": "MeOD", "methanol": "MeOD", "d2o": "D2O",
                "deuteriumoxide": "D2O", "pyr": "pyridine", "pyridined5": "pyridine", "c5d5n": "pyridine",
                "acetoned6": "acetone", "cd3cn": "CD3CN", "acetonitriled3": "CD3CN", "c6d6": "C6D6", "benzened6": "C6D6",
                "h2od2omet": "H2O+D2O", "aceton": "acetone",
                "methanold3": "MeOD", "cd3odspe": "MeOD", "meodhigherlockpower": "MeOD", "meodhighlock": "MeOD"}
RAW = {"fid", "ser"}
HEAD = 300_000  # bytes of a parameter or JCAMP file that are searched for the solvent
ENTRIES_VERSION = 1  # raise it when read_entry changes
CHUNK = 1 << 20
WRAP = 1 << 32
TRIES = 5
AGENT = {"User-Agent": "nmrkit-dataset-import (https://github.com/NFDI4Chem/nmrkit)"}  # the site refuses Python's default
PAUSE = 2  # seconds between two requests for a page, as the site's robots.txt asks


@dataclasses.dataclass
class Entry:
    """One file of an archive: a zip with one experiment, or a JCAMP file."""

    archive: str
    collection: str
    name: str
    accession: str
    crc: int
    signals: list[str]  # size and checksum of every signal file in it
    solvent: str  # as written in the file


def download(url: str, target: Path) -> Path:
    """Fetch a file unless it is there already. The server cannot resume, so a broken transfer starts again."""
    if target.is_file():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    for attempt in range(TRIES):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=AGENT), timeout=120) as answer, open(part, "wb") as out:
                expected = int(answer.headers.get("Content-Length") or 0)
                while chunk := answer.read(CHUNK):
                    out.write(chunk)
            if expected and part.stat().st_size != expected:
                raise OSError(f"{target.name} did not arrive completely")
            part.replace(target)
            return target
        except OSError:
            if attempt == TRIES - 1:
                raise
            time.sleep(2 ** (attempt + 1))
    return target


def open_archive(path: Path) -> zipfile.ZipFile:
    """Open an archive, also one larger than 4 GB that was written without zip64.

    Such a file stores the positions of its members modulo 4 GB. They are in ascending order, so every step
    back means another 4 GB. Each member's checksum is compared when it is read, so a wrong guess cannot pass.
    """
    z = zipfile.ZipFile(path)
    members = z.infolist()
    first = members[0].header_offset if members else 0  # zipfile takes the missing part for data put before the archive
    if first == 0:
        return z
    added, before = 0, 0
    for i in members:
        offset = i.header_offset - first + added
        if offset < before:
            added += WRAP
            offset += WRAP
        i.header_offset = before = offset
        if hasattr(i, "_end_offset"):
            i._end_offset = None  # computed by zipfile from the wrong positions
    return z


def solvent_of(head: bytes) -> str:
    m = SOLVENT.search(head)
    return ((m[1] or m[2] or b"") if m else b"").decode("latin-1").strip()


def compounds(path: Path) -> dict[str, dict]:
    """Accession to the fields used here. The archives are large, so the extract is kept beside them."""
    extract = path.with_suffix(".extract.json")
    if not extract.is_file():
        with zipfile.ZipFile(path) as z:
            data = json.loads(z.read(z.namelist()[0]))
        while isinstance(data, dict):  # {"np_mrd": {"natural_product": [...]}} or one level less
            data = next(iter(data.values()))
        part = extract.with_name(extract.name + ".part")
        part.write_text(json.dumps({c["accession"]: {k: c.get(k) for k in FIELDS} for c in data}), encoding="utf-8")
        part.replace(extract)
    return json.loads(extract.read_text(encoding="utf-8"))


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *_):
        return None


def current_accession(accession: str) -> str:
    """The entry that a withdrawn one was merged into, which is where its page leads; empty if there is none."""
    try:
        with urllib.request.build_opener(NoRedirect).open(urllib.request.Request(PAGE + accession, headers=AGENT), timeout=60):
            return ""
    except urllib.error.HTTPError as answer:
        if answer.code not in {301, 302, 303, 307, 308, 404, 410}:
            raise
        found = re.search(r"/(NP\d{7})$", answer.headers.get("Location") or "")
        return found[1] if found else ""


def words(value) -> list[str]:
    """All texts in a field, however the export nests them."""
    if isinstance(value, dict):
        value = list(value.values())
    if isinstance(value, list):
        return [w for v in value for w in words(v)]
    return [str(value).strip()] if value else []


def read_entry(z: zipfile.ZipFile, info: zipfile.ZipInfo) -> dict | None:
    """What an archive member holds; None if there is no measured signal in it."""
    accession = ACCESSION.search(info.filename)
    if not accession:
        return None
    signals, solvent = [], ""
    if Path(info.filename).suffix.lower() in JCAMP_EXT:
        with z.open(info) as f:
            solvent = solvent_of(f.read(HEAD))
        signals = [f"{info.file_size}:{info.CRC}"]
    else:
        try:
            inner = zipfile.ZipFile(io.BytesIO(z.read(info)))
        except zipfile.BadZipFile:
            return None
        for i in inner.infolist():
            base = i.filename.rsplit("/", 1)[-1].lower()
            jcamp = Path(base).suffix in JCAMP_EXT
            if i.file_size and (base in RAW or jcamp or base.endswith(".jdf")):
                signals.append(f"{i.file_size}:{i.CRC}")
            if not solvent and (jcamp or base in {"acqus", "procpar"}):
                with inner.open(i) as f:
                    solvent = solvent_of(f.read(HEAD))
    if not signals:
        return None
    return {"name": info.filename, "accession": accession[1], "crc": info.CRC, "signals": signals, "solvent": solvent}


def group(entries: list[Entry]) -> dict[tuple, list[Entry]]:
    """(accessions, collection, solvent) to the entries of that sample."""
    owners = collections.defaultdict(set)
    solvents = collections.defaultdict(set)
    for e in entries:
        for signal in e.signals:
            owners[signal].add(e.accession)
    for e in entries:
        e.solvent = SAME_SOLVENT.get(norm(e.solvent), norm(e.solvent))
    shared = [tuple(sorted(set().union(*(owners[s] for s in e.signals)))) for e in entries]
    for e, names in zip(entries, shared):
        if e.solvent:
            solvents[names, e.collection].add(e.solvent)
    samples = collections.defaultdict(list)
    for e, names in zip(entries, shared):
        others = solvents[names, e.collection]
        # an unstated solvent is taken to be the one of the other spectra, if there is only one
        solvent = e.solvent or (next(iter(others)) if len(others) == 1 else "")
        samples[names, e.collection, solvent].append(e)
    return dict(sorted(samples.items()))


class NpMrd(Source):
    name = "npmrd"

    def __init__(self, cache: Path | None = None) -> None:
        super().__init__(cache)
        if cache is None:
            self.temporary = tempfile.TemporaryDirectory(prefix="npmrd-")
            self.cache = Path(self.temporary.name)
        self.archives: dict[str, zipfile.ZipFile] = {}
        self.locks: dict[str, threading.Lock] = {}
        self.parts: dict[str, list[Entry]] = {}

    def entries(self, wanted: str) -> Iterator[Entry]:
        """The content of a collection's archives. Reading them takes minutes, so the list is kept beside each of them."""
        empty = 0
        for collection, url in ARCHIVES:
            if collection != wanted:
                continue
            path = download(url, self.cache / url.rsplit("/", 1)[1])
            z = self.archives[path.name] = open_archive(path)
            self.locks[path.name] = threading.Lock()
            listed = path.with_suffix(f".entries{ENTRIES_VERSION}.json")
            if not listed.is_file():
                members = [i for i in z.infolist() if not i.is_dir()]
                with ThreadPoolExecutor(8) as pool:
                    found = list(pool.map(lambda i, z=z: read_entry(z, i), members))
                part = listed.with_name(listed.name + ".part")
                part.write_text(json.dumps(found), encoding="utf-8")
                part.replace(listed)
            for facts in json.loads(listed.read_text(encoding="utf-8")):
                if facts:
                    yield Entry(path.name, collection, **facts)
                else:
                    empty += 1
        print(f"{self.name}: {empty} {wanted} files without a readable spectrum")

    def merged(self, missing: set[str]) -> dict[str, str]:
        """Where the entries that the metadata no longer lists went. The answers are kept in the cache."""
        path = self.cache / "merged.json"
        answers = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        for n, accession in enumerate(sorted(missing - set(answers))):
            if n:
                time.sleep(PAUSE)
            answers[accession] = current_accession(accession)
            path.write_text(json.dumps(answers, indent=1), encoding="utf-8")
        return answers

    def samples(self, known: set[str] = frozenset()) -> Iterator[Sample]:
        about: dict[str, dict] = {}
        for url in METADATA:
            about |= compounds(download(url, self.cache / url.rsplit("/", 1)[1]))
        for wanted in dict.fromkeys(collection for collection, _ in ARCHIVES):
            entries = list(self.entries(wanted))
            moved = self.merged({e.accession for e in entries} - set(about))
            for e in entries:
                e.accession = moved.get(e.accession) or e.accession
            for (accessions, collection, solvent), parts in group(entries).items():
                sample = describe(accessions, collection, solvent, parts, about)
                self.parts[sample.path] = parts
                yield sample

    def fetch(self, sample: Sample, folder: Path) -> None:
        if sample.path not in self.parts:
            raise UsageError(f"{sample.path} is not one of the samples listed")
        for e in self.parts[sample.path]:
            target = folder / Path(e.name).name
            if target.exists():
                raise OSError(f"two files are called {target.name}")
            with self.locks[e.archive]:
                data = self.archives[e.archive].read(e.name)  # checks the CRC
            target.write_bytes(data)


def describe(accessions: tuple[str, ...], collection: str, solvent: str, entries: list[Entry], about: dict[str, dict]) -> Sample:
    found = [about[a] for a in accessions if a in about]

    def joined(field: str) -> str:
        return "; ".join(dict.fromkeys(w for c in found for w in words(c.get(field))))

    review = []
    if len(accessions) > 1:
        review.append(f"the same signal is listed under {len(accessions)} compounds")
    if len(found) < len(accessions):
        review.append("a compound is missing from the metadata")
    if not solvent:
        review.append("solvent not stated")
    elif any(not e.solvent for e in entries):
        review.append("some spectra do not state their solvent")
    clues = [*accessions, *(w for c in found for f in ("iupac_name", "traditional_iupac", "synonyms") for w in words(c.get(f)))]
    digest = hashlib.sha256("".join(f"{e.name}\0{e.crc}\n" for e in sorted(entries, key=lambda e: e.name)).encode())
    return Sample(
        path=f"{PAGE}{'+'.join(accessions)}#{collection},{norm(solvent) or "unknown"}",
        title=" / ".join(words([c.get("name") for c in found])) or "+".join(accessions),
        name=joined("name"), cas=joined("cas_registry_number"), smiles=joined("smiles"), inchi=joined("inchi"),
        inchikey=joined("inchikey"), formula=joined("chemical_formula"),
        licence=LICENCE, credit=f"{CREDIT}, {', '.join(accessions)}", doi=DOI, sharing=SHARING,
        version=f"{len(entries)} files, {digest.hexdigest()[:16]}",
        clues=";".join(dict.fromkeys(c.replace(";", " ") for c in clues)), review="; ".join(review))
