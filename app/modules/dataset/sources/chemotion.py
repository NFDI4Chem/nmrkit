"""Chemotion Repository: published samples with NMR data, from its public BagIt downloads.

The repository lists one zip per published sample (GET /api/v1/public/download/list). Only the
NMR analyses are kept, with the metadata of the whole publication.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import re
import shutil
import tempfile
import threading
import time
import urllib.error
import urllib.request
import zipfile
from collections.abc import Iterator
from pathlib import Path, PurePosixPath

from app.modules.dataset.common import JCAMP_EXT, Blocked
from app.modules.dataset.sources import Sample, Source

SITE = "https://www.chemotion-repository.net"
PAGE = 1000  # the most the interface returns at once
DOWNLOADS = 3  # at the same time, however many workers there are
PAUSE_SECONDS = 0.5  # before every request
ATTEMPTS = 5
METADATA = "data/publication-metadata.json"
BAG_FILES = {"bagit.txt", "bag-info.txt", "manifest-md5.txt", METADATA, "data/nmr-metadata.json"}
OPEN_LICENCES = {"CC0-1.0", "CC-BY-4.0", "CC-BY-3.0", "CC-BY-SA-4.0", "CC-BY-SA-3.0", "PDDL-1.0", "PDM-1.0"}
NMR = re.compile(r"NMR|nuclear magnetic|nuclear Overhauser|\bCOSY|HSQC|HMQC|HMBC|NOESY|ROESY|TOCSY|DEPT|INADEQUATE"
                 r"|distortionless|diffusion-ordered|1H--1H|1H--13C", re.I)
NOT_MEASURED = re.compile(r"\b(?:predicted|simulated|calculated|computed|theoretical|in silico)\b[^.;\n]{0,40}"
                          r"\b(?:NMR|spectr\w+|shifts?)\b|\b(?:NMR|spectr\w+) (?:prediction|simulation)", re.I)
DERIVED = re.compile(r"\.(edit|processed_\d+|peak)(?=\.)", re.I)
MIXTURE = re.compile(r"\b(?:mixture|impurit\w+|impure|diastereomer\w*|rotamer\w*|isomers)\b", re.I)


def open_url(url: str):
    for attempt in range(1, ATTEMPTS + 1):
        time.sleep(PAUSE_SECONDS)
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "nmrkit"}), timeout=120)
        except urllib.error.HTTPError as e:
            if e.code not in {429, 500, 502, 503, 504} or attempt == ATTEMPTS:
                raise
        except OSError:
            if attempt == ATTEMPTS:
                raise
        time.sleep(5 * 2 ** attempt)


def download(url: str, target: Path) -> None:
    for _ in range(ATTEMPTS):
        with open_url(url) as answer, open(target, "wb") as f:
            try:
                shutil.copyfileobj(answer, f, 1 << 20)
                size = int(answer.headers.get("Content-Length") or f.tell())
                if f.tell() == size:
                    return
            except (OSError, http.client.HTTPException):
                pass
    raise OSError(f"{url} did not arrive complete")


def as_list(value) -> list:
    return value if isinstance(value, list) else [] if value is None else [value]


def licence_of(node: dict) -> str:
    licence = node.get("license")
    return (licence.get("rightsIdentifier") or "") if isinstance(licence, dict) else (licence or "")


def is_nmr(analysis: dict) -> bool:
    return bool(NMR.search(analysis.get("name") or "")) and not NOT_MEASURED.search(
        f"{analysis.get('name')} {analysis.get('description')}")


def read_metadata(metadata: dict) -> tuple[dict, list[dict]]:
    """The published sample, and its measured NMR analyses."""
    parts = as_list(metadata.get("hasPart"))
    if len(parts) != 1:
        raise Blocked(f"{len(parts)} samples in one publication")
    about = parts[0].get("about") or {}
    return parts[0], [a for a in as_list(about.get("hasPart")) if is_nmr(a)]


def describe(sample: Sample, metadata: dict) -> None:
    """Fill in what the publication's metadata says about the sample."""
    published, analyses = read_metadata(metadata)
    about = published.get("about") or {}
    molecule = about.get("hasBioChemEntityPart") or {}
    found = [licence_of(metadata), *map(licence_of, analyses)]
    licences = list(dict.fromkeys(x for x in found if x))
    unclear = sorted(set(licences) - OPEN_LICENCES)
    if not all(found):
        sample.hold = "no clear licence"
    elif unclear:
        sample.hold = f"licence does not clearly allow changed copies: {', '.join(unclear)}"
    if any("-SA-" in x for x in licences):
        sample.sharing = "share alike: pass copies on only under the same licence"
    sample.licence = "; ".join(licences)
    sample.doi = metadata.get("@id") or ""
    sample.version = metadata.get("dateModified") or ""
    sample.credit = "; ".join(a["name"] for a in as_list(metadata.get("author")) if a.get("name"))
    sample.title = metadata.get("name") or sample.path
    sample.name = molecule.get("name") or ""
    sample.smiles = molecule.get("smiles") or ""
    sample.inchi = molecule.get("inChI") or ""
    sample.inchikey = molecule.get("inChIKey") or ""
    sample.formula = molecule.get("molecularFormula") or ""
    words = [sample.title, published.get("name"), published.get("folderName"), published.get("trackingItemName")]
    for analysis in analyses:
        words += [v.get("value") for v in as_list(analysis.get("variableMeasured")) if v.get("name") in {"Title", "Label"}]
    sample.clues = ";".join(dict.fromkeys(str(w).replace(";", " ").strip() for w in words if w))
    texts = [metadata.get("description") or "", *(a.get("description") or "" for a in analyses)]
    doubts = [] if sample.smiles else ["no structure given"]
    if any(MIXTURE.search(t) for t in texts):
        doubts.append("description mentions a mixture, isomers or impurities")
    sample.review = "; ".join(doubts)


def leave_out(names: list[str], has_spectrum) -> list[str]:
    """Exports of a spectrum that the same dataset also holds in a more original form."""
    skip = []
    datasets: dict[PurePosixPath, list[str]] = {}
    for name in names:
        datasets.setdefault(PurePosixPath(name).parent, []).append(name)
    for files in datasets.values():
        jcamp = [n for n in files if PurePosixPath(n).suffix.lower() in JCAMP_EXT]
        if any(n.lower().endswith(".zip") and has_spectrum(n) for n in files):
            skip += jcamp
            continue

        def rank(name: str) -> int:
            kinds = DERIVED.findall(PurePosixPath(name).name.lower())
            return 0 if not kinds else 3 if "peak" in kinds else 2 if "edit" in kinds else 1
        best = min(map(rank, jcamp), default=0)
        skip += [n for n in jcamp if rank(n) > best]
    return sorted(skip)


def processed_bruker(path: Path) -> bool:
    """Whether a zip holds a processed Bruker spectrum, so that exports of it add nothing."""
    try:
        with zipfile.ZipFile(path) as z:
            names = [PurePosixPath(i.filename) for i in z.infolist() if i.file_size]
    except zipfile.BadZipFile:
        return False
    return any(p.name == "acqus" for p in names) and any(p.name in {"1r", "2rr"} for p in names)


def sample_path(url: str) -> str:
    """The repository's own number for the publication, e.g. CRD-7540. It never changes; the address can."""
    number = re.search(r"publication_Sample_(\d+)\.zip$", url)
    if not number:
        raise ValueError(f"unexpected address: {url}")
    return f"CRD-{number.group(1)}"


def unpack_bag(bag: Path, folder: Path) -> list[str]:
    with zipfile.ZipFile(bag) as z:
        _, analyses = read_metadata(json.loads(z.read(METADATA)))
        wanted = {x for a in analyses for x in as_list(a.get("analyses"))}
        checksums = dict(reversed(line.split(maxsplit=1)) for line in z.read("manifest-md5.txt").decode().splitlines() if line)
        names = []
        for info in z.infolist():
            parts = PurePosixPath(info.filename).parts
            in_analysis = len(parts) == 5 and parts[0] == "data" and parts[2] in wanted
            if info.is_dir() or ".." in parts or not (info.filename in BAG_FILES or in_analysis):
                continue
            if info.filename.endswith(".infer.json"):
                continue  # the repository's own prediction, not a measurement
            target = folder / info.filename
            target.parent.mkdir(parents=True, exist_ok=True)
            digest = hashlib.md5()
            with z.open(info) as source, open(target, "wb") as f:
                while chunk := source.read(1 << 20):
                    digest.update(chunk)
                    f.write(chunk)
            if checksums.get(info.filename, digest.hexdigest()) != digest.hexdigest():
                raise Blocked(f"checksum of {info.filename} is wrong")
            if in_analysis:
                names.append(info.filename)
    if not names:
        raise Blocked("no files in the NMR analyses")
    return leave_out(names, lambda name: processed_bruker(folder / name))


class Chemotion(Source):
    name = "chemotion"

    def __init__(self, cache: Path | None = None) -> None:
        super().__init__(cache)
        self.addresses: dict[str, str] = {}
        self.turn = threading.Semaphore(DOWNLOADS)

    def urls(self) -> Iterator[str]:
        offset = 0
        while True:
            today = time.strftime("%Y-%m-%d")
            query = f"kind=NMR&type=Sample&offset={offset}&limit={PAGE}&date_from=2010-01-01&date_to={today}"
            with open_url(f"{SITE}/api/v1/public/download/list?{query}") as answer:
                page = json.load(answer)["publications"]
            yield from page
            if len(page) < PAGE:
                return
            offset += PAGE

    def samples(self, known: set[str] = frozenset()) -> Iterator[Sample]:
        """Only the number of each sample is known here; fetch() fills in the rest from the bag."""
        for url in self.urls():
            path = sample_path(url)
            if path not in known and path not in self.addresses:  # the list can move while it is read
                self.addresses[path] = url
                yield Sample(path=path)

    def fetch(self, sample: Sample, folder: Path) -> list[str]:
        with tempfile.TemporaryDirectory(prefix="chemotion-") as work:
            bag = Path(work) / "bag.zip"
            with self.turn:
                download(self.addresses[sample.path], bag)
            with zipfile.ZipFile(bag) as z:
                describe(sample, json.loads(z.read(METADATA)))
            return unpack_bag(bag, folder)
