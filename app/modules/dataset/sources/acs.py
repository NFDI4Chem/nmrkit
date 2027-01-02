"""Raw NMR data that authors publish with papers of the American Chemical Society, from Figshare.

Every journal has a group there, and every supporting file is an item of its own with a DOI. Many zip files hold the
raw data of all compounds of a paper; sifolders.py tells which spectra belong to one compound. A sample is what
carries one compound number in one paper, whichever file it is in. Its files are stored in a zip under their
original paths; zips within zips become folders.

The import leaves the samples without a compound. `dataset match` then finds the structures behind the numbers in the
papers' supporting information, which can be repeated without touching the spectra.
"""

from __future__ import annotations

import collections
import contextlib
import dataclasses
import hashlib
import io
import json
import multiprocessing
import os
import re
import shutil
import tempfile
import threading
import time
import urllib.error
import urllib.request
import zipfile
import zlib
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

from app.modules.dataset.common import UsageError
from app.modules.dataset.labels import STRUCTURE_FILES, match_paper
from app.modules.dataset.sources import Sample, Source
from app.modules.dataset.sources.jnatprod import group_natural
from app.modules.dataset.sources.selection import OTHER_PAPERS, group_selected
from app.modules.dataset.sources.sifolders import LABEL, Place, group, readable, roots_of

API = "https://api.figshare.com/v2/"
AGENT = {"User-Agent": "nmrkit-dataset-import (https://github.com/NFDI4Chem/nmrkit)"}
PAGE = 1000
TRIES = 6
AHEAD = 4  # papers that are downloaded while others are imported
READERS = 4  # papers whose supporting information is read at the same time
READ_AHEAD = 1 << 17
CHUNK = 1 << 20
MAX_INNER = 4 * 1024**3  # bytes that the zips within one zip may unpack to
ARCHIVES = (".zip", ".rar", ".7z")
PLAN_VERSION = 2  # raise it when sifolders.py changes which spectra belong together
# What `review` says of a sample without a structure. match.py reads the number from it.
NO_STRUCTURE = "no structure found for compound {} of the paper"
NO_NUMBER = "no compound number in the folder names"
DISAGREE = "not matched to a structure: the folder names say '{}'"
SHARING = "non-commercial use only, with credit to the authors"


def ask(url: str, headers: dict | None = None, body: dict | None = None):
    """An open answer. Busy servers and lost connections are tried again."""
    data = json.dumps(body).encode() if body is not None else None
    extra = {"Content-Type": "application/json"} if data else {}
    for attempt in range(TRIES):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, data, {**AGENT, **extra, **(headers or {})}), timeout=120)
        except urllib.error.HTTPError as e:
            if e.code not in {403, 408, 429} and e.code < 500 or attempt == TRIES - 1:
                raise
        except (urllib.error.URLError, OSError):
            if attempt == TRIES - 1:
                raise
        time.sleep(2 * 2**attempt)


def ask_json(path: str, body: dict | None = None):
    with ask(API + path, body=body) as answer:
        return json.load(answer)


class WebFile(io.RawIOBase):
    """A file on the web that is read in parts, so that a zip's list of contents does not cost the whole zip."""

    def __init__(self, url: str, size: int) -> None:
        self.url, self.size, self.at = url, size, 0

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
        end = min(self.at + len(buffer), self.size)
        if self.at >= end:
            return 0
        with ask(self.url, {"Range": f"bytes={self.at}-{end - 1}"}) as answer:
            data = answer.read()
        buffer[:len(data)] = data
        self.at += len(data)
        return len(data)


def download(file: dict, target: Path) -> Path:
    for attempt in range(TRIES):
        digest = hashlib.md5()
        try:
            with ask(file["download_url"]) as answer, open(target, "wb") as f:
                while chunk := answer.read(CHUNK):
                    digest.update(chunk)
                    f.write(chunk)
        except OSError:
            if attempt == TRIES - 1:
                raise
        else:
            if digest.hexdigest() == (file["computed_md5"] or file.get("supplied_md5")):  # Figshare has not computed all
                return target
        time.sleep(2 * 2**attempt)
    raise OSError(f"{file['name']} did not arrive intact")


def is_zip(file: dict) -> bool:
    return file["name"].lower().endswith(".zip")


def names_in(file: dict) -> list[str]:
    """The names in a zip on the web; none if it is no zip."""
    try:
        with zipfile.ZipFile(io.BufferedReader(WebFile(file["download_url"], file["size"]), READ_AHEAD)) as z:
            return [readable(i.filename) for i in z.infolist() if not i.is_dir()]
    except zipfile.BadZipFile:
        return []


def plain(text: str) -> str:
    """A title without markup and line breaks."""
    return " ".join(re.sub(r"<[^>]+>", "", text or "").split())


class Paper:
    """The downloaded files of one paper, until its last sample is imported."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.members: dict[str, tuple[Path, str]] = {}  # path as shown: zip on disk, name in it
        self.outer: dict[str, str] = {}  # path as shown: the name of the published zip it came in
        self.unread: list[str] = []
        self.waiting = 0

    def open(self, zip_path: Path, outer: str, shown: str = "") -> None:
        """List a zip's files, and those of the zips in it."""
        inner_bytes = 0
        try:
            with zipfile.ZipFile(zip_path) as z:
                for n, info in enumerate(z.infolist()):
                    name = shown + readable(info.filename)
                    if info.is_dir() or "__MACOSX/" in name or "PaxHeader" in name.split("/"):  # left by packing programs
                        continue
                    if name.lower().endswith(".zip"):
                        inner_bytes += info.file_size
                        if inner_bytes > MAX_INNER:
                            raise UsageError(f"{outer}: the zips in it are too large")
                        inner = Path(tempfile.mkstemp(suffix=".zip", dir=self.folder)[1])
                        with z.open(info) as source, open(inner, "wb") as target:
                            shutil.copyfileobj(source, target)
                        self.open(inner, outer, name + "/")
                        continue
                    if name.lower().endswith(ARCHIVES):
                        self.unread.append(name)
                    # two published zips often have the same folders, but other files
                    key = name if name not in self.members else f"{Path(outer).stem}/{name}"
                    if key in self.members:  # twice in the same zip
                        key = f"{Path(outer).stem}-{n}/{name}"
                    self.members[key], self.outer[key] = (zip_path, info.filename), outer
        except (zipfile.BadZipFile, RuntimeError, NotImplementedError, zlib.error, EOFError) as e:
            self.unread.append(f"{shown or outer} ({type(e).__name__})")

    def pack(self, paths: list[str], folder: Path) -> list[str]:
        """Write a zip with these files for each published one they came in. Returns what cannot be read."""
        by_outer: dict[str, dict[Path, list[str]]] = {}
        for path in paths:
            by_outer.setdefault(self.outer[path], {}).setdefault(self.members[path][0], []).append(path)
        broken = []
        for outer, zips in by_outer.items():
            with zipfile.ZipFile(folder / outer, "w", zipfile.ZIP_DEFLATED) as made:
                for zip_path, inside in zips.items():
                    with zipfile.ZipFile(zip_path) as z:
                        for path in inside:
                            info = z.getinfo(self.members[path][1])
                            try:
                                data = z.read(info)
                            except (zipfile.BadZipFile, RuntimeError, NotImplementedError, zlib.error, EOFError):
                                broken.append(path)
                                continue
                            made.writestr(zipfile.ZipInfo(path, info.date_time), data, zipfile.ZIP_DEFLATED)
        return broken


def take_structures(z: zipfile.ZipFile, folder: Path, shown: str = "") -> list[Path]:
    """Unpack the structure files of a zip under their own paths, which often carry the compound's number."""
    found = []
    for info in z.infolist():
        name = shown + readable(info.filename)
        if info.is_dir() or "__MACOSX/" in name or Path(name).suffix.lower() not in STRUCTURE_FILES:
            continue
        target = folder / name.replace("..", "_").lstrip("/")
        with contextlib.suppress(OSError, zipfile.BadZipFile, RuntimeError, NotImplementedError, zlib.error):
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(z.read(info))
            found.append(target.relative_to(folder))
    return found


def match_in(folder: Path, doi: str, pdfs: list[Path], structures: list[Path], labels: list[str], folders: dict, abstract: str) -> dict:
    """match_paper, called from the folder with the structure files, because it reads every folder in their paths."""
    os.chdir(folder)
    try:
        return match_paper(doi, pdfs, structures, labels, folders=folders, abstract=abstract)
    finally:
        os.chdir("/")


def label_of(row: dict, again: bool = False) -> str:
    """What to look for in the paper for a sample in the index; nothing if it has a compound or must not get one."""
    if DISAGREE.partition("{")[0] in row["review"]:
        return ""
    if m := re.search(re.escape(NO_STRUCTURE).replace(r"\{\}", "(.+?)"), row["review"]):
        return m[1]
    if NO_NUMBER in row["review"]:
        return row["original_name"]
    if not again:
        return ""
    m = re.match(rf"(?:{LABEL}|\d{{1,3}})(?=$| )", row["original_name"])
    return m[0] if m else row["original_name"]


class Acs(Source):
    """The papers of one journal."""

    group_id = 0  # Figshare's number of the journal
    journal = ""

    def __init__(self, cache: Path | None = None) -> None:
        super().__init__(cache)
        if cache:
            Path(cache).mkdir(parents=True, exist_ok=True)
        self.work = tempfile.TemporaryDirectory(prefix=f"{self.name}-", dir=cache)
        self.notes = Path(cache or self.work.name) / self.name  # lists and plans, which a restart reads again
        for sub in ("items", "contents", "plans", "matches"):
            (self.notes / sub).mkdir(parents=True, exist_ok=True)
        self.readers = ProcessPoolExecutor(READERS, multiprocessing.get_context("spawn"))  # it starts a process only when used
        self.lock = threading.Lock()
        self.places: dict[str, tuple[Paper, list[str]]] = {}  # files of the samples that wait to be imported
        self.left: collections.Counter = collections.Counter()

    def search(self, text: str) -> list[dict]:
        found: list[dict] = []
        while True:
            page = ask_json("articles/search", {"search_for": text, "group": self.group_id, "page_size": PAGE,
                                                "page": len(found) // PAGE + 1})
            found += page
            if len(page) < PAGE:
                return found

    def papers(self) -> list[tuple[str, list[dict]]]:
        """The DOI of every paper with a zip, and its items, the newest first."""
        items = {i["id"]: i for i in self.search(":extension: zip")}
        papers: dict[str, list[dict]] = {}
        for item in sorted(items.values(), key=lambda i: (i["published_date"], i["doi"]), reverse=True):
            papers.setdefault(item["resource_doi"] or re.sub(r"\.s\d+$", "", item["doi"]), []).append(item)
        if self.since:
            papers = {doi: found for doi, found in papers.items() if any(i["modified_date"][:10] >= self.since for i in found)}
        part, parts = self.part or (1, 1)
        return [(doi, sorted(found, key=lambda i: i["doi"])) for doi, found in papers.items()
                if int(hashlib.md5(doi.encode()).hexdigest(), 16) % parts == part - 1]

    def noted(self, kind: str, key: str, make):
        """A JSON answer that is kept in the cache."""
        path = self.notes / kind / (re.sub(r"[^\w.-]", "_", key) + ".json")
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
        value = make()
        waiting = path.with_suffix(".tmp")
        waiting.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
        waiting.rename(path)
        return value

    def item(self, found: dict) -> dict:
        return self.noted("items", f"{found['id']}-{found['modified_date']}", lambda: ask_json(f"articles/{found['id']}"))

    def samples(self, known: set[str] = frozenset()) -> Iterator[Sample]:
        papers = iter(self.papers())
        waiting: collections.deque = collections.deque()
        with ThreadPoolExecutor(AHEAD) as pool:
            try:
                while True:
                    while len(waiting) < AHEAD and (paper := next(papers, None)):
                        waiting.append((paper[0], pool.submit(self.prepare, *paper, known)))
                    if not waiting:
                        break
                    doi, job = waiting.popleft()
                    try:
                        found = job.result()
                    except (OSError, UsageError, ValueError) as e:
                        self.left["papers that failed, a rerun tries them again"] += 1
                        print(f"FAILED  {doi}: {type(e).__name__}: {e}", flush=True)
                        continue
                    yield from found
            finally:
                for _, job in waiting:
                    job.cancel()
        for reason, count in self.left.items():
            print(f"{self.name}: {count} {reason}")

    def prepare(self, doi: str, found: list[dict], known: set[str]) -> list[Sample]:
        """Download a paper's data and sort it into samples. Samples that are all known need no download."""
        items = [self.item(i) for i in found]
        version = "; ".join(f"figshare {i['id']} v{i['version']}, md5 {f['computed_md5']}" for i in items for f in i["files"])
        paper = re.sub(r"[^\w.-]", "_", doi)
        plan = self.notes / "plans" / f"{paper}-{PLAN_VERSION}-{hashlib.md5(version.encode()).hexdigest()[:8]}.json"
        if plan.is_file():
            paths = json.loads(plan.read_text(encoding="utf-8"))
            if set(paths) <= known:
                return [Sample(path=p, version=version) for p in paths]
        elif self.since and version in self.versions:  # only the description at Figshare changed
            return []
        zips = [f for i in items for f in i["files"] if is_zip(f)]
        lists = {f["name"]: self.noted("contents", f"{f['id']}-{f['computed_md5']}", lambda f=f: names_in(f)) for f in zips}
        useful = [f for f in zips if roots_of(lists[f["name"]]) or any(n.lower().endswith(ARCHIVES) for n in lists[f["name"]])]
        folder = Path(tempfile.mkdtemp(dir=self.work.name))
        paper = Paper(folder)
        try:
            for n, file in enumerate(useful):
                (folder / str(n)).mkdir()
                paper.open(download(file, folder / str(n) / "data.zip"), re.sub(r"[^\w.-]", "_", file["name"]))
            groups = self.groups(paper.outer)
            samples = self.describe(doi, items, version, paper, groups)
        except BaseException:
            shutil.rmtree(folder, ignore_errors=True)
            raise
        if paper.unread:
            self.left["archives in the zips that could not be read"] += len(paper.unread)
            print(f"{doi}: not read: {'; '.join(paper.unread[:3])}", flush=True)
        plan.write_text(json.dumps([s.path for s in samples], ensure_ascii=False), encoding="utf-8")
        paper.waiting = len([s for s in samples if s.path not in known])
        if not paper.waiting:
            shutil.rmtree(folder)
        return samples

    def groups(self, zip_of: dict[str, str]) -> dict[Place, list[str]]:
        """The files of every sample. `zip_of` maps each path to the published zip it is in."""
        return group(list(zip_of))

    def describe(self, doi: str, items: list[dict], version: str, paper: Paper, groups: dict[Place, list[str]]) -> list[Sample]:
        people = "; ".join(dict.fromkeys(plain(a["full_name"]) for i in items for a in i["authors"]))
        licence = "; ".join(dict.fromkeys((i.get("license") or {}).get("name", "") for i in items))
        samples = []
        for place, files in groups.items():
            sample = Sample(
                path=f"{doi}#{place.key}", title=place.key, doi=doi, version=version, licence=licence, sharing=SHARING,
                credit=f"{people}; {plain(items[0]['title'])}, {self.journal} {items[0]['published_date'][:4]}, "
                       + ", ".join(i["doi"] for i in items),
                hold="" if licence.startswith("CC BY") else "no clear licence")
            sample.review = (DISAGREE.format(place.key) if not place.sure else NO_STRUCTURE.format(place.label) if place.label else NO_NUMBER)
            samples.append(sample)
            with self.lock:
                self.places[sample.path] = (paper, files)
        return samples

    def matches(self, doi: str, found: list[dict], labels: list[str], again: bool = False, articles: list[Path] = ()) -> dict[str, dict]:
        """What the supporting information, and the article if it is at hand, say about a paper's compound numbers, as labels.py finds it."""
        def look() -> dict[str, dict]:
            with tempfile.TemporaryDirectory(dir=self.work.name) as work:
                folder = Path(work) / "structures"
                folder.mkdir()
                structures, zip_of = [], {}
                for file in (f for i in found for f in self.item(i)["files"] if is_zip(f)):
                    inside = self.noted("contents", f"{file['id']}-{file['computed_md5']}", lambda f=file: names_in(f))
                    zip_of |= {(n if n not in zip_of else f"{Path(file['name']).stem}/{n}"): file["name"] for n in inside}
                    if any(Path(n).suffix.lower() in STRUCTURE_FILES for n in inside):
                        with zipfile.ZipFile(io.BufferedReader(WebFile(file["download_url"], file["size"]), READ_AHEAD)) as z:
                            structures += take_structures(z, folder)
                pdfs = [download(f, Path(work) / f"{f['id']}.pdf") for i in self.search(f":resource_doi: {doi}")
                        for f in self.item(i)["files"] if f["name"].lower().endswith(".pdf")]
                pdfs = [*articles, *pdfs]
                folders: dict[str, list[str]] = {}
                for place, files in self.groups(zip_of).items():
                    folders.setdefault(place.label or place.key, []).extend(roots_of(files))
                about = self.item(found[0])
                abstract = f"{plain(about['title'])}. {plain(about.get('description') or '')}"
                answer = self.readers.submit(match_in, folder, doi, pdfs, structures, labels, folders, abstract).result()
            return {label: {k: v or "" for k, v in dataclasses.asdict(m).items()} for label, m in answer.items()}

        asked = sorted(labels) + sorted(hashlib.md5(p.read_bytes()).hexdigest() for p in articles)
        key = f"{doi}-{hashlib.md5(chr(10).join(asked).encode()).hexdigest()[:8]}"
        if again:
            (self.notes / "matches" / (re.sub(r"[^\w.-]", "_", key) + ".json")).unlink(missing_ok=True)
        return self.noted("matches", key, look)

    def fetch(self, sample: Sample, folder: Path) -> None:
        with self.lock:
            paper, files = self.places.pop(sample.path)
        try:
            if broken := paper.pack(files, folder):
                sample.review = "; ".join(x for x in (sample.review, f"{len(broken)} files in the published zip are damaged") if x)
        finally:
            with self.lock:
                paper.waiting -= 1
                done = not paper.waiting
            if done:
                shutil.rmtree(paper.folder, ignore_errors=True)


class Selected(Acs):
    """A journal in which much of the raw data is not of small molecules in solution. selection.py says what is left out."""

    def papers(self) -> list[tuple[str, list[dict]]]:
        return [(doi, items) for doi, items in super().papers() if doi not in OTHER_PAPERS]

    def groups(self, zip_of: dict[str, str]) -> dict[Place, list[str]]:
        return group_selected(list(zip_of), zip_of.__getitem__)


class Joc(Acs):
    name, group_id, journal = "acs-joc", 2460, "J. Org. Chem."


class OrgLett(Acs):
    name, group_id, journal = "acs-orglett", 2436, "Org. Lett."


class JNatProd(Acs):
    name, group_id, journal = "acs-jnatprod", 2547, "J. Nat. Prod."

    def groups(self, zip_of: dict[str, str]) -> dict[Place, list[str]]:
        return group_natural(list(zip_of), zip_of.__getitem__)


class Jacs(Selected):
    name, group_id, journal = "acs-jacs", 2433, "J. Am. Chem. Soc."


class AcsCatal(Selected):
    name, group_id, journal = "acs-acscatal", 2481, "ACS Catal."


class JacsAu(Selected):
    name, group_id, journal = "acs-jacsau", 28751, "JACS Au"


class Organometallics(Selected):
    name, group_id, journal = "acs-organomet", 2532, "Organometallics"


class Jafc(Selected):
    name, group_id, journal = "acs-jafc", 2505, "J. Agric. Food Chem."


class Oprd(Selected):
    name, group_id, journal = "acs-oprd", 2427, "Org. Process Res. Dev."


class InorgChem(Selected):
    name, group_id, journal = "acs-inorgchem", 2517, "Inorg. Chem."


class JMedChem(Selected):
    name, group_id, journal = "acs-jmedchem", 2529, "J. Med. Chem."


class AcsOmega(Selected):
    name, group_id, journal = "acs-omega", 6050, "ACS Omega"


class OrgInorgAu(Selected):
    name, group_id, journal = "acs-orginorgau", 33140, "ACS Org. Inorg. Au"


class BioconjChem(Selected):
    name, group_id, journal = "acs-bioconjchem", 2424, "Bioconjugate Chem."


class InfecDis(Selected):
    name, group_id, journal = "acs-infecdis", 2451, "ACS Infect. Dis."


class CentSci(Selected):
    name, group_id, journal = "acs-centsci", 2466, "ACS Cent. Sci."


class MedChemLett(Selected):
    name, group_id, journal = "acs-medchemlett", 2439, "ACS Med. Chem. Lett."


class SusChemEng(Selected):
    name, group_id, journal = "acs-suschemeng", 2475, "ACS Sustainable Chem. Eng."


class AnalChem(Selected):
    name, group_id, journal = "acs-analchem", 2496, "Anal. Chem."
