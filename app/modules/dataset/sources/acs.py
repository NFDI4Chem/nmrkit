"""Raw NMR data that authors publish with papers of the American Chemical Society, from Figshare.

Every journal has a group there, and every supporting file is an item of its own with a DOI. Many zip files hold the
raw data of all compounds of a paper; sifolders.py tells which spectra belong to one compound. A sample is what
carries one compound number in one paper, whichever file it is in. Its files are stored in a zip under their
original paths; zips within zips become folders.

The structure behind a number comes from the paper's supporting information (labels.py), and only if that is sure.
Otherwise the sample has no compound, which `review` says.
"""

from __future__ import annotations

import collections
import contextlib
import hashlib
import io
import json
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
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from app.modules.dataset.common import STRUCTURE_EXT, UsageError
from app.modules.dataset.sources import Sample, Source
from app.modules.dataset.sources.jnatprod import group_natural
from app.modules.dataset.sources.sifolders import Place, group, readable, roots_of

try:
    from app.modules.dataset.labels import match_paper
except ImportError:  # without it, samples have no compound
    match_paper = None

API = "https://api.figshare.com/v2/"
AGENT = {"User-Agent": "nmrkit-dataset-import (https://github.com/NFDI4Chem/nmrkit)"}
PAGE = 1000
TRIES = 6
AHEAD = 4  # papers that are downloaded while others are imported
READ_AHEAD = 1 << 17
CHUNK = 1 << 20
MAX_INNER = 4 * 1024**3  # bytes that the zips within one zip may unpack to
ARCHIVES = (".zip", ".rar", ".7z")
PLAN_VERSION = 2  # raise it when sifolders.py changes which spectra belong together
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
            if digest.hexdigest() == file["computed_md5"]:
                return target
        time.sleep(2 * 2**attempt)  # Figshare sometimes cuts a file short, several times in a row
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
                    if info.is_dir() or "__MACOSX/" in name:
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

    def structure_files(self) -> list[Path]:
        """The structure files in the zips, under their own paths, for labels.py."""
        found = []
        for n, (path, (zip_path, name)) in enumerate(self.members.items()):
            if Path(path).suffix.lower() in STRUCTURE_EXT - {".cif", ".xyz"}:
                target = self.folder / "structures" / re.sub(r"[^\w/. ()+',-]", "_", path.replace("..", "_").lstrip("/"))
                with contextlib.suppress(OSError, zipfile.BadZipFile, RuntimeError, NotImplementedError, zlib.error):
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with zipfile.ZipFile(zip_path) as z:
                        target.write_bytes(z.read(name))
                    found.append(target)
        return found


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
        for sub in ("items", "contents", "plans"):
            (self.notes / sub).mkdir(parents=True, exist_ok=True)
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
        return [(doi, sorted(found, key=lambda i: i["doi"])) for doi, found in papers.items()]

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
        plan = self.notes / "plans" / f"{re.sub(r'[^\w.-]', '_', doi)}-{PLAN_VERSION}-{hashlib.md5(version.encode()).hexdigest()[:8]}.json"
        if plan.is_file():
            paths = json.loads(plan.read_text(encoding="utf-8"))
            if set(paths) <= known:
                return [Sample(path=p, version=version) for p in paths]
        zips = [f for i in items for f in i["files"] if is_zip(f)]
        lists = {f["name"]: self.noted("contents", f"{f['id']}-{f['computed_md5']}", lambda f=f: names_in(f)) for f in zips}
        useful = [f for f in zips if roots_of(lists[f["name"]]) or any(n.lower().endswith(ARCHIVES) for n in lists[f["name"]])]
        folder = Path(tempfile.mkdtemp(dir=self.work.name))
        paper = Paper(folder)
        try:
            for n, file in enumerate(useful):
                (folder / str(n)).mkdir()
                paper.open(download(file, folder / str(n) / "data.zip"), re.sub(r"[^\w.-]", "_", file["name"]))
            groups = self.groups(paper)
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

    def groups(self, paper: Paper) -> dict[Place, list[str]]:
        return group(list(paper.members))

    def describe(self, doi: str, items: list[dict], version: str, paper: Paper, groups: dict[Place, list[str]]) -> list[Sample]:
        matches = self.structures(doi, items, paper, groups)
        people = "; ".join(dict.fromkeys(a["full_name"] for i in items for a in i["authors"]))
        licence = "; ".join(dict.fromkeys((i.get("license") or {}).get("name", "") for i in items))
        samples = []
        for place, files in groups.items():
            sample = Sample(
                path=f"{doi}#{place.key}", title=place.key, doi=doi, version=version, licence=licence, sharing=SHARING,
                credit=f"{people}; {plain(items[0]['title'])}, {self.journal} {items[0]['published_date'][:4]}, "
                       + ", ".join(i["doi"] for i in items),
                hold="" if licence.startswith("CC BY") else "no clear licence")
            review = []
            if match := matches.get(place.label or place.key) if place.sure else None:
                for field in ("name", "smiles", "inchi", "inchikey", "formula"):
                    setattr(sample, field, getattr(match, field, "") or "")
                review += [getattr(match, "review", "") or ""]
                if place.qualifier:
                    review.append(f"the folder says '{place.qualifier}', the structure is the one of {place.label}")
            else:
                review.append(f"not matched to a structure: the folder names say '{place.key}'" if not place.sure
                              else f"no structure found for compound {place.label} of the paper" if place.label
                              else "no compound number in the folder names")
            sample.review = "; ".join(r for r in review if r)
            samples.append(sample)
            with self.lock:
                self.places[sample.path] = (paper, files)
        return samples

    def structures(self, doi: str, items: list[dict], paper: Paper, groups: dict[Place, list[str]]) -> dict:
        """What labels.py finds in the supporting information, for every compound number or name it is sure about."""
        folders: dict[str, list[str]] = {}
        for place, files in groups.items():
            if place.sure:
                folders.setdefault(place.label or place.key, []).extend(files)
        if not match_paper or not folders:
            return {}
        pdfs = []
        for found in self.search(f":resource_doi: {doi}"):
            for file in self.item(found)["files"]:
                if file["name"].lower().endswith(".pdf"):
                    pdfs.append(download(file, paper.folder / f"{file['id']}.pdf"))
        try:
            return match_paper(doi, pdfs, paper.structure_files(), list(folders), folders=folders,
                               abstract=f"{plain(items[0]['title'])}. {plain(items[0].get('description') or '')}")
        finally:
            for pdf in pdfs:
                pdf.unlink()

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


class Joc(Acs):
    name, group_id, journal = "acs-joc", 2460, "J. Org. Chem."


class OrgLett(Acs):
    name, group_id, journal = "acs-orglett", 2436, "Org. Lett."


class JNatProd(Acs):
    name, group_id, journal = "acs-jnatprod", 2547, "J. Nat. Prod."

    def groups(self, paper: Paper) -> dict[Place, list[str]]:
        return group_natural(list(paper.members), paper.outer.__getitem__)
