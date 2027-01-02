"""A local web app to browse standardised samples and add metadata to them.

The server keeps the storage keys and hands the browser only what the app needs. It reads
standardised/, metadata/, the tables in original/, the peak assignments in quickcheck/ and
hose/ and the results in ailsa/, and writes nothing but metadata/<id>.json, votes/<person>.json, checks/<person>.json,
suggestions/<person>.json, reviews/<person>.json, matches/reviews/<person>.json, submissions/<person>.json and assignments/<compound id>/<sample id>/<person>.json.
Spectra that people upload to check them stay on this computer, see uploads/.
It has no login, so it only listens on this computer. A server in front of it that has one can
pass on who is logged in, in the header named by --user-header.
"""

from __future__ import annotations

import csv
import datetime as dt
import gzip
import io
import itertools
import json
import mimetypes
import sys
import threading
import time
import uuid
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from typing import Annotated, Any, Callable, Hashable, Iterator, Literal, Optional
from urllib.parse import quote

from fastapi import FastAPI, HTTPException, Path as PathParam, Query as QueryParam, Request
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, StringConstraints
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

# These load RDKit. Two requests that load it at the same moment, in two threads, leave it half loaded.
from app.modules import ailsa_runs, challenge, compound_assignments, history, nutmeg_links
from app.modules.matching import ABOUT, confirmed
from app.modules.compound_search import CompoundSearch
from app.modules.dataset import storage
from app.modules.dataset.common import CAS_RE, UsageError, is_junk, valid_cas
from app.modules.dataset.reader import reader_command
from app.modules.dataset.registry import ID_RE
from app.modules.newcomer_turns import NewcomerTurns
from app.modules.people import is_newcomer
from app.modules.shift_prediction import CACHE, ShiftPrediction
from app.modules.slow_requests import SlowRequests
from app.modules.uploads import batches, neighbours
from app.modules.uploads import nmrxiv as submitting
from app.modules.uploads import routes as upload_routes

WEB = Path(__file__).parents[1] / "scripts" / "dataset-browser" / "dist"
HOSTS = ["localhost", "127.0.0.1"]
CHUNK = 1 << 20
AT_ONCE = 32  # requests to the storage: each takes a while to be answered, whatever its size
SMALL = 4 << 20  # files up to this size are read together
VERSIONS_AT_ONCE = 16
PATIENCE = {"connect_timeout": 5, "read_timeout": 15}  # seconds until a request that gets no answer is sent again; usually it takes less than one
PAUSE = 60  # seconds before a large table is made again
SIZE_DIGITS = 16  # see together()
TEXT = (".json", ".nmrium", ".txt", ".cff")
LABEL_COLUMNS = ["compound_name", "cas", "formula", "smiles", "inchikey", "credit", "doi"]
COMPOUND_COLUMNS = ["name", "other_names", "cas", "formula", "smiles", "inchikey", "stereo", "review"]
# NMRium compiles code at run time, hence unsafe-eval. The page may only talk to this server, and ask Crossref about a DOI that somebody typed in where this server cannot.
CSP = ("default-src 'none'; script-src 'self' 'unsafe-inline' 'unsafe-eval' blob:; style-src 'self' 'unsafe-inline'; "
       "img-src 'self' data: blob:; font-src 'self' data:; connect-src 'self' data: blob: https://api.crossref.org/works/; worker-src 'self' blob:; "
       "frame-src 'self' about: blob:; object-src 'none'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
# A stored page must not be able to use this server.
REPORT_CSP = "sandbox; default-src 'none'; style-src 'unsafe-inline'; img-src data:"
EMPTY = b"{}"
# The interactive page has its own scripts. They run without an origin, so they cannot reach this server either.
INTERACTIVE = "hose/diversity.html"
INTERACTIVE_CSP = "sandbox allow-scripts; default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:"
LOOKUP = "hose/lookup.html"  # about the lookup table, written by hose cumulative. Its links lead to the sources, so it may open tabs.
LOOKUP_CSP = INTERACTIVE_CSP.replace("allow-scripts", "allow-scripts allow-popups allow-popups-to-escape-sandbox")
STATISTICS = "statistics/page.html"  # the page with the statistics, written with every update of them
# The same for AILSA's pages, which bring their fonts along.
AILSA_CSP = INTERACTIVE_CSP + "; font-src data:"
CASE = r"^CASE\d{1,6}$"  # a run of AILSA
DIVERSITY = "hose/report.html"  # written by hose build, shown if there is no interactive page
SHIFTS = "hose/shifts.csv.gz"
CHECKS = "quickcheck/index.csv"
NEW_SINCE = "2026-12-29"  # what was there before is the dataset people know; the app marks what came later as new for some time
DOUBTFUL = "quickcheck/doubtful.csv"  # samples that somebody looked at and doubts, the worst first
SCALES = "review/scales.csv"
CHECKSUMS = {"anonymised_sha256", "manifest_sha256", "made_from"}  # most of the table, and of no use to the app
PREDICTION = "hose/summary.json"  # stands beside the large table of shifts

SampleId = Annotated[str, PathParam(pattern=ID_RE.pattern)]
CompoundId = Annotated[str, PathParam(pattern=r"^C[0-9A-Z]{8}$")]


class FolderStore:
    """A folder on this computer, laid out like the bucket."""

    def __init__(self, root: Path):
        self.root = root.resolve()

    def list(self, prefix: str) -> dict[str, int]:
        return {p.relative_to(self.root).as_posix(): p.stat().st_size
                for p in sorted((self.root / prefix).rglob("*")) if p.is_file() and not is_junk(p.name)}

    def _path(self, key: str) -> Path:
        path = (self.root / key).resolve()
        if not path.is_relative_to(self.root):
            raise KeyError(key)
        return path

    def open(self, key: str) -> tuple[int, Iterator[bytes]]:
        try:
            f = open(self._path(key), "rb")
        except (FileNotFoundError, IsADirectoryError):
            raise KeyError(key)

        def chunks():
            with f:
                while chunk := f.read(CHUNK):
                    yield chunk
        return self._path(key).stat().st_size, chunks()

    def version(self, key: str) -> str:
        try:
            found = self._path(key).stat()
        except FileNotFoundError:
            return ""
        return f"{found.st_mtime_ns}-{found.st_size}"

    def write(self, key: str, data: bytes) -> None:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_bytes(data)
        tmp.replace(path)

    def note(self, name: str, line: dict) -> None:
        path = self._path(history.key_of(name))
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "ab") as f:
            f.write(history.as_lines([line]))


class BucketStore:
    def __init__(self, s3, bucket: str, quick=None):
        """`quick` is a client that soon gives up waiting, for the versions of files, which every page needs first."""
        self.s3, self.bucket, self.quick = s3, bucket, quick or s3

    def list(self, prefix: str) -> dict[str, int]:
        pages = self.s3.get_paginator("list_objects_v2").paginate(Bucket=self.bucket, Prefix=prefix)
        return {o["Key"]: o["Size"] for page in pages for o in page.get("Contents", [])}

    def open(self, key: str) -> tuple[int, Iterator[bytes]]:
        try:
            found = self.s3.get_object(Bucket=self.bucket, Key=key)
        except self.s3.exceptions.NoSuchKey:
            raise KeyError(key)
        return found["ContentLength"], found["Body"].iter_chunks(CHUNK)

    def version(self, key: str) -> str:
        try:
            return self.quick.head_object(Bucket=self.bucket, Key=key)["ETag"]
        except self.quick.exceptions.ClientError as error:
            if error.response["Error"]["Code"] in {"404", "NoSuchKey"}:
                return ""
            raise

    def write(self, key: str, data: bytes) -> None:
        self.s3.put_object(Bucket=self.bucket, Key=key, Body=data, ContentType="application/json")

    def note(self, name: str, line: dict) -> None:
        history.append(self.s3, self.bucket, name, [line])


def read(store, key: str) -> Optional[bytes]:
    try:
        return b"".join(store.open(key)[1])
    except KeyError:
        return None


SUGGESTED, REVIEWED, MATCH_REVIEWED = "molecule suggested", "AILSA's structure reviewed", "match reviewed"  # in the history


def votes_key(person: str) -> str:
    return f"votes/{quote(person, safe='')}.json"


def confirmed_key(person: str) -> str:
    return f"checks/{quote(person, safe='')}.json"


def suggestions_key(person: str) -> str:
    return f"suggestions/{quote(person, safe='')}.json"


def reviews_key(person: str) -> str:
    return f"reviews/{quote(person, safe='')}.json"


def match_reviews_key(person: str) -> str:
    return f"{confirmed.REVIEWS}{quote(person, safe='')}.json"


def issues_key(person: str) -> str:
    return f"issues/{quote(person, safe='')}.json"


def users_key(cid: str, sid: str, person: str) -> str:
    return f"assignments/{cid}/{sid}/{quote(person, safe='')}.json"


def worst(row: dict) -> float:
    """How badly a compound fits, from its row in the quick check: missing signals, unexplained peaks and distance, of its worst nucleus."""
    def of(nucleus: str, far: float) -> float:
        if row.get(f"{nucleus}_verdict") not in {"look at it", "does not fit"}:
            return 0
        expected, found, more, off = (float(row.get(f"{nucleus}_{name}") or 0) for name in ("expected", "found", "unexplained", "mean_deviation"))
        return (1 - min(found / expected, 1) if expected else 0) + (more / (found + more) if more else 0) + min(off / far, 1)

    return round(max(of("13C", 6), of("1H", 0.6)), 2)


def right_structure(smiles: str) -> dict:
    """A structure that a person drew, with its keys."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or not mol.GetNumAtoms():
        raise HTTPException(422, "This structure cannot be read")
    return {"smiles": Chem.MolToSmiles(mol), "inchikey": Chem.MolToInchiKey(mol), "formula": CalcMolFormula(mol)}


def reviewed_structure(given, proposed: str, inchikey: str) -> dict:
    """What is kept of a review of a proposed structure."""
    if given.verdict and given.proposed != proposed:
        raise HTTPException(409, "The proposal has changed. Reload the page")
    new = {key: value for key, value in given.model_dump().items() if value}
    if given.verdict == "correct":
        new.pop("structure", None)
    if "structure" in new:
        new["structure"] = right_structure(given.structure)
        if new["structure"]["inchikey"] == inchikey:
            raise HTTPException(422, "This is the structure that was proposed")
    return new


def seen_reviews(given: dict[str, dict], name: str) -> dict:
    """The reviews of one proposal, as `name` may see them: those of others only once they have given their own."""
    return {"mine": given.get(name), "counts": Counter(review["verdict"] for person, review in given.items() if not is_newcomer(person)),
            "theirs": {person: review for person, review in given.items() if person != name} if name in given else {}}


def recent(name: str, day: Optional[str]) -> dict[str, str]:
    """A date, only if it is after the start: the tables have too many rows to say it of each."""
    return {name: day} if day and day >= NEW_SINCE else {}


def read_table(store, key: str) -> list[dict]:
    data = read(store, key)
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline=""))) if data else []


class Kept:
    """What was made from files in the storage, made again as soon as one of them has another version.

    With `later`, nobody waits for that: they get what is there while the new one is made in the
    background, at most once in PAUSE seconds. That is for the large tables, which the imports write
    anew every few seconds.
    """

    def __init__(self, store, pool: ThreadPoolExecutor):
        self.store, self.pool = store, pool
        self.made: dict[str, tuple[Hashable, Any]] = {}
        self.making: dict[str, threading.Lock] = {}
        self.started: dict[str, float] = {}

    def __call__(self, name: str, keys: list[str], make: Callable[[], Any], also: Hashable = None) -> Any:
        return self.versioned(name, keys, make, also)[1]

    def versioned(self, name: str, keys: list[str], make: Callable[[], Any], also: Hashable = None, later: bool = False) -> tuple[Hashable, Any]:
        """Also what it was made from, for whatever is made from this in turn."""
        # The versions come first: a file replaced after that is read again the next time.
        now = (tuple(self.pool.map(self.store.version, keys)), also)
        made = self.made.get(name)
        if made and made[0] == now:
            return made
        making = self.making.setdefault(name, threading.Lock())
        if made and later:
            if time.monotonic() - self.started[name] >= PAUSE and making.acquire(blocking=False):
                self.started[name] = time.monotonic()
                threading.Thread(target=self._renew, args=[name, now, make, making], daemon=True).start()
            return made
        with making:  # others wait instead of making the same
            if name not in self.made or self.made[name][0] != now:
                self.started[name] = time.monotonic()
                self.made[name] = (now, make())
            return self.made[name]

    def _renew(self, name: str, now: Hashable, make: Callable[[], Any], making: threading.Lock) -> None:
        try:
            self.made[name] = (now, make())
        except Exception as error:  # the old one stays, and the next request after PAUSE tries again
            print(f"Could not renew {name}: {type(error).__name__}", file=sys.stderr)
        finally:
            making.release()


def packed(value) -> bytes:
    return gzip.compress(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode(), 5)


def unpacked_for(request: Request, data: bytes, media_type: str) -> Response:
    """An answer from gzipped data, also for a client that cannot unpack it."""
    if "gzip" in request.headers.get("accept-encoding", ""):
        return Response(data, media_type=media_type, headers={"Content-Encoding": "gzip", "Vary": "Accept-Encoding"})
    return Response(gzip.decompress(data), media_type=media_type, headers={"Vary": "Accept-Encoding"})


def together(store, pool: ThreadPoolExecutor, keys: list[str]) -> tuple[int, Iterator[bytes]]:
    """Several files as one: first the size of each in SIZE_DIGITS digits, then their contents."""
    def fetch(key: str) -> tuple[int, Iterator[bytes]]:
        size, chunks = store.open(key)
        return size, iter([b"".join(chunks)]) if size <= SMALL else chunks

    files = list(pool.map(fetch, keys))
    head = "".join(f"{size:0{SIZE_DIGITS}}" for size, _ in files).encode()
    return len(head) + sum(size for size, _ in files), itertools.chain([head], *(chunks for _, chunks in files))


class Buffer:
    """The end of a zip file that is sent while it is written."""

    def __init__(self):
        self.data = bytearray()

    def write(self, data: bytes) -> int:
        self.data += data
        return len(data)

    def flush(self) -> None:
        pass

    def take(self) -> bytes:
        data, self.data = bytes(self.data), bytearray()
        return data


def zipped(store, files: dict[str, tuple[str, int]]) -> Iterator[bytes]:
    """Stored files as one zip. For each path in the zip, `files` gives the key and the size."""
    out = Buffer()
    with zipfile.ZipFile(out, "w") as z:  # not compressed: the signals hardly get smaller
        for path, (key, size) in files.items():
            info = zipfile.ZipInfo(path)
            info.file_size = size  # lets zipfile choose the format for files over 2 GB
            with z.open(info, "w") as f:
                for chunk in store.open(key)[1]:
                    f.write(chunk)
                    yield out.take()
    yield out.take()


Short = Annotated[str, Field(max_length=500)]


class Fields(BaseModel, extra="forbid", str_strip_whitespace=True):
    """What a person can add to a sample. Empty means not given."""

    compound_name: Short = ""
    cas: Annotated[str, Field(max_length=12)] = ""
    smiles: Annotated[str, Field(max_length=5000)] = ""
    sample_type: Literal["", "pure", "mixture"] = ""
    quality: Literal["", "good", "usable", "poor"] = ""
    concentration: Short = ""
    tags: Annotated[list[Short], Field(max_length=50)] = []
    notes: Annotated[str, Field(max_length=20000)] = ""
    custom: Annotated[dict[Short, Annotated[str, Field(max_length=5000)]], Field(max_length=100)] = {}


class Edit(BaseModel, extra="forbid"):
    revision: int  # the revision the person started from; 0 when there was none
    fields: Fields


class Query(BaseModel, extra="forbid"):
    structure: Annotated[str, Field(min_length=1, max_length=5000)]  # SMILES, or SMARTS for a substructure
    mode: Literal["substructure", "similar", "exact", "any-stereo"] = "substructure"


class Bags(BaseModel, extra="forbid"):
    samples: Annotated[list[Annotated[str, Field(pattern=ID_RE.pattern)]], Field(min_length=1, max_length=1000)]


class Paths(BaseModel, extra="forbid"):
    """Files of one or more bags, each as <sample id>/<path in the bag>."""

    paths: Annotated[list[Annotated[str, Field(max_length=2000)]], Field(min_length=1, max_length=2000)]


class Structure(BaseModel, extra="forbid"):
    smiles: Annotated[str, Field(min_length=1, max_length=5000)]
    solvent: Annotated[str, Field(max_length=50)] = ""


class Vote(BaseModel, extra="forbid"):
    vote: Literal["up", "down", ""]  # empty takes it back


class Confirmation(BaseModel, extra="forbid", str_strip_whitespace=True):
    """What a person found when they compared a compound with its spectra. It changes nothing in the dataset."""

    verdict: Literal["correct", "wrong", "unsure", ""]  # empty takes it back
    wrong: Literal["structure", "spectra", "other", ""] = ""
    samples: Annotated[list[Annotated[str, Field(pattern=ID_RE.pattern)]], Field(max_length=1000)] = []  # the wrong ones; empty for all
    structure: Annotated[str, Field(max_length=5000)] = ""  # SMILES of the right one
    note: Annotated[str, Field(max_length=2000)] = ""
    inchikey: Annotated[str, Field(max_length=27)] = ""  # of the structure they saw


class Review(BaseModel, extra="forbid", str_strip_whitespace=True):
    """What a person makes of a structure that AILSA proposed for a sample without a compound. Confirmed structures enter the dataset with the command `ailsa enter`."""

    verdict: Literal["correct", "wrong", "unsure", ""]  # empty takes it back
    proposed: Annotated[str, Field(max_length=5000)] = ""  # SMILES of the structure they saw
    structure: Annotated[str, Field(max_length=5000)] = ""  # SMILES of the one they think is right
    note: Annotated[str, Field(max_length=2000)] = ""


class Issue(BaseModel, extra="forbid", str_strip_whitespace=True):
    """What a person found wrong on a page of the browser."""

    page: Annotated[str, Field(max_length=300)] = ""  # its address after the #; empty for the start page
    text: Annotated[str, Field(min_length=1, max_length=4000)]
    window: Annotated[str, Field(max_length=30)] = ""  # its size, for faults in the layout


class Settled(BaseModel, extra="forbid"):
    person: Annotated[str, Field(min_length=1, max_length=200)]  # who reported it
    done: bool


class Suggestion(BaseModel, extra="forbid", str_strip_whitespace=True):
    """A structure that a person suggests for a sample without a compound. It changes nothing in the dataset."""

    structure: Annotated[str, Field(max_length=5000)]  # SMILES; empty takes it back
    sure: Literal["sure", "likely", "guess", ""] = ""
    note: Annotated[str, Field(max_length=2000)] = ""
    saw_paper: bool = False  # whether the page had shown them which paper the sample is from


class Assignment(BaseModel, extra="forbid", str_strip_whitespace=True):
    """One peak of a 1D spectrum. Without atoms it says that an automatic assignment is wrong."""

    spectrum: Annotated[str, Field(min_length=1, max_length=1000)]  # the experiment's path below data/ in the bag
    nucleus: Literal["1H", "13C"]
    shift: Annotated[float, Field(ge=-1000, le=1000)]  # as the spectrum shows it
    atoms: Annotated[list[int], Field(max_length=500)]  # from 0 in the molfile that the app was given
    confirms: Literal["", "automatic"] = ""


class Assignments(BaseModel, extra="forbid"):
    updated: str  # the version the person started from; empty when there was none
    molfile: Annotated[str, Field(max_length=500_000)]  # the structure whose atoms they count
    assignments: Annotated[list[Assignment], Field(max_length=1000)]


def create_app(store, author: str = "", web: Path = WEB, statistics: str = "", user_header: str = "", nutmeg: str = "",
               uploads: Path | None = None, to: submitting.NmrXiv | None = None, outbox: submitting.Outbox | None = None, signin: bool = False, key: Path | None = None) -> FastAPI:
    """People can check their own spectra if there is a folder for `uploads`, and submit them if there are also `to` and `outbox`.
    `key` is a file for the key of the nmrXiv accounts that they connect."""
    app = FastAPI(title="NMR dataset browser", docs_url=None, redoc_url=None, openapi_url=None)
    writing = threading.Lock()
    pool = ThreadPoolExecutor(AT_ONCE, "storage")
    versions = ThreadPoolExecutor(VERSIONS_AT_ONCE, "versions")  # their own, or every page waits while files keep the others busy
    kept = Kept(store, versions)
    prediction = ShiftPrediction(store)

    @app.middleware("http")
    async def guard(request: Request, call_next):
        # Other web pages open in the same browser must not be able to write here.
        origin = request.headers.get("origin")
        if request.method not in {"GET", "HEAD"} and origin != f"http://{request.headers.get('host')}":
            return JSONResponse({"detail": "request from another site"}, status_code=403)
        response = await call_next(request)
        response.headers.setdefault("Content-Security-Policy", CSP)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        elif request.url.path.startswith("/assets/"):  # their names change with their contents
            response.headers["Cache-Control"] = "private, max-age=31536000, immutable"
        else:
            response.headers["Cache-Control"] = "no-cache"
        return response

    app.add_middleware(NewcomerTurns, header=user_header, paths={"/api/predict", "/api/search"})
    app.add_middleware(SlowRequests, pools={"files": pool, "versions": versions})
    # Added last, so it runs first: a foreign host name that resolves to 127.0.0.1 gets nothing.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=HOSTS)

    @app.exception_handler(Exception)
    async def failed(request: Request, error: Exception):
        return JSONResponse({"detail": f"The storage did not answer ({type(error).__name__})"}, status_code=502)

    def person(request: Request) -> str:
        return request.headers.get(user_header, "").strip() if user_header else author

    def named_only(request: Request) -> None:
        if is_newcomer(person(request)):
            raise HTTPException(403, "Only people whom the maintainers of the dataset know can change this")

    def note(name: str, who: str, what: str, where: str, old: dict, new: dict) -> None:
        """Add a line to the history of a sample or compound. What was saved is saved, so a failure here is only reported."""
        values = {k: [old.get(k, ""), new.get(k, "")] for k in dict.fromkeys([*old, *new]) if old.get(k, "") != new.get(k, "") and k != "at"}
        if not values:
            return
        try:
            store.note(name, history.event(what, where, by=who, values=values))
        except Exception as error:
            print(f"{name}: not written to its history: {what} by {who}: {type(error).__name__}: {error}", file=sys.stderr, flush=True)

    def votes_of(name: str) -> dict:
        data = read(store, votes_key(name))
        return json.loads(data) if data else {"person": name, "votes": {}}

    def stored(sid: str) -> dict:
        data = read(store, f"metadata/{sid}.json")
        return json.loads(data) if data else {"id": sid, "revision": 0, "fields": Fields().model_dump(), "history": []}

    def stored_page(key: str, otherwise: str) -> Response:
        page = read(store, key)
        if page is None:
            raise HTTPException(404, otherwise)
        return Response(page, media_type="text/html; charset=utf-8", headers={"Content-Security-Policy": REPORT_CSP})

    calculated = nutmeg_links.Finished(nutmeg if nutmeg.startswith("https://") else "")

    @app.get("/api/settings")
    def settings(request: Request):
        """Which pages there are. Those about the whole dataset come with their version, so that an open one can be renewed."""
        found = versions.map(store.version, [LOOKUP, STATISTICS, INTERACTIVE, DIVERSITY, PREDICTION, ailsa_runs.RUNS, ailsa_runs.PROPOSALS, confirmed.PROPOSALS])
        lookup, figures, interactive, diversity, prediction, ailsa, proposals, matches = (str(version or "") for version in found)
        link = "" if figures or not statistics.startswith("https://") else statistics
        return {"lookup": lookup, "statistics": figures, "statisticsLink": link, "diversity": interactive or diversity, "prediction": bool(prediction), "ailsa": bool(ailsa or proposals), "proposals": bool(proposals), "matches": bool(matches), "nutmeg": calculated.url, "uploads": bool(uploads),
                "newcomer": is_newcomer(person(request)), "signin": signin}

    def interactive_page(key: str, request: Request, policy: str = INTERACTIVE_CSP) -> Optional[Response]:
        def make() -> Optional[bytes]:
            page = read(store, key)
            return gzip.compress(page, 5) if page else None

        page = kept(key, [key], make)
        if page is None:
            return None
        answer = unpacked_for(request, page, "text/html; charset=utf-8")
        answer.headers["Content-Security-Policy"] = policy
        return answer

    @app.get("/api/lookup.html")
    def lookup_page(request: Request):
        return interactive_page(LOOKUP, request, LOOKUP_CSP) or stored_page(LOOKUP, "The dataset has no page about the lookup table")

    @app.get("/api/diversity.html")
    def diversity(request: Request):
        return interactive_page(INTERACTIVE, request) or stored_page(DIVERSITY, "There is no diversity analysis in the dataset")

    @app.get("/api/statistics.html")
    def statistics_page(request: Request):
        return interactive_page(STATISTICS, request) or stored_page(STATISTICS, "There are no statistics in the dataset")

    # The large tables are kept ready to send. What people save is read anew each time.
    def sample_rows() -> tuple[Hashable, list[dict]]:
        tables = ["original/index.csv", "standardised/index.csv"]

        def make():
            origin = {row["id"]: row for row in read_table(store, tables[0])}

            def of(row: dict, column: str) -> str:
                return origin.get(row["id"], {}).get(column) or ""

            return [{**{k: v for k, v in row.items() if k not in CHECKSUMS}, "collection": of(row, "source"), "licence": of(row, "licence"),
                     **recent("added", of(row, "added"))}
                    for row in read_table(store, tables[1]) if ID_RE.match(row["id"])]

        return kept.versioned("sample rows", tables, make, later=True)

    def samples() -> bytes:
        listing = pool.submit(store.list, "metadata/")
        version, rows = sample_rows()
        described = frozenset(PurePosixPath(k).stem for k in listing.result())
        return kept("samples", [], lambda: packed([{**row, "described": row["id"] in described} for row in rows]), (version, described))

    def groups() -> bytes:
        """Which samples hold the same compound, by neutral ids: nothing here names a compound."""
        table = "original/compound-samples.csv"
        return kept.versioned("groups", [table], lambda: packed(
            [{"compound": row["compound_id"], "sample": row["sample_id"], "collection": row["source"],
              **recent("identified", row.get("identified"))} for row in read_table(store, table)]), later=True)[1]

    def answers() -> bytes:
        """What the compounds are. The app does not ask for this while names are hidden."""
        tables = ["original/index.csv", "original/compounds.csv"]
        return kept.versioned("answers", tables, lambda: packed({
            "samples": {row["id"]: {c: row.get(c) or "" for c in LABEL_COLUMNS} for row in read_table(store, tables[0])},
            "compounds": {row["compound_id"]: {c: row.get(c) or "" for c in COMPOUND_COLUMNS} for row in read_table(store, tables[1])},
        }), later=True)[1]

    @app.get("/api/nutmeg")
    def nutmeg_jobs():
        """The compounds with calculated spectra in Nutmeg. This tells what they are, so the app does not ask while names are hidden."""
        version, jobs = calculated.now()
        table = "original/compounds.csv"
        return kept.versioned("nutmeg", [table], lambda: nutmeg_links.matching(read_table(store, table), jobs) if jobs else {}, version)[1]

    def searchable() -> CompoundSearch:
        table = "original/compounds.csv"
        return kept.versioned("search", [table], lambda: CompoundSearch(read_table(store, table)), later=True)[1]

    @app.post("/api/search")
    def search(query: Query):
        found = searchable()
        try:
            return found.find(query.structure.strip(), query.mode)
        except ValueError as error:
            raise HTTPException(422, str(error))

    @app.post("/api/predict")
    def predict(structure: Structure):
        """Predicted 13C and 1H shifts. Nothing is stored."""
        try:
            return prediction.predict(structure.smiles.strip(), structure.solvent)
        except KeyError:
            raise HTTPException(404, "The dataset has no table to predict shifts from")
        except UsageError as error:
            raise HTTPException(422, str(error))

    @app.get("/api/prediction")
    def about_prediction():
        """Which neural networks predict, and how well; empty where the server predicts with the table alone."""
        try:
            return prediction.about()
        except KeyError:
            raise HTTPException(404, "The dataset has no table to predict shifts from")

    def author_shifts() -> dict[str, list[dict]]:
        def make():
            table = read(store, SHIFTS)
            return compound_assignments.read_author_shifts(table) if table else {}

        return kept("authors", [SHIFTS], make)

    def corrections() -> dict[str, dict[str, float]]:
        """What the bags add to the shifts, by sample and nucleus."""
        version, rows = sample_rows()
        moved = {row["id"]: row["moved_scale"] for row in rows if row.get("moved_scale")}
        return kept("corrections", [SCALES], lambda: compound_assignments.scale_corrections(moved, read_table(store, SCALES)), version)

    def status() -> bytes:
        """For each compound the verdict of the quick check, how bad it is, who assigned its peaks before, whether users of the browser did,
        and what somebody doubts about its samples."""
        listing = pool.submit(store.list, "assignments/")
        authors = author_shifts()
        # A file whose assignments were all taken back holds only {}.
        users = frozenset(PurePosixPath(k).parts[1] for k, size in listing.result().items() if size > len(EMPTY))

        def make():
            checked = {row["compound_id"]: row for row in read_table(store, CHECKS)}
            doubts: dict[str, list[dict]] = {}
            for rank, row in enumerate(read_table(store, DOUBTFUL)):
                if row["group"].startswith("8"):
                    continue  # faults of our own programs: nothing for people to decide
                doubts.setdefault(row["compound_id"], []).append(
                    {"rank": rank, "sample": row["sample_id"], "sure": row["sure"], "looks": row["what_looks_wrong"], "suggestion": row["suggestion"]})

            def assigned(cid: str) -> str:
                if cid in authors:
                    return "authors"
                row = checked.get(cid, {})
                return "automatic" if any(int(row.get(f"{n}_found") or 0) for n in compound_assignments.NUCLEI) else "none"

            return packed({cid: {"check": checked.get(cid, {}).get("verdict") or "", "worst": worst(checked.get(cid, {})), "assigned": assigned(cid),
                                 "users": cid in users, **({"doubts": doubts[cid]} if cid in doubts else {})}
                           for cid in {*checked, *authors, *users, *doubts}})

        return kept("status", [CHECKS, SHIFTS, DOUBTFUL], make, users)

    def add_table(make: Callable[[], bytes]) -> None:
        @app.get(f"/api/{make.__name__}")
        def table(request: Request):
            return unpacked_for(request, make(), "application/json")

    tables = [samples, groups, answers, status]
    for table in tables:
        add_table(table)
    app.state.prepare = [*tables, searchable, prediction.database]  # the slow ones last
    app.state.renew = [*tables, searchable]

    @app.get("/api/compounds/{cid}/assignments")
    def assignments(cid: CompoundId):
        """The structure and the peaks of its atoms. Like the answers, not asked for while names are hidden."""
        report = pool.submit(read, store, f"quickcheck/reports/{cid}.json")
        listing = pool.submit(store.list, f"assignments/{cid}/")
        authors = author_shifts().get(cid, [])
        keys = [key for key, size in listing.result().items() if size > len(EMPTY)]
        given = [json.loads(data or EMPTY) for data in pool.map(lambda key: read(store, key), keys)]
        return compound_assignments.of_compound(report.result(), authors, given, corrections())

    @app.put("/api/compounds/{cid}/samples/{sid}/assignments")
    def assign(cid: CompoundId, sid: SampleId, edit: Assignments, request: Request):
        """All that one person assigned in one sample. Files of their own keep people apart."""
        name = person(request)
        if not name:
            raise HTTPException(403, "The server does not know who you are, so it cannot save your assignments")
        report = json.loads(read(store, f"quickcheck/reports/{cid}.json") or "{}")
        if not report.get("molfile") or report["molfile"] != edit.molfile:
            raise HTTPException(409, "The structure has changed in the meantime. Reload the page.")
        if not any(row["compound_id"] == cid and row["sample_id"] == sid for row in read_table(store, "original/compound-samples.csv")):
            raise HTTPException(404, "This sample does not hold this compound")
        key = users_key(cid, sid, name)
        with writing:
            old = json.loads(read(store, key) or EMPTY)
            if old.get("updated", "") != edit.updated:
                raise HTTPException(409, "Your assignments were changed in another window. Reload the page.")
            added = corrections().get(sid, {})
            before = [{k: v for k, v in compound_assignments.as_shown(a, added).items() if k != "at"}
                      for a in old.get("assignments", [])] if old.get("molfile") == edit.molfile else []
            now = dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds")
            rows = []
            for given in edit.assignments:
                row = {**given.model_dump(), "atoms": sorted({n + 1 for n in given.atoms})}
                if problem := compound_assignments.problem_with(edit.molfile, given.nucleus, row["atoms"]):
                    raise HTTPException(422, problem)
                rows.append({**row, "added": added.get(given.nucleus, 0), "at": old["assignments"][before.index(row)]["at"] if row in before else now})
            new = {"format": 1, "compound_id": cid, "sample_id": sid, "person": name, "updated": now, "inchikey": report.get("inchikey", ""),
                   "smiles": report.get("smiles", ""), "atom_numbers": "from 1, in the order of the molfile", "molfile": edit.molfile,
                   "assignments": rows} if rows else {}
            if old.get("assignments") and compound_assignments.to_current(old, edit.molfile) is None:
                new = {**new, "earlier": [*old.pop("earlier", []), old]}  # for another structure: not shown, but kept
            elif new and old.get("earlier"):
                new["earlier"] = old["earlier"]
            store.write(key, json.dumps(new, indent=1, ensure_ascii=False).encode() if new else EMPTY)
            note(sid, name, "assignments saved", key, *({k: d[k] for k in ("compound_id", "inchikey", "assignments") if k in d} for d in (old, new)))
        return {"person": name, "updated": new.get("updated", "")}

    @app.get("/api/compounds/{cid}/quickcheck.html")
    def report(cid: CompoundId):
        return stored_page(f"quickcheck/reports/{cid}.html", "There is no quick check of this compound")

    def files_of(sid: str) -> list[dict]:
        prefix = f"standardised/{sid}/"
        return [{"path": k[len(prefix):], "size": size} for k, size in store.list(prefix).items()]

    @app.post("/api/bags")
    def bags(wanted: Bags):
        """The files of several bags, by sample. The list of a sample without a bag is empty."""
        return dict(zip(wanted.samples, pool.map(files_of, wanted.samples)))

    def key_in_bag(sid: str, path: str) -> str:
        if ".." in path.split("/") or "\\" in path:
            raise HTTPException(404, "No such file")
        return f"standardised/{sid}/{path}"

    @app.post("/api/files")
    def several(wanted: Paths, request: Request):
        """Several files in one answer, because a spectrum consists of many small ones."""
        parts = [path.partition("/") for path in wanted.paths]
        if not all(ID_RE.match(sid) for sid, _, _ in parts):
            raise HTTPException(404, "No such file")
        try:
            size, chunks = together(store, pool, [key_in_bag(sid, path) for sid, _, path in parts])
        except KeyError:
            raise HTTPException(404, "No such file")
        if all(path.endswith(TEXT) for path in wanted.paths):
            return unpacked_for(request, gzip.compress(b"".join(chunks), 1), "application/octet-stream")
        return StreamingResponse(chunks, media_type="application/octet-stream", headers={"Content-Length": str(size)})

    @app.get("/api/samples/{sid}/files/{path:path}")
    def file(sid: SampleId, path: str):
        try:
            size, chunks = store.open(key_in_bag(sid, path))
        except KeyError:
            raise HTTPException(404, "No such file")
        return StreamingResponse(chunks, media_type="application/octet-stream", headers={"Content-Length": str(size)})

    @app.get("/api/samples/{sid}/bag.zip")
    def bag(sid: SampleId):
        """One bag, with bagit.txt at the root of the zip like nmrXiv's archives."""
        found = {f["path"]: (f"standardised/{sid}/{f['path']}", f["size"]) for f in files_of(sid)}
        if not found:
            raise HTTPException(404, "There is no bag for this sample")
        return as_zip(sid, found)

    @app.get("/api/compounds/{cid}/bags.zip")
    def several_bags(cid: CompoundId, sample: Annotated[list[Annotated[str, StringConstraints(pattern=ID_RE.pattern)]], QueryParam(min_length=1, max_length=500)]):
        """The bags of several samples in one zip, each in a folder with its id."""
        wanted = list(dict.fromkeys(sample))
        found = {f"{sid}/{f['path']}": (f"standardised/{sid}/{f['path']}", f["size"]) for sid, files in zip(wanted, pool.map(files_of, wanted)) for f in files}
        if not found:
            raise HTTPException(404, "There are no bags for these samples")
        return as_zip(cid, found)

    def as_zip(name: str, files: dict[str, tuple[str, int]]) -> Response:
        return StreamingResponse(zipped(store, files), media_type="application/zip", headers={"Content-Disposition": f'attachment; filename="{name}.zip"'})

    @app.get("/api/samples/{sid}/metadata")
    def metadata(sid: SampleId):
        return stored(sid)

    @app.put("/api/samples/{sid}/metadata")
    def save(sid: SampleId, edit: Edit, request: Request):
        named_only(request)
        cas = edit.fields.cas
        m = CAS_RE.fullmatch(cas)
        if cas and not (m and "_" not in cas and valid_cas(m)):
            raise HTTPException(422, "This is not a valid CAS number")
        with writing:
            if not store.list(f"standardised/{sid}/"):
                raise HTTPException(404, "There is no bag for this sample")
            old = stored(sid)
            if old["revision"] != edit.revision:
                raise HTTPException(409, "Someone else changed this sample in the meantime. Reload it to see their version.")
            history = old.pop("history")
            if old["revision"]:
                history.append({k: v for k, v in old.items() if k != "id"})
            new = {"id": sid, "revision": edit.revision + 1, "updated": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                   "author": person(request), "fields": edit.fields.model_dump(), "history": history}
            store.write(f"metadata/{sid}.json", json.dumps(new, indent=1, ensure_ascii=False).encode())
            note(sid, new["author"], "metadata saved", f"metadata/{sid}.json", old["fields"], new["fields"])
        return new

    @app.get("/api/samples/{sid}/history")
    def changes(sid: SampleId, request: Request, compound: Annotated[str, QueryParam(pattern=r"^(C[0-9A-Z]{8})?$")] = ""):
        """What was changed in a sample, and what people said about its compound, the latest first.
        Suggestions and reviews of others are left out: their own pages show them once the person has given one."""
        name, found = person(request), []
        for data in pool.map(lambda of: read(store, history.key_of(of)), filter(None, [sid, compound])):
            found += history.lines_of(data or b"")
        told = [{**{k: line.get(k, "") for k in ("at", "what", "where", "by", "why", "code")}, "details": history.describe(line, 500),
                 "recovered": bool(line.get("recovered")), "unrecorded": bool(line.get("unrecorded"))}
                for line in found if line["what"] not in {SUGGESTED, REVIEWED, MATCH_REVIEWED} or line.get("by") == name]
        return sorted(told, key=lambda line: line["at"], reverse=True)

    @app.get("/api/votes")
    def votes(request: Request):
        """Everyone's votes: for each compound, who gave which."""
        found: dict[str, dict] = {}
        for data in pool.map(lambda key: read(store, key), store.list("votes/")):
            theirs = json.loads(data or "{}")
            for cid, vote in theirs.get("votes", {}).items():
                found.setdefault(cid, {})[theirs["person"]] = vote
        return {"me": person(request), "votes": found}

    @app.put("/api/compounds/{cid}/vote")
    def cast(cid: CompoundId, vote: Vote, request: Request):
        """Each person has a file of their own, so that nobody overwrites the votes of others."""
        name = person(request)
        if not name:
            raise HTTPException(403, "The server does not know who you are, so it cannot save your vote")
        with writing:
            mine = votes_of(name)
            before = mine["votes"].pop(cid, None)
            if vote.vote:
                mine["votes"][cid] = {"vote": vote.vote, "at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
            store.write(votes_key(name), json.dumps(mine, indent=1, ensure_ascii=False).encode())
            note(cid, name, "vote saved", votes_key(name), before or {}, mine["votes"].get(cid) or {})
        return {"me": name, "vote": mine["votes"].get(cid)}

    def reported() -> dict:
        found = (json.loads(data) for data in pool.map(lambda key: read(store, key), store.list("issues/")) if data)
        return {"people": {theirs["person"]: theirs["issues"] for theirs in found}}

    def now() -> str:
        return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")

    @app.get("/api/issues")
    def issues():
        return reported()

    @app.post("/api/issues")
    def report_issue(issue: Issue, request: Request):
        """Kept with the data and not on GitHub, because the pages name compounds that are not published."""
        name = person(request)
        if not name:
            raise HTTPException(403, "The server does not know who you are, so it cannot save your report")
        with writing:
            mine = json.loads(read(store, issues_key(name)) or "{}") or {"format": 1, "person": name, "issues": {}}
            mine["issues"][uuid.uuid4().hex[:12]] = {**issue.model_dump(), "at": now()}
            store.write(issues_key(name), json.dumps(mine, indent=1, ensure_ascii=False).encode())
        return {"saved": True}

    @app.put("/api/issues/{issue}")
    def settle(issue: Annotated[str, PathParam(pattern=r"^[0-9a-f]{12}$")], given: Settled, request: Request):
        named_only(request)
        name = person(request)
        if not name:
            raise HTTPException(403, "The server does not know who you are, so it cannot save this")
        with writing:
            theirs = json.loads(read(store, issues_key(given.person)) or "{}")
            if issue not in theirs.get("issues", {}):
                raise HTTPException(404, "There is no such report")
            theirs["issues"][issue].pop("done", None)
            if given.done:
                theirs["issues"][issue]["done"] = {"by": name, "at": now()}
            store.write(issues_key(given.person), json.dumps(theirs, indent=1, ensure_ascii=False).encode())
        return reported()

    @app.get("/api/checks")
    def checks(request: Request):
        """What everyone found: for each compound, by person."""
        found: dict[str, dict] = {}
        for data in pool.map(lambda key: read(store, key), store.list("checks/")):
            theirs = json.loads(data or "{}")
            for cid, check in theirs.get("checks", {}).items():
                found.setdefault(cid, {})[theirs["person"]] = check
        return {"me": person(request), "checks": found}

    @app.put("/api/compounds/{cid}/check")
    def confirm(cid: CompoundId, given: Confirmation, request: Request):
        """Kept like the votes, in a file for each person. A right structure is a proposal: the compound stays as it is."""
        name = person(request)
        if not name:
            raise HTTPException(403, "The server does not know who you are, so it cannot save this")
        check = {k: v for k, v in given.model_dump().items() if v}
        if given.verdict != "wrong":
            check = {k: v for k, v in check.items() if k not in {"wrong", "samples", "structure"}}
        if "structure" in check:
            check["structure"] = right_structure(given.structure)
            if check["structure"]["inchikey"] == given.inchikey:
                raise HTTPException(422, "This is the structure that the compound has already")
        with writing:
            mine = json.loads(read(store, confirmed_key(name)) or "{}") or {"format": 1, "person": name, "checks": {}}
            before = mine["checks"].pop(cid, None)
            if given.verdict:
                mine["checks"][cid] = {**check, "at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
            store.write(confirmed_key(name), json.dumps(mine, indent=1, ensure_ascii=False).encode())
            note(cid, name, "check saved", confirmed_key(name), before or {}, mine["checks"].get(cid) or {})
        return {"me": name, "check": mine["checks"].get(cid)}

    def unsolved_version() -> tuple[Hashable, dict[str, dict]]:
        tables = [*challenge.TABLES, challenge.FORMULAS]
        return kept.versioned("unsolved", tables, lambda: challenge.unsolved(*(read_table(store, table) for table in tables)), later=True)

    def unsolved() -> dict[str, dict]:
        return unsolved_version()[1]

    app.state.prepare.insert(len(tables), unsolved)
    app.state.renew.append(unsolved)
    app.state.prepare.insert(0, calculated.now)

    @app.get("/api/challenge")
    def challenge_samples(request: Request):
        """The samples without a compound. The formulas are what their papers print."""
        return unpacked_for(request, packed(unsolved()), "application/json")

    def proposals() -> dict:
        """AILSA's runs on samples without a compound."""
        return kept("proposals", [ailsa_runs.PROPOSALS], lambda: json.loads(read(store, ailsa_runs.PROPOSALS) or '{"runs": []}'))

    def suggested() -> dict[str, dict]:
        """What everyone suggested: for each person, by sample."""
        files = [json.loads(data or "{}") for data in pool.map(lambda key: read(store, key), store.list("suggestions/"))]
        return {theirs["person"]: theirs["suggestions"] for theirs in files if theirs.get("person")}

    def by_sample() -> dict[str, dict]:
        """The structures that AILSA proposed."""
        return {run["sample"]: {key: run[key] for key in ("case", "proposed", "inchikey")} for run in proposals()["runs"] if run["proposed"]}

    def seen_by(name: str, everyone: dict[str, dict], sid: str, by_ailsa: dict[str, dict]) -> dict:
        """The suggestions for a sample. Those of others are only counted until the person has given one, so that nobody follows them. AILSA's is not even mentioned."""
        given = {person: theirs[sid] for person, theirs in everyone.items() if sid in theirs}
        mine = given.pop(name, None)
        return {"mine": mine, "others": len(given), "theirs": given if mine else {}, **({"ailsa": by_ailsa[sid]} if mine and sid in by_ailsa else {})}

    @app.get("/api/suggestions")
    def suggestions(request: Request):
        name, everyone, by_ailsa = person(request), suggested(), by_sample()
        return {"me": name, "people": {person: len(theirs) for person, theirs in everyone.items() if theirs},
                "samples": {sid: seen_by(name, everyone, sid, by_ailsa) for sid in {sid for theirs in everyone.values() for sid in theirs}}}

    @app.put("/api/samples/{sid}/suggestion")
    def suggest(sid: SampleId, given: Suggestion, request: Request):
        """Kept like the checks, in a file for each person. It is a proposal: the sample stays without a compound."""
        name = person(request)
        if not name:
            raise HTTPException(403, "The server does not know who you are, so it cannot save this")
        sample = unsolved().get(sid)
        if given.structure and sample is None:
            raise HTTPException(404, "This sample is not one of those without a compound")
        new = {**right_structure(given.structure), "sure": given.sure, "note": given.note, "saw_paper": given.saw_paper,
               "formula_in_paper": sample["formula"]} if given.structure else None
        with writing:
            mine = json.loads(read(store, suggestions_key(name)) or "{}") or {"format": 1, "person": name, "suggestions": {}}
            before = mine["suggestions"].pop(sid, None)
            if new:
                # Who has seen the paper cannot unsee it.
                new["saw_paper"] = new["saw_paper"] or bool(before and before["saw_paper"])
                mine["suggestions"][sid] = {**new, "at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
            store.write(suggestions_key(name), json.dumps(mine, indent=1, ensure_ascii=False).encode())
            note(sid, name, SUGGESTED, suggestions_key(name), before or {}, mine["suggestions"].get(sid) or {})
        everyone = suggested()
        return {"me": name, "people": {person: len(theirs) for person, theirs in everyone.items() if theirs}, "sample": seen_by(name, everyone, sid, by_sample())}

    @app.get("/api/ailsa")
    def ailsa():
        """The finished runs of AILSA. They name compounds, so the app does not ask while names are hidden."""
        return Response(read(store, ailsa_runs.RUNS) or b'{"runs": []}', media_type="application/json")

    @app.get("/api/ailsa/proposals")
    def ailsa_proposals():
        """The finished runs on samples whose compound nobody knows."""
        return proposals()

    def reviewed(name: str) -> dict[str, dict]:
        """What people made of each proposed structure. Who gave which verdict, and why, is told once the person has given their own. Verdicts on an earlier structure do not count, and those of newcomers are not among the counts."""
        now = {run["case"]: run["proposed"] for run in proposals()["runs"]}
        found: dict[str, dict] = {}
        for data in pool.map(lambda key: read(store, key), store.list("reviews/")):
            theirs = json.loads(data or "{}")
            for case, review in theirs.get("reviews", {}).items():
                if now.get(case) == review["proposed"]:
                    found.setdefault(case, {})[theirs["person"]] = review
        return {case: seen_reviews(given, name) for case, given in found.items()}

    @app.get("/api/ailsa/reviews")
    def reviews(request: Request):
        name = person(request)
        return {"me": name, "reviews": reviewed(name)}

    @app.put("/api/ailsa/{case}/review")
    def review(case: Annotated[str, PathParam(pattern=CASE)], given: Review, request: Request):
        """Kept like the checks, in a file for each person. The sample gets no compound here, but from `ailsa enter`."""
        name = person(request)
        if not name:
            raise HTTPException(403, "The server does not know who you are, so it cannot save this")
        run = next((run for run in proposals()["runs"] if run["case"] == case and run["proposed"]), None)
        if run is None:
            raise HTTPException(404, "AILSA has not proposed a structure in this run")
        new = reviewed_structure(given, run["proposed"], run["inchikey"])
        with writing:
            mine = json.loads(read(store, reviews_key(name)) or "{}") or {"format": 1, "person": name, "reviews": {}}
            before = mine["reviews"].pop(case, None)
            if given.verdict:
                mine["reviews"][case] = {**new, "sample": run["sample"], "at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
            store.write(reviews_key(name), json.dumps(mine, indent=1, ensure_ascii=False).encode())
            note(run["sample"], name, REVIEWED, reviews_key(name), before or {}, mine["reviews"].get(case) or {})
        return {"me": name, "review": reviewed(name).get(case)}

    def matches() -> dict[str, dict]:
        """The compounds proposed by comparing peak lists, by sample. Samples that got a compound since are left out."""
        version, waiting = unsolved_version()
        return kept("matches", [confirmed.PROPOSALS], lambda: {
            m["sample"]: m for m in confirmed.read_proposals(read(store, confirmed.PROPOSALS))["matches"] if m["sample"] in waiting}, also=version)

    def matches_reviewed(name: str) -> dict[str, dict]:
        """As `reviewed`, for the matches."""
        now, found = matches(), {}
        for data in pool.map(lambda key: read(store, key), store.list(confirmed.REVIEWS)):
            theirs = json.loads(data or "{}")
            for sid, review in theirs.get("reviews", {}).items():
                if sid in now and now[sid]["proposed"] == review["proposed"]:
                    found.setdefault(sid, {})[theirs["person"]] = review
        return {sid: seen_reviews(given, name) for sid, given in found.items()}

    @app.get("/api/matches")
    def proposed_matches(request: Request):
        """They name compounds, so the app does not ask while names are hidden."""
        name = person(request)
        return unpacked_for(request, packed({"me": name, "about": ABOUT, "matches": list(matches().values()), "reviews": matches_reviewed(name)}), "application/json")

    @app.put("/api/matches/{sid}/review")
    def review_match(sid: SampleId, given: Review, request: Request):
        """Kept like the reviews of AILSA's proposals. The sample gets no compound here, but from `matches enter`."""
        name = person(request)
        if not name:
            raise HTTPException(403, "The server does not know who you are, so it cannot save this")
        match = matches().get(sid)
        if match is None:
            raise HTTPException(404, "No compound is proposed for this sample")
        new = reviewed_structure(given, match["proposed"], match["inchikey"])
        with writing:
            mine = json.loads(read(store, match_reviews_key(name)) or "{}") or {"format": 1, "person": name, "reviews": {}}
            before = mine["reviews"].pop(sid, None)
            if given.verdict:
                mine["reviews"][sid] = {**new, "at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
            store.write(match_reviews_key(name), json.dumps(mine, indent=1, ensure_ascii=False).encode())
            note(sid, name, MATCH_REVIEWED, match_reviews_key(name), before or {}, mine["reviews"].get(sid) or {})
        return {"me": name, "review": matches_reviewed(name).get(sid)}

    def of_run(key: str, request: Request, media_type: str) -> Response:
        data = read(store, key)
        if data is None:
            raise HTTPException(404, "This is not known of this run")
        return unpacked_for(request, data, media_type)

    @app.get("/api/ailsa/{case}")
    def ailsa_run(case: Annotated[str, PathParam(pattern=CASE)], request: Request):
        return of_run(ailsa_runs.details_key(case), request, "application/json")

    @app.get("/api/ailsa/{case}/page.html")
    def ailsa_page(case: Annotated[str, PathParam(pattern=CASE)], request: Request):
        """The page that AILSA's own viewer made."""
        answer = of_run(ailsa_runs.page_key(case), request, "text/html; charset=utf-8")
        answer.headers["Content-Security-Policy"] = AILSA_CSP
        return answer

    def in_dataset(sample: dict, folder: Path) -> list[dict]:
        """The samples of the same compound that the dataset has, and whether one of them is this measurement."""
        compounds = {row["compound_id"] for row in read_table(store, "original/compounds.csv") if row.get("inchikey") == sample["structure"]["inchikey"]}
        rows = [row for row in read_table(store, "original/compound-samples.csv") if row["compound_id"] in compounds] if compounds else []

        own = batches.raw_checksums(folder) if rows else set()

        def same(row: dict) -> bool | None:
            """None if the dataset has no checksums of its signals, so that nobody can tell."""
            stored = json.loads(read(store, f"original/{row['sample_id']}/source.json") or "{}").get("sha256")
            stored = batches.of_signals(stored) if isinstance(stored, dict) else set()
            if own.isdisjoint(stored):  # what came as a zip has its files listed in the bag only
                lines = (read(store, f"standardised/{row['sample_id']}/manifest-sha256.txt") or b"").decode("utf-8", "replace").splitlines()
                stored |= batches.of_signals({name.strip(): checksum for checksum, _, name in (line.strip().partition(" ") for line in lines)})
            return not own.isdisjoint(stored) if stored and own else None

        found = [{"compound": row["compound_id"], "sample": row["sample_id"], "collection": row["source"], "same": is_same} for row, is_same in zip(rows, pool.map(same, rows))]
        return sorted(found, key=lambda k: (not k["same"], k["same"] is False))[:50]

    def of_paper(doi: str) -> list:
        return neighbours.of_dataset(doi, lambda key: read_table(store, key), lambda key: read(store, key), pool)

    def record(name: str, line: dict) -> None:
        with writing:
            key = upload_routes.submissions_key(name)
            store.write(key, upload_routes.recorded(read(store, key), name, line))

    def files_below(folder: Path) -> tuple[list[dict], Callable]:
        there = FolderStore(folder)
        return [{"path": path, "size": size} for path, size in there.list("").items()], lambda paths: together(there, pool, paths)

    if uploads:
        app.state.uploads = batches.Uploads(uploads, prediction.expected, reader_command(), in_dataset, record, to, outbox, of_paper, key)
        upload_routes.add_routes(app, app.state.uploads, person, files_below)

    @app.get("/api/{path:path}")
    def unknown(path: str) -> Response:
        raise HTTPException(404, "Not found")

    # Windows takes the type of .js files from the registry, where it can be wrong.
    mimetypes.add_type("text/javascript", ".js")
    app.mount("/", StaticFiles(directory=web, html=True))
    return app


def make_ready(prepare: list[Callable[[], Any]]) -> None:
    """Make the tables and the search, and fetch the table of shifts, before the first visitor asks for them."""
    for make in prepare:
        try:
            make()
        except Exception:  # the app will ask again, and then says what is wrong
            return


def keep_ready(prepare: list[Callable[[], Any]], renew: list[Callable[[], Any]]) -> None:
    """Get ready, then look for new versions, so that a visitor after a quiet time does not get an old table."""
    make_ready(prepare)
    while True:
        time.sleep(PAUSE)
        make_ready(renew)


def browse(a, rules) -> int:
    if not (WEB / "index.html").exists():
        raise UsageError(f"build the web app first: cd {WEB.parent} && npm ci && npm run build")
    if a.bucket:
        store = BucketStore(storage.connect(**PATIENCE), a.bucket, storage.connect(connect_timeout=3, read_timeout=3))
    elif Path(a.root).is_dir():
        store = FolderStore(Path(a.root))
    else:
        raise UsageError(f"not a folder: {a.root}")

    import uvicorn
    print(f"Open http://localhost:{a.port} in your browser. Press Ctrl+C to stop.")
    outbox = submitting.BucketOutbox(storage.connect(), a.transfer_bucket) if a.transfer_bucket else None
    to = submitting.NmrXiv(a.nmrxiv_url, a.site_url) if a.nmrxiv_url else None
    app = create_app(store, a.author, statistics=a.statistics_url, user_header=a.user_header, nutmeg=a.nutmeg_url, uploads=a.uploads, to=to, outbox=outbox, signin=a.signin, key=CACHE / "nmrxiv-accounts.key")
    if a.uploads:
        app.state.uploads.start()
    threading.Thread(target=keep_ready, args=[app.state.prepare, app.state.renew], daemon=True).start()
    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")
    return 0
