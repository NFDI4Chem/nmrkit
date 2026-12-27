"""A local web app to browse standardised samples and add metadata to them.

The server keeps the storage keys and hands the browser only what the app needs. It reads
standardised/, metadata/, the tables in original/ and the peak assignments in quickcheck/ and
hose/, and writes nothing but metadata/<id>.json, votes/<person>.json,
assignments/<compound id>/<sample id>/<person>.json and calculated/nutmeg/<compound id>/<solvent>-<method>.json.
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
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from typing import Annotated, Any, Callable, Hashable, Iterator, Literal, Optional
from urllib.parse import quote

from fastapi import FastAPI, HTTPException, Path as PathParam, Request
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

# These load RDKit. Two requests that load it at the same moment, in two threads, leave it half loaded.
from app.modules import calculations, compound_assignments
from app.modules.compound_search import CompoundSearch
from app.modules.dataset import storage
from app.modules.dataset.common import CAS_RE, UsageError, is_junk, valid_cas
from app.modules.dataset.registry import ID_RE
from app.modules.shift_prediction import ShiftPrediction

WEB = Path(__file__).parents[1] / "scripts" / "dataset-browser" / "dist"
HOSTS = ["localhost", "127.0.0.1"]
CHUNK = 1 << 20
AT_ONCE = 32  # requests to the storage: each takes a while to be answered, whatever its size
SMALL = 4 << 20  # files up to this size are read together
SIZE_DIGITS = 16  # see together()
TEXT = (".json", ".nmrium", ".txt", ".cff")
LABEL_COLUMNS = ["compound_name", "cas", "formula", "smiles", "inchikey", "credit", "doi"]
COMPOUND_COLUMNS = ["name", "other_names", "cas", "formula", "smiles", "inchikey", "stereo", "review"]
# NMRium compiles code at run time, hence unsafe-eval. The page may only talk to this server.
CSP = ("default-src 'none'; script-src 'self' 'unsafe-inline' 'unsafe-eval' blob:; style-src 'self' 'unsafe-inline'; "
       "img-src 'self' data: blob:; font-src 'self' data:; connect-src 'self' data: blob:; worker-src 'self' blob:; "
       "frame-src about: blob:; object-src 'none'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
# A stored page must not be able to use this server.
REPORT_CSP = "sandbox; default-src 'none'; style-src 'unsafe-inline'; img-src data:"
EMPTY = b"{}"
DIVERSITY = "hose/report.html"  # written by hose build
SHIFTS = "hose/shifts.csv.gz"
CHECKS = "quickcheck/index.csv"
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


class BucketStore:
    def __init__(self, s3, bucket: str):
        self.s3, self.bucket = s3, bucket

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
            return self.s3.head_object(Bucket=self.bucket, Key=key)["ETag"]
        except self.s3.exceptions.ClientError as error:
            if error.response["Error"]["Code"] in {"404", "NoSuchKey"}:
                return ""
            raise

    def write(self, key: str, data: bytes) -> None:
        self.s3.put_object(Bucket=self.bucket, Key=key, Body=data, ContentType="application/json")


def read(store, key: str) -> Optional[bytes]:
    try:
        return b"".join(store.open(key)[1])
    except KeyError:
        return None


def votes_key(person: str) -> str:
    return f"votes/{quote(person, safe='')}.json"


def users_key(cid: str, sid: str, person: str) -> str:
    return f"assignments/{cid}/{sid}/{quote(person, safe='')}.json"


def read_table(store, key: str) -> list[dict]:
    data = read(store, key)
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline=""))) if data else []


class Kept:
    """What was made from files in the storage, made again as soon as one of them has another version.

    Every use asks the storage for the versions, so a table that was rebuilt shows at once.
    """

    def __init__(self, store, pool: ThreadPoolExecutor):
        self.store, self.pool = store, pool
        self.made: dict[str, tuple[Hashable, Any]] = {}
        self.making: dict[str, threading.Lock] = {}

    def __call__(self, name: str, keys: list[str], make: Callable[[], Any], also: Hashable = None) -> Any:
        # The versions come first: a file replaced after that is read again the next time.
        now = (*self.pool.map(self.store.version, keys), also)
        with self.making.setdefault(name, threading.Lock()):  # others wait instead of making the same
            if name not in self.made or self.made[name][0] != now:
                self.made[name] = (now, make())
            return self.made[name][1]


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


def zipped(store, prefix: str, files: dict[str, int]) -> Iterator[bytes]:
    """The files below prefix as one zip, with bagit.txt at its root like nmrXiv's archives."""
    out = Buffer()
    with zipfile.ZipFile(out, "w") as z:  # not compressed: the signals hardly get smaller
        for key, size in files.items():
            info = zipfile.ZipInfo(key[len(prefix):])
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


class Calculation(BaseModel, extra="forbid"):
    solvent: Literal[tuple(calculations.SOLVENTS)]
    method: Literal[tuple(calculations.METHODS)]


class Vote(BaseModel, extra="forbid"):
    vote: Literal["up", "down", ""]  # empty takes it back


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


def create_app(store, author: str = "", web: Path = WEB, statistics: str = "", user_header: str = "",
               nutmeg: Optional[calculations.Nutmeg] = None) -> FastAPI:
    app = FastAPI(title="NMR dataset browser", docs_url=None, redoc_url=None, openapi_url=None)
    writing = threading.Lock()
    submitting = threading.Lock()  # held while Nutmeg answers, so not the same
    pool = ThreadPoolExecutor(AT_ONCE, "storage")
    kept = Kept(store, pool)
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

    # Added last, so it runs first: a foreign host name that resolves to 127.0.0.1 gets nothing.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=HOSTS)

    @app.exception_handler(Exception)
    async def failed(request: Request, error: Exception):
        return JSONResponse({"detail": f"The storage did not answer ({type(error).__name__})"}, status_code=502)

    def person(request: Request) -> str:
        return request.headers.get(user_header, "").strip() if user_header else author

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

    @app.get("/api/settings")
    def settings():
        diversity, prediction = pool.map(store.version, [DIVERSITY, PREDICTION])
        return {"statistics": statistics if statistics.startswith("https://") else "", "diversity": bool(diversity), "prediction": bool(prediction)}

    @app.get("/api/diversity.html")
    def diversity():
        return stored_page(DIVERSITY, "There is no diversity analysis in the dataset")

    # The large tables are kept ready to send. What people save is read anew each time.
    def samples() -> bytes:
        listing = pool.submit(store.list, "metadata/")
        tables = ["original/index.csv", "standardised/index.csv"]

        def make():
            origin = {row["id"]: row for row in read_table(store, tables[0])}

            def of(row: dict, column: str) -> str:
                return origin.get(row["id"], {}).get(column) or ""

            return [{**row, "collection": of(row, "source"), "licence": of(row, "licence")}
                    for row in read_table(store, tables[1]) if ID_RE.match(row["id"])]

        rows = kept("sample rows", tables, make)
        described = frozenset(PurePosixPath(k).stem for k in listing.result())
        return kept("samples", tables, lambda: packed([{**row, "described": row["id"] in described} for row in rows]), described)

    def groups() -> bytes:
        """Which samples hold the same compound, by neutral ids: nothing here names a compound."""
        table = "original/compound-samples.csv"
        return kept("groups", [table], lambda: packed(
            [{"compound": row["compound_id"], "sample": row["sample_id"], "collection": row["source"]} for row in read_table(store, table)]))

    def answers() -> bytes:
        """What the compounds are. The app does not ask for this while names are hidden."""
        tables = ["original/index.csv", "original/compounds.csv"]
        return kept("answers", tables, lambda: packed({
            "samples": {row["id"]: {c: row.get(c) or "" for c in LABEL_COLUMNS} for row in read_table(store, tables[0])},
            "compounds": {row["compound_id"]: {c: row.get(c) or "" for c in COMPOUND_COLUMNS} for row in read_table(store, tables[1])},
        }))

    def searchable() -> CompoundSearch:
        table = "original/compounds.csv"
        return kept("search", [table], lambda: CompoundSearch(read_table(store, table)))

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
            return prediction.predict(structure.smiles.strip())
        except KeyError:
            raise HTTPException(404, "The dataset has no table to predict shifts from")
        except UsageError as error:
            raise HTTPException(422, str(error))

    def author_shifts() -> dict[str, list[dict]]:
        def make():
            table = read(store, SHIFTS)
            return compound_assignments.read_author_shifts(table) if table else {}

        return kept("authors", [SHIFTS], make)

    def status() -> bytes:
        """For each compound the verdict of the quick check, who assigned its peaks before, and whether users of the browser did."""
        listing = pool.submit(store.list, "assignments/")
        authors = author_shifts()
        # A file whose assignments were all taken back holds only {}.
        users = frozenset(PurePosixPath(k).parts[1] for k, size in listing.result().items() if size > len(EMPTY))

        def make():
            checked = {row["compound_id"]: row for row in read_table(store, CHECKS)}

            def assigned(cid: str) -> str:
                if cid in authors:
                    return "authors"
                row = checked.get(cid, {})
                return "automatic" if any(int(row.get(f"{n}_found") or 0) for n in compound_assignments.NUCLEI) else "none"

            return packed({cid: {"check": checked.get(cid, {}).get("verdict") or "", "assigned": assigned(cid), "users": cid in users}
                           for cid in {*checked, *authors, *users}})

        return kept("status", [CHECKS, SHIFTS], make, users)

    def add_table(make: Callable[[], bytes]) -> None:
        @app.get(f"/api/{make.__name__}")
        def table(request: Request):
            return unpacked_for(request, make(), "application/json")

    tables = [samples, groups, answers, status]
    for table in tables:
        add_table(table)
    app.state.prepare = [*tables, searchable]  # the search last: it takes the longest

    @app.get("/api/compounds/{cid}/assignments")
    def assignments(cid: CompoundId):
        """The structure and the peaks of its atoms. Like the answers, not asked for while names are hidden."""
        report = pool.submit(read, store, f"quickcheck/reports/{cid}.json")
        listing = pool.submit(store.list, f"assignments/{cid}/")
        authors = author_shifts().get(cid, [])
        keys = [key for key, size in listing.result().items() if size > len(EMPTY)]
        given = [json.loads(data or EMPTY) for data in pool.map(lambda key: read(store, key), keys)]
        return compound_assignments.of_compound(report.result(), authors, given)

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
            before = [{k: v for k, v in a.items() if k != "at"} for a in old.get("assignments", [])] if old.get("molfile") == edit.molfile else []
            now = dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds")
            rows = []
            for given in edit.assignments:
                row = {**given.model_dump(), "atoms": sorted({n + 1 for n in given.atoms})}
                if problem := compound_assignments.problem_with(edit.molfile, given.nucleus, row["atoms"]):
                    raise HTTPException(422, problem)
                rows.append({**row, "at": old["assignments"][before.index(row)]["at"] if row in before else now})
            new = {"format": 1, "compound_id": cid, "sample_id": sid, "person": name, "updated": now, "inchikey": report.get("inchikey", ""),
                   "smiles": report.get("smiles", ""), "atom_numbers": "from 1, in the order of the molfile", "molfile": edit.molfile,
                   "assignments": rows} if rows else {}
            if old.get("assignments") and compound_assignments.to_current(old, edit.molfile) is None:
                new = {**new, "earlier": [*old.pop("earlier", []), old]}  # for another structure: not shown, but kept
            elif new and old.get("earlier"):
                new["earlier"] = old["earlier"]
            store.write(key, json.dumps(new, indent=1, ensure_ascii=False).encode() if new else EMPTY)
        return {"person": name, "updated": new.get("updated", "")}

    @app.get("/api/compounds/{cid}/quickcheck.html")
    def report(cid: CompoundId):
        return stored_page(f"quickcheck/reports/{cid}.html", "There is no quick check of this compound")

    def drawing_of(cid: str) -> str:
        return json.loads(read(store, f"quickcheck/reports/{cid}.json") or "{}").get("molfile") or ""

    def smiles_of(cid: str) -> str:
        """The compound's structure. Its atoms are in the order of hose/ if that has the same one, so that their numbers fit the assigned shifts."""
        known, ordered = (next((row["smiles"] for row in read_table(store, key) if row["compound_id"] == cid), "")
                          for key in ("original/compounds.csv", "hose/compounds.csv"))
        return ordered if known and ordered and calculations.canonical(ordered) == calculations.canonical(known) else known

    def followed(key: str) -> Optional[tuple[dict, str]]:
        """A calculation, with its results as soon as Nutmeg has them, and what an unfinished one is doing."""
        data = read(store, key)
        if data is None:
            return None
        record = json.loads(data)
        if record["status"] != calculations.UNFINISHED:
            return record, ""
        if nutmeg is None:
            return record, "Not connected to Nutmeg"
        new, state = calculations.followed(nutmeg, record)
        if new["status"] != record["status"]:
            with writing:
                if read(store, key) == data:  # else someone has submitted it anew
                    store.write(key, json.dumps(new, indent=1, ensure_ascii=False).encode())
        return new, state

    @app.get("/api/compounds/{cid}/calculations")
    def calculated(cid: CompoundId):
        """What was calculated for a compound. Results that are ready at Nutmeg are fetched and stored on the way."""
        drawing, smiles = pool.submit(drawing_of, cid), pool.submit(smiles_of, cid)
        records = [found for found in map(followed, store.list(f"{calculations.FOLDER}/{cid}/")) if found]
        problem = calculations.problem_with(smiles.result())
        now = calculations.canonical(smiles.result())
        return {"solvents": calculations.SOLVENTS, "methods": calculations.METHODS, "connected": nutmeg is not None, "problem": problem,
                "calculations": sorted(({**calculations.shown(record, drawing.result()), "state": state, "outdated": calculations.canonical(record["smiles"]) != now}
                                        for record, state in records), key=lambda r: r["submitted"], reverse=True)}

    @app.post("/api/compounds/{cid}/calculations")
    def calculate(cid: CompoundId, wanted: Calculation, request: Request):
        """Submit a calculation to Nutmeg. One that is running or finished is not submitted again."""
        name = person(request)
        if not name:
            raise HTTPException(403, "The server does not know who you are, so it cannot submit a calculation")
        if nutmeg is None:
            raise HTTPException(503, "This browser is not connected to Nutmeg")
        smiles = smiles_of(cid)
        key = calculations.key_of(cid, wanted.solvent, wanted.method)
        with submitting:
            old = json.loads(read(store, key) or EMPTY)
            if old and old["status"] != "failed" and calculations.canonical(old["smiles"]) == calculations.canonical(smiles):
                raise HTTPException(409, "This calculation was submitted before")
            try:
                record = calculations.submitted(nutmeg, cid, smiles, wanted.solvent, wanted.method, name)
            except UsageError as error:
                raise HTTPException(422, str(error))
            except calculations.NutmegError as error:
                raise HTTPException(502, str(error))
            with writing:
                store.write(key, json.dumps(record, indent=1, ensure_ascii=False).encode())
        return calculated(cid)

    @app.get("/api/compounds/{cid}/calculations/{solvent}-{method}.sdf")
    def geometry(cid: CompoundId, solvent: str, method: str):
        known = solvent in calculations.SOLVENTS and method in calculations.METHODS
        record = json.loads((known and read(store, calculations.key_of(cid, solvent, method))) or EMPTY)
        if record.get("status") != "complete":
            raise HTTPException(404, "There is no such geometry")
        return Response(calculations.as_sdf(record), media_type="chemical/x-mdl-sdfile",
                        headers={"Content-Disposition": f'attachment; filename="{cid}-{solvent}-{method}-calculated.sdf"'})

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
        prefix = f"standardised/{sid}/"
        found = store.list(prefix)
        if not found:
            raise HTTPException(404, "There is no bag for this sample")
        return StreamingResponse(zipped(store, prefix, found), media_type="application/zip",
                                 headers={"Content-Disposition": f'attachment; filename="{sid}.zip"'})

    @app.get("/api/samples/{sid}/metadata")
    def metadata(sid: SampleId):
        return stored(sid)

    @app.put("/api/samples/{sid}/metadata")
    def save(sid: SampleId, edit: Edit, request: Request):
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
        return new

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
            mine["votes"].pop(cid, None)
            if vote.vote:
                mine["votes"][cid] = {"vote": vote.vote, "at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
            store.write(votes_key(name), json.dumps(mine, indent=1, ensure_ascii=False).encode())
        return {"me": name, "vote": mine["votes"].get(cid)}

    @app.get("/api/{path:path}")
    def unknown(path: str) -> Response:
        raise HTTPException(404, "Not found")

    # Windows takes the type of .js files from the registry, where it can be wrong.
    mimetypes.add_type("text/javascript", ".js")
    app.mount("/", StaticFiles(directory=web, html=True))
    return app


def make_ready(prepare: list[Callable[[], Any]]) -> None:
    """Make the tables and the search before the first visitor asks for them."""
    for make in prepare:
        try:
            make()
        except Exception:  # the app will ask again, and then says what is wrong
            return


def browse(a, rules) -> int:
    if not (WEB / "index.html").exists():
        raise UsageError(f"build the web app first: cd {WEB.parent} && npm ci && npm run build")
    if a.bucket:
        store = BucketStore(storage.connect(), a.bucket)
    elif Path(a.root).is_dir():
        store = FolderStore(Path(a.root))
    else:
        raise UsageError(f"not a folder: {a.root}")

    import uvicorn
    print(f"Open http://localhost:{a.port} in your browser. Press Ctrl+C to stop.")
    app = create_app(store, a.author, statistics=a.statistics_url, user_header=a.user_header, nutmeg=calculations.from_environment())
    threading.Thread(target=make_ready, args=[app.state.prepare], daemon=True).start()
    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")
    return 0
