"""The addresses under /api/uploads of the dataset browser. Everybody sees only their own uploads."""

from __future__ import annotations

import datetime as dt
import json
import re
from collections.abc import Callable
from typing import Annotated, Literal, Optional
from urllib.parse import quote

from anyio import CapacityLimiter, to_thread
from fastapi import FastAPI, HTTPException, Path as PathParam, Query, Request
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, StreamingResponse
from pydantic import AfterValidator, BaseModel, Field, model_validator

from app.modules import compound_assignments
from app.modules.people import is_orcid
from app.modules.uploads import batches, lookup, neighbours, nmrxiv
from app.modules.uploads.files import MOST_BATCH, MOST_SAMPLE, MOST_SAMPLES, Refused, path_of
from app.modules.uploads.structures import molfile

PIECE = 2_000_000  # bytes sent in one request: the server in front of ours refuses 10 MB. The page takes smaller pieces where even this is too much.
RECEIVING = 6  # requests with pieces at the same time

BatchId = Annotated[str, PathParam(pattern=f"^{batches.ID}$")]
SampleId = Annotated[str, PathParam(pattern=f"^{batches.SAMPLE}$")]
Line = Annotated[str, Field(max_length=300)]


def no_path(name: str) -> str:
    if not name.strip(". "):
        raise ValueError("A name needs more than dots")
    return name


SampleName = Annotated[str, Field(min_length=1, max_length=120, pattern=r"^[^/\\\x00-\x1f]+$"), AfterValidator(no_path)]


class Announced(BaseModel, extra="forbid"):
    name: Line
    size: Annotated[int, Field(gt=0)]


class Change(BaseModel, extra="forbid", str_strip_whitespace=True):
    name: Optional[SampleName] = None
    compound: Annotated[Optional[str], Field(max_length=300)] = None
    structure: Annotated[Optional[str], Field(max_length=5000)] = None  # SMILES or InChI
    reason: Annotated[Optional[str], Field(max_length=1000)] = None
    left_out: Optional[bool] = None


class Table(BaseModel, extra="forbid"):
    text: Annotated[str, Field(max_length=500_000)]


class Article(BaseModel, extra="forbid", str_strip_whitespace=True):
    doi: Annotated[str, Field(max_length=200, pattern=neighbours.DOI)]  # empty takes it away


class Merge(BaseModel, extra="forbid"):
    samples: Annotated[list[Annotated[str, Field(pattern=f"^{batches.SAMPLE}$")]], Field(min_length=1, max_length=MOST_SAMPLES)]


class Place(BaseModel, extra="forbid"):
    """An experiment of a sample, or the whole sample."""

    sample: Annotated[str, Field(pattern=f"^{batches.SAMPLE}$")]
    experiment: Line = ""


Places = Annotated[list[Place], Field(min_length=1, max_length=2000)]
# No folder, nothing hidden, and nothing that Windows cannot store.
FileName = Annotated[str, Field(min_length=1, max_length=120, pattern=r'^[^/\\\x00-\x1f:*?"<>|. ]([^/\\\x00-\x1f:*?"<>|]*[^/\\\x00-\x1f:*?"<>|. ])?$')]


class NewFolder(BaseModel, extra="forbid", str_strip_whitespace=True):
    name: SampleName


class Relocation(BaseModel, extra="forbid"):
    items: Places
    to: Annotated[str, Field(pattern=f"^{batches.SAMPLE}$")]


class Renaming(BaseModel, extra="forbid", str_strip_whitespace=True):
    experiment: Line
    name: FileName


class Removal(BaseModel, extra="forbid"):
    items: Places


class Restoring(BaseModel, extra="forbid"):
    ids: Annotated[list[Annotated[str, Field(pattern=f"^{batches.ID}$")]], Field(min_length=1, max_length=2000)]


class Assignment(BaseModel, extra="forbid"):
    """One peak of a 1D spectrum. Without atoms it says that the automatic assignment is wrong."""

    spectrum: Annotated[str, Field(min_length=1, max_length=300)]  # the name of the experiment
    nucleus: Literal["1H", "13C"]
    shift: Annotated[float, Field(ge=-1000, le=1000)]
    atoms: Annotated[list[int], Field(max_length=500)]  # from 0 in the molfile
    confirms: Literal["", "automatic"] = ""


class Assignments(BaseModel, extra="forbid"):
    updated: Annotated[str, Field(max_length=40)]  # the version the person started from; empty when there was none
    molfile: Annotated[str, Field(max_length=500_000)]
    assignments: Annotated[list[Assignment], Field(max_length=1000)]


class Token(BaseModel):
    token: str  # checked by hand, because FastAPI's answer to a wrong field repeats it


class Leaving(BaseModel, extra="forbid"):
    back: Annotated[str, Field(pattern=rf"^({batches.ID}(/[A-Za-z0-9]{{1,10}})?)?$")] = ""  # the page of the uploads where the person is


class Found(BaseModel, extra="forbid"):
    """What Crossref told the page about an article, in the form of its `message`."""

    doi: Annotated[str, Field(min_length=8, max_length=200, pattern=neighbours.DOI)]
    message: dict


class Author(BaseModel, extra="forbid", str_strip_whitespace=True):
    """As nmrXiv asks for them."""

    title: Annotated[str, Field(max_length=32)] = ""
    given: Annotated[str, Field(min_length=1, max_length=100)]
    family: Annotated[str, Field(min_length=1, max_length=100)]
    email: Annotated[str, Field(max_length=320, pattern=r"^([^@\s]+@[^@\s]+\.[^@\s]+)?$")] = ""
    orcid: Annotated[str, Field(pattern=r"^(\d{4}-\d{4}-\d{4}-\d{3}[\dX])?$")] = ""
    role: Literal[nmrxiv.ROLES] = "Researcher"
    affiliation: Line = ""
    ror: Annotated[str, Field(pattern=r"^(https://ror\.org/[a-z0-9]{9})?$")] = ""


class Citation(BaseModel, extra="forbid", str_strip_whitespace=True):
    title: Annotated[str, Field(min_length=1, max_length=500)]
    authors: Annotated[str, Field(min_length=1, max_length=2000)]
    text: Annotated[str, Field(max_length=500)] = ""  # journal, year, pages
    doi: Annotated[str, Field(max_length=200, pattern=neighbours.DOI)] = ""


class Submission(BaseModel, extra="forbid", str_strip_whitespace=True):
    samples: Annotated[list[Annotated[str, Field(pattern=f"^{batches.SAMPLE}$")]], Field(min_length=1, max_length=MOST_SAMPLES)]
    publish_as: Literal["samples", "project"] = "samples"  # each on its own, or as one publication
    name: Annotated[str, Field(max_length=250)] = ""  # of the publication
    licence: Literal[tuple(nmrxiv.LICENCES)]
    authors: Annotated[list[Author], Field(min_length=1, max_length=50)]
    description: Annotated[str, Field(max_length=5000)] = ""
    keywords: Annotated[list[Annotated[str, Field(min_length=1, max_length=100)]], Field(max_length=30)] = []
    citations: Annotated[list[Citation], Field(max_length=20)] = []
    release_date: Optional[dt.date] = None  # for an embargo
    extras: bool = False  # whether to publish the other files of the samples too
    confirmed: Literal[True]  # that these samples become public and cannot be taken back
    terms: Literal[True]  # nmrXiv's terms of service and privacy policy

    @model_validator(mode="after")
    def complete(self):
        """What nmrXiv wants of a publication. An embargo is only possible for one."""
        if self.release_date and (self.publish_as != "project" or self.release_date <= dt.datetime.now(dt.timezone.utc).date()):
            raise ValueError("An embargo needs a publication and a day in the future")
        if self.publish_as == "project":
            if not self.name or len(self.description) < batches.SUMMARY or not self.keywords or not self.citations:
                raise ValueError("A publication needs a name, a description, keywords and a citation")
            if not self.release_date and not all(c.doi for c in self.citations):
                raise ValueError("Without an embargo each citation needs its DOI")
        return self


class Paths(BaseModel, extra="forbid"):
    paths: Annotated[list[Annotated[str, Field(max_length=1000)]], Field(min_length=1, max_length=2000)]


def add_routes(app: FastAPI, uploads: batches.Uploads, person_of: Callable[[Request], str], files_of: Callable) -> None:
    """`files_of(folder)` gives the files below a folder as (paths and sizes, a function that sends several as one)."""
    receiving = CapacityLimiter(RECEIVING)

    @app.exception_handler(batches.Gone)
    async def gone(request: Request, error: batches.Gone):
        return JSONResponse({"detail": "This upload is not there any more"}, status_code=404)

    @app.exception_handler(Refused)
    async def refused(request: Request, error: Refused):
        return JSONResponse({"detail": str(error)}, status_code=422)

    @app.exception_handler(batches.Changed)
    async def changed(request: Request, error: batches.Changed):
        return JSONResponse({"detail": str(error)}, status_code=409)

    @app.exception_handler(nmrxiv.Problem)
    async def problem(request: Request, error: nmrxiv.Problem):
        return JSONResponse({"detail": str(error)}, status_code=422)

    def person(request: Request) -> str:
        if not (name := person_of(request)):
            raise HTTPException(403, "The server does not know who you are, so it cannot keep your spectra")
        return name

    def shown(who: str, batch: str) -> dict:
        found = uploads.get(who, batch)
        return {**{k: found[k] for k in ("id", "created", "problems", "samples", "details", "doi", "ours", "not_compared", "removed", "not_kept")}, "parts": list(found["parts"].values()), "account": uploads.signed_in(who)}

    @app.get("/api/uploads")
    def listed(request: Request):
        who = person(request)
        return {"uploads": uploads.all(who), "days": batches.DAYS, "piece": PIECE, "mostSamples": MOST_SAMPLES, "mostSample": MOST_SAMPLE, "mostBatch": MOST_BATCH,
                "nmrxiv": uploads.to.address if uploads.can_submit else "", "account": uploads.signed_in(who), "orcid": who if is_orcid(who) else "", "can": uploads.to.features() if uploads.can_submit else {},
                "licences": [{"id": key, "name": name, "about": about} for key, (name, about) in nmrxiv.LICENCES.items()], "roles": nmrxiv.ROLES, "trouble": uploads.trouble.pop(who, "")}

    @app.post("/api/uploads")
    def create(request: Request):
        return {"id": uploads.create(person(request))}

    @app.put("/api/uploads/account")
    def sign_in(given: Token, request: Request):
        """The token is kept encrypted, see accounts.py. No answer contains it."""
        token = given.token.strip()
        if not re.fullmatch(r"[\x21-\x7e]{10,200}", token):
            raise HTTPException(422, "This is not a token of nmrXiv")
        return {"account": uploads.sign_in(person(request), token)}

    @app.delete("/api/uploads/account")
    def sign_out(request: Request):
        uploads.sign_out(person(request))
        return {"account": ""}

    @app.post("/api/uploads/account/connect")
    def connect(given: Leaving, request: Request):
        return {"url": uploads.leave(person(request), given.back)}

    @app.get(nmrxiv.RETURN)
    def returned(request: Request, state: Annotated[str, Query(max_length=200)] = "", code: Annotated[str, Query(max_length=200)] = ""):
        """nmrXiv sends the person here after they agreed. Only who left from here with this `state` is connected."""
        back = uploads.come_back(person(request), state, code)
        return RedirectResponse(f"/#upload/{back}" if back else "/#upload", status_code=303)

    # What the page looks up for authors and citations

    def looked_up(request: Request, find: Callable, wanted: str):
        person(request)
        try:
            return {"found": find(wanted)}
        except (lookup.Unreachable, AttributeError, IndexError, KeyError, TypeError):  # no answer, or one in a form that we do not know
            raise HTTPException(503, "The directory did not answer. You can type it in yourself.")

    @app.get("/api/uploads/lookup/article")
    def article_of(request: Request, doi: Annotated[str, Query(min_length=8, max_length=200, pattern=neighbours.DOI)], crossref: bool = True):
        return looked_up(request, lambda wanted: lookup.article(wanted, crossref), doi)

    @app.post("/api/uploads/lookup/article")
    def article_told(given: Found, request: Request):
        return looked_up(request, lambda doi: lookup.of_crossref(doi, given.message), given.doi)

    @app.get("/api/uploads/lookup/person")
    def researcher(request: Request, orcid: Annotated[str, Query(pattern=r"^\d{4}-\d{4}-\d{4}-\d{3}[\dX]$")]):
        return looked_up(request, lookup.person, orcid)

    @app.get("/api/uploads/lookup/organisations")
    def organisations(request: Request, name: Annotated[str, Query(min_length=3, max_length=150)]):
        return looked_up(request, lookup.organisations, name)

    @app.get("/api/uploads/{batch}")
    def one(batch: BatchId, request: Request):
        return shown(person(request), batch)

    @app.delete("/api/uploads/{batch}")
    def delete(batch: BatchId, request: Request):
        uploads.delete(person(request), batch)
        return {"deleted": True}

    @app.post("/api/uploads/{batch}/parts")
    def begin(batch: BatchId, given: Announced, request: Request):
        return {"part": uploads.begin(person(request), batch, given.name, given.size)}

    @app.put("/api/uploads/{batch}/parts/{part}")
    async def piece(batch: BatchId, part: int, request: Request, at: Annotated[int, Query(ge=0)]):
        """A piece of a part. One that was cut off, or sent twice, is written again from its start."""
        async with receiving:
            file, size = await to_thread.run_sync(uploads.arriving, person(request), batch, part)
            have = file.stat().st_size
            if at > have:
                return JSONResponse({"detail": "A piece is missing", "have": have}, status_code=409)
            with file.open("r+b") as out:
                out.seek(at)
                out.truncate()
                async for block in request.stream():
                    if out.tell() + len(block) > min(size, at + PIECE):
                        raise HTTPException(413, "This piece is too large")
                    out.write(block)
                return {"have": out.tell()}

    @app.post("/api/uploads/{batch}/parts/{part}")
    def finish(batch: BatchId, part: int, request: Request):
        uploads.finish(person(request), batch, part)
        return shown(person(request), batch)

    @app.delete("/api/uploads/{batch}/parts/{part}")
    def cancel(batch: BatchId, part: int, request: Request):
        uploads.cancel(person(request), batch, part)
        return {"deleted": True}

    @app.put("/api/uploads/{batch}/table")
    def table(batch: BatchId, given: Table, request: Request):
        problems = uploads.table(person(request), batch, given.text)
        return {**shown(person(request), batch), "unread": problems}

    @app.put("/api/uploads/{batch}/doi")
    def article(batch: BatchId, given: Article, request: Request):
        uploads.set_paper(person(request), batch, given.doi)
        return shown(person(request), batch)

    @app.put("/api/uploads/{batch}/samples/{sid}")
    def edit(batch: BatchId, sid: SampleId, given: Change, request: Request):
        uploads.edit(person(request), batch, sid, given.model_dump(exclude_none=True))
        return shown(person(request), batch)

    @app.post("/api/uploads/{batch}/samples/{sid}/merge")
    def merge(batch: BatchId, sid: SampleId, given: Merge, request: Request):
        uploads.merge(person(request), batch, sid, given.samples)
        return shown(person(request), batch)

    @app.post("/api/uploads/{batch}/samples/{sid}/split")
    def split(batch: BatchId, sid: SampleId, request: Request):
        uploads.split(person(request), batch, sid)
        return shown(person(request), batch)

    @app.get("/api/uploads/{batch}/samples/{sid}/check")
    def check(batch: BatchId, sid: SampleId, request: Request):
        """In the form of /api/compounds/<id>/assignments, for the same view. Before the check it has only the structure."""
        who = person(request)
        report = uploads.report(who, batch, sid)
        if report:
            found = compound_assignments.of_compound(report, [])
            return {**found, "users": uploads.assignments(who, batch, sid, found["molfile"])}
        given = next(s for s in uploads.get(who, batch)["samples"] if s["id"] == sid)["structure"]
        block = molfile(given["smiles"]) if given else ""
        return {"molfile": block, "signals": [], "check": None, "groups": compound_assignments.symmetry(block) if block else [], "users": uploads.assignments(who, batch, sid, block)}

    @app.put("/api/uploads/{batch}/samples/{sid}/assignments")
    def assign(batch: BatchId, sid: SampleId, given: Assignments, request: Request):
        return uploads.assign(person(request), batch, sid, given.updated, given.molfile, [a.model_dump() for a in given.assignments])

    @app.get("/api/uploads/{batch}/samples/{sid}/extras/{name:path}")
    def extra(batch: BatchId, sid: SampleId, name: str, request: Request):
        """Always as a download: a page among them must not run here."""
        file = uploads.extra(person(request), batch, sid, name)
        return FileResponse(file, filename=file.name, media_type="application/octet-stream")

    # Folders

    def places(items: list[Place]) -> list[tuple[str, str]]:
        return [(i.sample, i.experiment) for i in items]

    @app.post("/api/uploads/{batch}/folders")
    def add_folder(batch: BatchId, given: NewFolder, request: Request):
        made = uploads.add_folder(person(request), batch, given.name)
        return {**shown(person(request), batch), "made": made}

    @app.post("/api/uploads/{batch}/move")
    def relocate(batch: BatchId, given: Relocation, request: Request):
        if any(not i.experiment for i in given.items):
            raise HTTPException(422, "Only experiments can be moved")
        moved = uploads.relocate(person(request), batch, places(given.items), given.to)
        return {**shown(person(request), batch), "moved": moved}

    @app.put("/api/uploads/{batch}/samples/{sid}/experiments")
    def rename(batch: BatchId, sid: SampleId, given: Renaming, request: Request):
        uploads.rename_experiment(person(request), batch, sid, given.experiment, given.name)
        return shown(person(request), batch)

    @app.post("/api/uploads/{batch}/remove")
    def remove(batch: BatchId, given: Removal, request: Request):
        ids = uploads.remove(person(request), batch, places(given.items))
        return {**shown(person(request), batch), "put_away": ids}

    @app.post("/api/uploads/{batch}/restore")
    def restore(batch: BatchId, given: Restoring, request: Request):
        uploads.restore(person(request), batch, given.ids)
        return shown(person(request), batch)

    @app.delete("/api/uploads/{batch}/removed")
    def empty(batch: BatchId, request: Request):
        uploads.empty(person(request), batch)
        return shown(person(request), batch)

    @app.get("/api/uploads/{batch}/zip")
    def download(batch: BatchId, request: Request, item: Annotated[list[Annotated[str, Field(max_length=310)]], Query(min_length=1, max_length=2000)]):
        """Samples and experiments, each given as S001 or S001/<experiment>, as a zip."""
        name, chunks = uploads.download(person(request), batch, [(sid, experiment) for sid, _, experiment in (i.partition("/") for i in item)])
        return StreamingResponse(chunks, media_type="application/zip", headers={"Content-Disposition": f"attachment; filename*=UTF-8''{quote(name)}"})

    @app.get("/api/uploads/{batch}/samples/{sid}/files")
    def files(batch: BatchId, sid: SampleId, request: Request):
        return files_of(uploads.sample_folder(person(request), batch, sid))[0]

    @app.post("/api/uploads/{batch}/samples/{sid}/files")
    def several(batch: BatchId, sid: SampleId, wanted: Paths, request: Request):
        """Several files in one answer, in the form of /api/files."""
        if any(str(path_of(p)) != p for p in wanted.paths):
            raise HTTPException(404, "No such file")
        try:
            size, chunks = files_of(uploads.sample_folder(person(request), batch, sid))[1](wanted.paths)
        except batches.Gone:
            raise
        except KeyError:
            raise HTTPException(404, "No such file")
        return StreamingResponse(chunks, media_type="application/octet-stream", headers={"Content-Length": str(size)})

    @app.post("/api/uploads/{batch}/submit")
    def submit(batch: BatchId, given: Submission, request: Request):
        details = given.model_dump(mode="json", exclude={"samples", "confirmed", "terms"})
        uploads.submit(person(request), batch, given.samples, details)
        return shown(person(request), batch)


def submissions_key(name: str) -> str:
    return f"submissions/{quote(name, safe='')}.json"


def recorded(before: bytes | None, person: str, line: dict) -> bytes:
    """The file with everything that a person submitted, with this news. It outlives the upload."""
    found = json.loads(before or b"null") or {"format": 1, "person": person, "submissions": {}}
    old = found["submissions"].get(line["id"], {})
    steps = [*old.get("steps", []), {k: line[k] for k in ("state", "at", "error") if k in line}]
    found["submissions"][line["id"]] = {**{k: v for k, v in line.items() if k not in {"id", "at"}}, "steps": steps}
    return json.dumps(found, indent=1, ensure_ascii=False).encode()
