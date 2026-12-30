"""Uploading a sample: a box in the chat, a page, and what is kept of the zip file. An assistant can't pass files to a connector, so it gets a code."""

from __future__ import annotations

import html
import logging
import re
import secrets
import shutil
import tempfile
import threading
import time
import zipfile
import zlib
from pathlib import Path, PurePosixPath

from app.modules.elucidation import limits, raw, result, spectra

KEPT = {"acqus", "acqu2s", "fid", "ser", "nuslist"}  # what the readers need of an experiment; titles and notes stay out
KEPT_PROCESSED = {"procs", "proc2s", "1r", "1i", "2rr", "2ri", "2ir", "2ii"}
PARAMETERS = {"acqus", "acqu2s", "procs", "proc2s"}
MOST_ZIP = 200 * 2**20  # bytes sent
MOST_KEPT = 600 * 2**20  # bytes unpacked
MOST_ENTRIES = 20000
MOST_EXPERIMENTS = 60
MOST_STORED = 20 * 2**30  # bytes of all samples
MOST_ARRIVING = 6  # uploads at the same time
MOST_LEAVING = 8  # downloads of spectra at the same time, and 2 for each sample
SENDING = 1200  # seconds for one upload
DAYS = 7
CODE = r"[a-z0-9]{12}"
LETTERS = "abcdefghjkmnpqrstuvwxyz23456789"  # without those that look alike
NAMES = {"1h": "1H", "13c": "13C", "dept135": "DEPT135", "dept90": "DEPT90", "apt": "APT", "hsqc": "HSQC", "hmbc": "HMBC", "cosy": "COSY"}


class Refused(ValueError):
    """The upload cannot be used; the text is for the person."""


def wanted(files: dict[str, int]) -> dict[str, str]:
    """Which entries of the zip (name and size) are kept, and the new name of each: experiments are numbered anew, with one processing each."""
    folders: dict[PurePosixPath, list[tuple[PurePosixPath, str]]] = {}
    for name in files:
        path = PurePosixPath(name.replace("\\", "/"))
        if name.endswith("/") or "__MACOSX" in path.parts:
            continue
        if path.name in KEPT:
            folders.setdefault(path.parent, []).append((path, name))
        elif path.name in KEPT_PROCESSED and path.parent.parent.name == "pdata" and path.parent.name.isdigit():
            folders.setdefault(path.parent.parent.parent, []).append((path, name))
    kept = {}
    experiments = [f for f, inside in folders.items() if any(p.name == "acqus" for p, _ in inside)]
    experiments.sort(key=lambda f: [part.zfill(12) for part in f.parts])
    for number, folder in enumerate(experiments, 1):
        two = any(p.name == "acqu2s" for p, _ in folders[folder])
        processed = {int(p.parent.name) for p, name in folders[folder] if spectra.is_spectrum(p.name, files[name], two)}
        first = min(processed, default=None)
        lowest = min((int(p.parent.name) for p, _ in folders[folder] if p.name in KEPT_PROCESSED), default=None)  # old spectrometers note only there how a 2D was measured
        for path, name in folders[folder]:
            if path.name in KEPT:
                kept[name] = f"{number}/{path.name}"
            elif int(path.parent.name) == (first or lowest) and (first or path.name in PARAMETERS):
                kept[name] = f"{number}/pdata/1/{path.name}"
    if len(experiments) > MOST_EXPERIMENTS:
        raise Refused(f"There are {len(experiments)} experiments in this file. Please send one sample at a time, at most {MOST_EXPERIMENTS} experiments.")
    return kept


def unpack(file: Path, folder: Path) -> None:
    """Writes the kept files under names made here, so that no name in the zip can lead out of the folder."""
    try:
        with zipfile.ZipFile(file) as archive:
            files = {entry.filename: entry.file_size for entry in archive.infolist()}
            if len(files) > MOST_ENTRIES:
                raise Refused("This file holds too many files. Please send the folder of one sample.")
            left = MOST_KEPT
            for name, new in wanted(files).items():
                target = folder / new
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(name) as source, target.open("xb") as out:
                    while block := source.read(min(2**20, left + 1)):  # the sizes that the zip states may be false
                        left -= len(block)
                        if left < 0:
                            raise Refused("The spectra are too large.")
                        out.write(block)
                if target.name in PARAMETERS:  # their comments name the folder, the spectrometer's user and the time
                    lines = target.read_bytes().splitlines(keepends=True)
                    target.write_bytes(b"".join(x for x in lines if not x.startswith((b"$$", b"##OWNER"))))
    except (zipfile.BadZipFile, NotImplementedError, RuntimeError, EOFError, OSError, zlib.error) as e:
        raise Refused("This zip file cannot be read. It may be damaged or locked with a password.") from e


class Samples:
    """The folder with one folder for each uploaded sample. Uploads disappear after some days; other samples in it stay."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.lock = threading.Lock()
        self.unpacking = threading.BoundedSemaphore(2)
        for folder in root.glob(".upload-*"):  # left by a stop of the server; they can hold the whole zip with its titles
            shutil.rmtree(folder, ignore_errors=True)

    def folder(self, code: str) -> Path | None:
        folder = self.root / code
        return folder if re.fullmatch(r"[A-Za-z0-9]{4,40}", code) and folder.is_dir() else None

    def uploads(self) -> list[Path]:
        return [f for f in self.root.iterdir() if re.fullmatch(CODE, f.name) and (f / "uploaded").exists()]

    def clean(self) -> None:
        old = time.time() - DAYS * 86400
        for folder in self.uploads():
            if (folder / "uploaded").stat().st_mtime < old:
                self.delete(folder)

    def delete(self, folder: Path) -> None:
        """Takes the name away first, so that nothing can be written into the sample any more, and what stays is deleted at the next start."""
        gone = folder.with_name(f".upload-gone-{secrets.token_hex(8)}")
        folder.rename(gone)
        shutil.rmtree(gone, ignore_errors=True)

    def keep_clean(self) -> None:
        """Deletes old uploads every hour, also when nobody uploads."""
        def work():
            while True:
                with self.lock:
                    self.clean()
                time.sleep(3600)

        threading.Thread(target=work, daemon=True).start()

    def add(self, file: Path) -> dict:
        with self.lock:
            self.clean()
            if sum(f.stat().st_size for folder in self.uploads() for f in folder.rglob("*") if f.is_file()) > MOST_STORED:
                raise Refused("The server is full at the moment. Please try again tomorrow.")
            work = Path(tempfile.mkdtemp(prefix=".upload-", dir=self.root))
        try:
            with self.unpacking:
                unpack(file, work)
                raw.process(work)
            found = spectra.experiments(work)
            left = [NAMES[k] for k in NAMES if k in spectra.experiments(work, processed=False).keys() - found.keys()]
            if not found:
                raise Refused(f"The spectra in this file could not be processed: {', '.join(left)}. Please process them in TopSpin first." if left else
                              "No Bruker spectra were found in this file. Each experiment needs its acqus file and its fid or ser file.")
            (work / "uploaded").touch()
            code = "".join(secrets.choice(LETTERS) for _ in range(12))
            work.chmod(0o755)
            work.rename(self.root / code)
        finally:
            shutil.rmtree(work, ignore_errors=True)
        missing = [NAMES[k] for k in ("13c", "1h", "hsqc", "hmbc") if k not in found]
        return {"code": code, "days": DAYS, "spectra": [NAMES[k] for k in NAMES if k in found], "unprocessed": left, "missing": [m for m in missing if m not in left]}

    def remove(self, code: str) -> bool:
        with self.lock:
            folder = self.root / code
            if not re.fullmatch(CODE, code) or not (folder / "uploaded").exists():
                return False
            self.delete(folder)
            return True


async def receive(request, file: Path, most: int | None = None) -> None:
    """Writes the body of a request to a file, and stops as soon as it is too large."""
    size, most = 0, MOST_ZIP if most is None else most
    with file.open("wb") as out:
        async for block in request.stream():
            size += len(block)
            if size > most:
                raise Refused(f"This file is too large. At most {MOST_ZIP // 2**20} MB can be sent.")
            out.write(block)


DRAWINGS = "https://api.naturalproducts.net"  # the Cheminformatics Microservice
NMRIUM = "https://nmrium.nmrxiv.org"
UPDATED = "30 December 2026"  # of the privacy notice; change it with the text
TO_STATE = {"operator": "name and postal address of the operator", "contact": "email address", "officer": "name and email address", "logs": "whether the web server in front "
            "of this one keeps access logs, with which content and for how long", "basis": "articles of the GDPR", "authority": "name and address"}


def notice(stated: dict[str, str]) -> str:
    """The privacy notice. Parts that only the operator can state stand in square brackets until they are given."""
    if unknown := stated.keys() - TO_STATE.keys():
        raise ValueError(f"the privacy notice has no place for {', '.join(sorted(unknown))}")
    text = {k: html.escape(stated.get(k) or f"[to be stated: {v}]") for k, v in TO_STATE.items()} | {"days": str(DAYS), "updated": UPDATED}
    return re.sub(r"{{(\w+)}}", lambda m: text[m[1]], Path(__file__).with_name("privacy.html").read_text(encoding="utf-8"))


def filled(name: str, address: str = "") -> str:
    """The page, or the box that an app shows in the chat. Both send the spectra in the same way."""
    here = Path(__file__)
    text = here.with_name(name).read_text(encoding="utf-8").replace("{{sending}}", here.with_name("sending.js").read_text(encoding="utf-8"))
    return text.replace("{{days}}", str(DAYS)).replace("{{megabytes}}", str(MOST_ZIP // 2**20)).replace("{{address}}", html.escape(address)).replace("{{drawings}}", DRAWINGS).replace("{{nmrium}}", NMRIUM)


ICON = Path(__file__).with_name("icon.png")  # the symbol of the nmrXiv logo, on white because its arrows are black


def add_routes(server, samples: Samples, counted: limits.Limits, proxy: str = "", stated: dict[str, str] | None = None, known=lambda code: code) -> None:
    from anyio import CapacityLimiter, fail_after, move_on_after, to_thread
    from starlette.responses import HTMLResponse, JSONResponse, Response

    page = filled("upload.html")
    privacy = notice(stated or {})
    several, looking = CapacityLimiter(2), CapacityLimiter(4)  # views do not wait for uploads that are being processed
    arriving: set[int] = set()
    leaving: list[str] = []

    def download(folder: Path, only: str):
        """Sends the spectra as a zip file, by way of a file without a name: it takes no memory and is gone when it is closed."""
        async def answer(scope, receive, send):
            who = known(folder.name)
            if len(leaving) >= MOST_LEAVING or who != limits.EXAMPLE and leaving.count(who) >= 2:
                return await reply({"problem": "Many spectra are being loaded right now. Please try again in a minute."}, 503, {"Retry-After": "60"})(scope, receive, send)
            leaving.append(who)
            try:
                with tempfile.TemporaryFile(dir=samples.root) as file, move_on_after(SENDING):
                    try:
                        size = await to_thread.run_sync(result.pack, folder, only, file, limiter=looking)
                    except OSError:  # deleted meanwhile
                        return await reply({"problem": "These spectra cannot be loaded."}, 404)(scope, receive, send)
                    headers = anywhere | {"Content-Type": "application/zip", "Content-Length": str(size), "Cache-Control": "no-store"}
                    await send({"type": "http.response.start", "status": 200, "headers": [(k.lower().encode(), v.encode()) for k, v in headers.items()]})
                    while block := await to_thread.run_sync(file.read, 2**18):
                        await send({"type": "http.response.body", "body": block, "more_body": True})
                    await send({"type": "http.response.body", "body": b""})
            finally:
                leaving.remove(who)

        return answer

    safe = {"Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'self'; img-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
            "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer"}
    result_page = filled("view.html", "./").replace("{{place}}", "page")
    safe_view = safe | {"Content-Security-Policy": safe["Content-Security-Policy"].replace("img-src 'self'", f"img-src 'self' {DRAWINGS}") + f"; frame-src {NMRIUM}"}
    # The box in the chat runs under an address that each app makes up, so any page may send and delete samples. There are no logins or
    # cookies that such a page could use, and to delete a sample it needs its code.
    anywhere = {"Access-Control-Allow-Origin": "*"}
    asked = anywhere | {"Access-Control-Allow-Methods": "POST, DELETE", "Access-Control-Allow-Headers": "Content-Type", "Access-Control-Max-Age": "3600"}

    def reply(content: dict, status: int, headers: dict[str, str] | None = None):
        return JSONResponse(content, status, headers=anywhere | (headers or {}))

    @server.custom_route("/", methods=["GET"])
    async def show(request):
        return HTMLResponse(page, headers=safe)

    @server.custom_route("/icon.png", methods=["GET"])
    @server.custom_route("/favicon.ico", methods=["GET"])  # what browsers and apps ask for by themselves; the type counts, not the name
    async def show_icon(request):
        return Response(ICON.read_bytes(), media_type="image/png", headers={"Cache-Control": "public, max-age=86400"})

    @server.custom_route("/privacy", methods=["GET"])
    async def show_privacy(request):
        return HTMLResponse(privacy, headers=safe)

    @server.custom_route("/view", methods=["GET"])
    async def show_result(request):
        return HTMLResponse(result_page, headers=safe_view)

    @server.custom_route("/samples/{code}/{part}", methods=["GET"])
    async def look(request):
        """The result, one spectrum such as hsqc, or files for NMRium: spectra.zip or one kind, such as hsqc.zip. Whoever has the code may see the sample, as with the tools."""
        code, part = request.path_params["code"], request.path_params["part"]
        folder = samples.folder(code)
        if not folder or part.removesuffix(".zip") not in ("result", "spectra", *NAMES) or part == "result.zip":
            return reply({"problem": f"There is no such sample. Uploads are deleted after {DAYS} days."}, 404)
        try:
            counted.take("look", known(code))
        except limits.Reached as e:
            return reply({"problem": str(e)}, 429, {"Retry-After": str(counted.wait())})
        try:
            if part.endswith(".zip"):
                return download(folder, "" if part == "spectra.zip" else part.removesuffix(".zip"))
            work = (lambda: result.view(folder, DAYS)) if part == "result" else (lambda: result.spectrum(folder, part))
            if found := await to_thread.run_sync(work, limiter=looking):
                return Response(await to_thread.run_sync(result.small, found, limiter=looking), media_type="application/json",
                                headers=anywhere | {"Content-Encoding": "gzip", "Cache-Control": "no-store"})
        except Exception:  # damaged files, or the sample was deleted meanwhile
            logging.getLogger(__name__).exception("cannot show %s of %s", part, code)
        return reply({"problem": "This spectrum cannot be shown."}, 404)

    @server.custom_route("/samples", methods=["OPTIONS"])
    @server.custom_route("/samples/{code}", methods=["OPTIONS"])
    async def allowed(request):
        return Response(status_code=204, headers=asked)

    @server.custom_route("/samples", methods=["POST"])
    async def add(request):
        if request.headers.get("content-type") != "application/zip":
            return reply({"problem": "Please send a zip file."}, 415)
        if len(arriving) >= MOST_ARRIVING:
            return reply({"problem": "Several people are sending spectra right now. Please try again in a few minutes."}, 503)
        try:
            counted.take("upload", counted.visitor(limits.address(request, proxy)))
        except limits.Reached as e:
            return reply({"problem": str(e)}, 429, {"Retry-After": str(counted.wait())})
        arriving.add(id(request))
        with tempfile.TemporaryDirectory(prefix=".upload-", dir=samples.root) as folder:
            file = Path(folder) / "sample.zip"
            try:
                with fail_after(SENDING):
                    await receive(request, file)
                return reply(await to_thread.run_sync(samples.add, file, limiter=several), 201)
            except Refused as e:
                return reply({"problem": str(e)}, 422)
            except TimeoutError:
                return reply({"problem": f"Sending took longer than {SENDING // 60} minutes. Please try a faster connection."}, 408)
            finally:
                arriving.discard(id(request))

    @server.custom_route("/samples/{code}", methods=["DELETE"])
    async def remove(request):
        done = await to_thread.run_sync(samples.remove, request.path_params["code"])
        return reply({"removed": done}, 200 if done else 404)
