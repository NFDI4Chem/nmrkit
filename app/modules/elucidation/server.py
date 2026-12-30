"""The elucidation tools as a connector (MCP server) for Claude, ChatGPT and other assistants.

    python -m app.modules.elucidation.server --table cumulative.sqlt --samples folder

It only answers this computer, or with --host and --proxy also the web server in front of it, see docs/src/modules/elucidation.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import threading
from base64 import b64encode
from pathlib import Path
from typing import Annotated
from urllib.parse import urlsplit

import uvicorn
from mcp.server import MCPServer
from mcp.server.apps import APP_MIME_TYPE, Apps, ResourceCsp
from mcp.server.request_state import RequestStateSecurity
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import CallToolResult, Icon, TextContent, ToolAnnotations
from pydantic import Field

from app.modules.elucidation import attached, limits, raw, solver, spectra, upload

AT_ONCE = 2  # LSD runs and readings of spectra; the others wait
WAIT = 60  # seconds in the queue
MOST_WAITING = 10  # calls in the queue
SECONDS = 60  # for LSD; an assistant gives up after about 4 minutes
MOST_SMILES = 300  # characters

GUIDE = """How a structure is found with these tools

1. read_spectra gives the carbons with their type, the protons on them, and the HMBC and COSY correlations.
2. Settle the carbons. The count must equal the formula: a tall line can be two equivalent carbons, a small extra line can be an
   impurity. CH or CH3 is decided by the integrals (H) of proton_signals. H left over sit on O or N.
3. Settle the double bonds. sp2: usually 100 to 220 ppm. 190 to 220 ppm: aldehyde or ketone; 155 to 185: acid, ester, amide, or
   aromatic C-O. Each C=O makes one O hyb 2. The number of atoms with hyb 2 is even.
4. solve_structure, first with the strong HMBC peaks (height 10 or more). HMBC shows carbons two or three bonds from the proton.
   In aromatic rings and at double bonds four bonds occur, mostly as weak peaks.
5. No structure: some peak is false or longer than three bonds, or an atom is wrong. Overlapping protons give false peaks. Keep only
   the HMBC peaks of height 20 or more, then 30 or more. After that try long_range_allowed 1 or 2. Too many structures: add weaker peaks, COSY pairs or groups that are certain.
   Equal phenyl or other certain aromatic rings belong in aromatic_rings.
6. The structures are ranked by predicted 13C shifts. A low misfit and no carbon in `off` speak for a structure. If the second one
   is less than about 3 behind in misfit, the shifts do not decide between them: compare the correlations.
7. Look at what the first structure leaves unexplained: correlations left out, carbons in `off`, splitting of the protons.

Give the code of the sample in `sample` with solve_structure and check_structure too: calls without it share a small daily limit.

What it cannot say: stereochemistry, and whether the formula is right. A result is a proposal. Name the other candidates, and say how
sure it is."""


Sample = Annotated[str, Field(pattern=r"^([A-Za-z0-9]{4,40})?$", description="code of the sample; calls without one share a daily limit")]


class Boxes(Apps):
    def settings(self) -> dict:
        """The library leaves this empty. It was the reason why Claude drew no box for others (github.com/anthropics/claude-ai-mcp/issues/165)."""
        return {"mimeTypes": [APP_MIME_TYPE]}


def upload_box(address: str, computes: ToolAnnotations) -> Apps:
    """The tool that shows a box for the spectra in the chat (MCP Apps). The box sends them to this server itself, past the assistant."""
    apps = Boxes()
    public = urlsplit(address)
    page = upload.filled("panel.html", address)
    box = f"ui://nmr-elucidation/upload-{hashlib.sha256(page.encode()).hexdigest()[:8]}.html"  # apps keep a page by its address, so a new page needs a new one
    linked = {"ui/resourceUri": box}  # the older place for the link, which some apps still read
    for uri in (box, "ui://nmr-elucidation/upload.html"):  # the second one for chats that started with the first version
        apps.add_html_resource(uri, page, title="Upload NMR spectra", csp=ResourceCsp(connect_domains=[f"{public.scheme}://{public.netloc}"]), prefers_border=True)
    title = "Upload NMR spectra"

    @apps.tool(resource_uri=box, meta=linked, name="upload_spectra", title=title, annotations=computes.model_copy(update={"title": title}), structured_output=False)
    def upload_spectra(formula: Annotated[str, Field(max_length=60, description="molecular formula, if the person has already given it")] = "") -> CallToolResult:
        """Shows a box in the chat where the person uploads the NMR spectra of a sample. Use it when there is no sample code yet."""
        text = ("A box for the spectra should now appear in the chat; you can't see whether it did. Ask the person in one or two sentences to choose the zip file or folder there, "
                f"or, if there is no box, to upload at {address} and paste the code here. Then end your answer. The next message brings the sample code and the formula; "
                "then start with guide and read_spectra.")
        return CallToolResult(content=[TextContent(type="text", text=text)], _meta={"ui": {"resourceUri": box}, **linked})

    return apps


class InPlace:
    """Writes the schema of a parameter where it is used. Pydantic only refers to it, and Claude's directory then finds no type."""

    def __get_pydantic_json_schema__(self, core_schema, handler):
        return dict(handler.resolve_ref_schema(handler(core_schema)))


def build(folder: Path, predictor, seconds: int = SECONDS, address: str = "", proxy: str = "", stated: dict[str, str] | None = None, files: bool = False) -> MCPServer:
    """`proxy` is the address of the web server in front, if there is one; `stated` is what the operator says in the privacy notice.
    `files` offers the tool for files attached to the chat."""
    samples = upload.Samples(folder)
    samples.keep_clean()
    computes = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False)
    about = "Reads NMR spectra, generates all structures that fit the correlations, and ranks them by predicted 13C shifts. The tool `guide` explains the steps."
    if address:
        about += " A person who has spectra but no sample code uploads them in the box that `upload_spectra` shows in the chat."
    if files:
        about += " A zip file attached to the chat is stored with `add_sample`."
    counted = limits.Limits()
    extensions = [upload_box(address, computes)] if address else []
    if files:
        extensions.append(attached.Attached(address, samples, counted))
    server = MCPServer("nmr-elucidation", title="NMR structure elucidation", instructions=about, log_level="WARNING", extensions=extensions,
                       icons=[Icon(src=f"data:image/png;base64,{b64encode(upload.ICON.read_bytes()).decode()}", mime_type="image/png", sizes=["96x96"])],
                       request_state_security=RequestStateSecurity.ephemeral(ttl=attached.KEPT))
    places = threading.BoundedSemaphore(AT_ONCE)
    queue = threading.BoundedSemaphore(AT_ONCE + MOST_WAITING)

    def tool(name: str, title: str):
        return server.tool(name=name, title=title, annotations=computes.model_copy(update={"title": title}), structured_output=False)

    def known(sample: str) -> str:
        """Who a call counts for: a code that does not exist counts as none. Samples that were not uploaded are examples for everybody."""
        folder = samples.folder(sample) if sample else None
        return "" if not folder else sample if (folder / "uploaded").exists() else limits.EXAMPLE

    def limited(kind: str, who: str, work) -> dict:
        """Counts the call and waits for a place. A call that could not start is not counted."""
        busy = {"status": "busy", "next": "Other calculations are running. Try again in a minute."}
        try:
            counted.take(kind, who)
        except limits.Reached as e:
            return {"status": "limit reached", "next": str(e)}
        done = False
        try:
            with counted.alone(who) as free:
                if not free:
                    return {"status": "busy", "next": "Another calculation for this sample is running. Wait for its answer."}
                if not queue.acquire(blocking=False):
                    return busy
                try:
                    if not places.acquire(timeout=WAIT):
                        return busy
                    try:
                        answer = work()
                        done = True
                        return answer
                    finally:
                        places.release()
                finally:
                    queue.release()
        finally:
            if not done:
                counted.give_back(kind, who)

    @tool("guide", "How to find a structure")
    def guide() -> str:
        """The steps from spectra to a structure with these tools, and what the results can and cannot say."""
        return GUIDE + (f"\n\nNo code yet: upload_spectra shows a box for the spectra in the chat. The same can be done at {address}." if address else "") + (
            " A zip file attached to the chat: add_sample." if files else "")

    @tool("read_spectra", "Read the spectra of a sample")
    def read_spectra(
        sample: Annotated[str, Field(pattern=r"^[A-Za-z0-9]{4,40}$", description="code of the sample")],
        formula: Annotated[str, Field(max_length=60, description="molecular formula, such as C8H10O2")],
    ) -> dict:
        """Peak picking of the 1D and 2D spectra of a sample: carbons with their type, protons, HMBC and COSY correlations."""
        unknown = {"problem": f"There is no sample with this code. Uploads are deleted after {upload.DAYS} days." + (" For a new upload, call upload_spectra." if address else "")}
        folder = samples.folder(sample)
        if not folder:
            return unknown

        def read() -> dict:
            raw.process(folder)  # for samples that came before this server could do it, or were put here by hand
            return spectra.read(folder, formula) if folder.exists() else unknown  # it can be deleted meanwhile

        try:
            return limited("read", known(sample), read)
        except ValueError as e:
            return {"problem": str(e)}
        except Exception:  # damaged files; the message could name folders of the server
            logging.getLogger(__name__).exception("cannot read %s", sample)
            return {"problem": "The spectra of this sample cannot be read. A file may be damaged or missing, such as fid or ser."}

    @tool("solve_structure", "Generate and rank structures")
    def solve_structure(
        problem: Annotated[solver.Problem, InPlace(), Field(description="formula, atoms and correlations")],
        sample: Sample = "",
    ) -> dict:
        """All structures that fit the atoms and correlations (structure generator LSD), ranked by predicted 13C shifts. Mistakes in the input come back in words."""
        try:
            return limited("solve", known(sample), lambda: solver.solve(problem, predictor, seconds))
        except ValueError as e:
            return {"status": "not run", "problems": [str(e)]}

    @tool("check_structure", "Predict 13C shifts of a structure")
    def check_structure(
        smiles: Annotated[str, Field(max_length=MOST_SMILES, description="structure as SMILES, such as CCOC(C)=O")],
        peaks: Annotated[list[Annotated[float, Field(ge=-20, le=250)]], Field(max_length=100, description="measured 13C shifts to compare with; empty for the prediction alone")] = [],
        sample: Sample = "",
    ) -> dict:
        """Predicted 13C shifts of a structure from a table of measured shifts, with their usual error, and compared with measured peaks if given."""
        try:
            counted.take("check", known(sample))
        except limits.Reached as e:
            return {"status": "limit reached", "next": str(e)}
        return solver.check(smiles, peaks, predictor)

    upload.add_routes(server, samples, counted, proxy, stated)
    if files:
        attached.add_route(server, extensions[-1])
    return server


def only_from(proxy: str, app):
    """Docker opens ports past the firewall, so everybody but the web server in front and this computer is turned away here."""
    async def checked(scope, receive, send):
        if scope["type"] == "http" and scope["client"][0] not in (proxy, "127.0.0.1", "::1"):
            await send({"type": "http.response.start", "status": 403, "headers": []})
            await send({"type": "http.response.body", "body": b""})
            return
        await app(scope, receive, send)

    return checked


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--table", type=Path, required=True, help="the file cumulative.sqlt that `hose cumulative` writes")
    parser.add_argument("--samples", type=Path, required=True, help="folder with one folder of Bruker experiments for each sample code")
    parser.add_argument("--port", type=int, default=8790)
    parser.add_argument("--address", help="public address of the upload page, such as https://example.org/")
    parser.add_argument("--host", default="127.0.0.1", help="where to listen; anything but 127.0.0.1 needs --proxy")
    parser.add_argument("--proxy", default="", help="IP address from which the web server in front sends requests; only it is answered and may say who the visitor is")
    parser.add_argument("--notice", type=Path, help=f"JSON file for the privacy notice with {', '.join(upload.TO_STATE)}; a draft without it")
    parser.add_argument("--files", action="store_true", default=os.environ.get("FILES") == "yes",
                        help="offer add_sample for files attached to the chat (or set FILES=yes); Claude only sends files to connectors that people add from its directory")
    args = parser.parse_args()
    if args.host != "127.0.0.1" and not args.proxy:
        parser.error("--host needs --proxy")
    args.samples.mkdir(parents=True, exist_ok=True)
    address = args.address or f"http://127.0.0.1:{args.port}/"
    public = urlsplit(address)
    if public.scheme not in ("http", "https") or not public.netloc:
        parser.error("--address must start with https://")
    hosts = [public.netloc, f"127.0.0.1:{args.port}", f"localhost:{args.port}"]
    security = TransportSecuritySettings(allowed_hosts=hosts, allowed_origins=[f"{public.scheme}://{public.netloc}", *(f"http://{h}" for h in hosts[1:])])
    stated = json.loads(args.notice.read_text(encoding="utf-8")) if args.notice else {}
    app = build(args.samples, solver.TablePredictor(args.table), address=address, proxy=args.proxy, stated=stated, files=args.files).streamable_http_app(
        stateless_http=True, json_response=True, transport_security=security, host=args.host)
    # without access log: it would hold addresses. proxy_headers would replace the address that only_from needs.
    uvicorn.run(only_from(args.proxy, app), host=args.host, port=args.port, access_log=False, proxy_headers=False, log_level="warning")


if __name__ == "__main__":
    main()
