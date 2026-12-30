"""A zip file attached to the chat. The assistant's app sends it here itself, by the extension for file uploads of MCP
(https://claude.com/docs/connectors/building/files, experimental, so it can change).

The tool is called twice. The first call only names the file and gets an address to send it to. The second one, after the file has
arrived, stores the sample. Claude does this only for connectors that people add from its directory.
"""

from __future__ import annotations

import base64
import hashlib
import json
import secrets
import shutil
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any

from mcp.server.extension import Extension, ToolBinding
from mcp.shared.exceptions import MCPError
from mcp.types import ToolAnnotations
from pydantic import WithJsonSchema

from app.modules.elucidation import limits, upload

NAME = "io.modelcontextprotocol/files"
TOOL = "add_sample"
SENT_WITHIN = 1200  # seconds for the file to arrive
KEPT = 3600  # seconds until an unfinished upload is forgotten; the second call must come before
MOST_OPEN = 20  # unfinished uploads at the same time

FILE = {
    "type": "object",
    "description": f"A zip file with the Bruker folder of one sample, at most {upload.MOST_ZIP // 2**20} MB.",
    "x-mcp-file": {"accept": ["application/zip", ".zip"], "maxSize": upload.MOST_ZIP},
    "properties": {
        "id": {"type": "string", "minLength": 1, "maxLength": 128},
        "name": {"type": "string"},
        "mimeType": {"type": "string"},
        "size": {"type": "integer", "minimum": 0},
        "digest": {"type": "object", "properties": {"algorithm": {"type": "string", "const": "sha-256"}, "value": {"type": "string"}}, "required": ["algorithm", "value"]},
    },
    "required": ["id", "mimeType", "size"],
}


@dataclass
class Open:
    """An upload between the two calls."""
    arguments: dict
    folder: Path
    since: float
    started: bool = False
    arrived: bool = False

    @property
    def file(self) -> Path:
        return self.folder / "sample.zip"


def answer(text: str, wrong: bool = False) -> dict:
    return {"resultType": "complete", "content": [{"type": "text", "text": text}], "isError": wrong}


def digest_of(file: Path) -> str:
    total = hashlib.sha256()
    with file.open("rb") as source:
        while block := source.read(2**20):
            total.update(block)
    return base64.urlsafe_b64encode(total.digest()).rstrip(b"=").decode()


class Attached(Extension):
    identifier = NAME

    def __init__(self, address: str, samples: upload.Samples, counted: limits.Limits, now=time.time) -> None:
        self.address, self.samples, self.counted, self.now = address, samples, counted, now
        self.lock = threading.Lock()
        self.by_state: dict[str, Open] = {}
        self.by_token: dict[str, Open] = {}

    def settings(self) -> dict[str, Any]:
        return {"upload": {}}

    def tools(self) -> list[ToolBinding]:
        def add_sample(file: Annotated[dict, WithJsonSchema(FILE)]) -> str:
            """Stores the NMR spectra of one sample from a zip file attached to the chat, for 7 days, and returns the sample code that the other tools need."""
            raise RuntimeError("answered by intercept_tool_call")

        title = "Add spectra from an attached zip file"
        notes = ToolAnnotations(title=title, read_only_hint=False, destructive_hint=True, idempotent_hint=False, open_world_hint=False)
        return [ToolBinding(fn=add_sample, kwargs={"name": TOOL, "title": title, "annotations": notes, "structured_output": False})]

    async def intercept_tool_call(self, params, ctx, call_next):
        from anyio import to_thread

        if params.name != TOOL:
            return await call_next(ctx)
        arguments = params.arguments or {}
        if params.request_state is not None:
            return await to_thread.run_sync(self.finish, arguments, params.request_state)
        return self.begin(arguments, self.can_send(ctx))

    @staticmethod
    def can_send(ctx) -> bool:
        """Whether the app that calls says that it can send files."""
        meta = (ctx.protocol_version >= "2026-07-28" and ctx.meta) or {}
        settings = ((meta.get("io.modelcontextprotocol/clientCapabilities") or {}).get("extensions") or {}).get(NAME) or {}
        return "revision" not in settings and isinstance(settings.get("upload"), dict)

    def forget_old(self) -> None:
        for names in (self.by_state, self.by_token):
            for name in [n for n, x in names.items() if x.since < self.now() - KEPT]:
                shutil.rmtree(names.pop(name).folder, ignore_errors=True)

    def begin(self, arguments: dict, can_send: bool) -> dict:
        file = arguments.get("file")
        if not isinstance(file, dict) or not isinstance(file.get("id"), str) or not isinstance(file.get("size"), int):
            return answer("Attach a zip file with the Bruker folder of one sample.", True)
        if "data" in file:
            return answer("This tool doesn't take the content of a file in the call.", True)
        if file["size"] <= 0:
            return answer("This file is empty.", True)
        if not can_send:
            raise MCPError(-32021, f"This app can't send files to this connector. The spectra can be uploaded at {self.address} instead.",
                           {"requiredCapabilities": {"extensions": {NAME: {"upload": {}}}}})
        if file["size"] > upload.MOST_ZIP:
            return answer(f"This file is too large. At most {upload.MOST_ZIP // 2**20} MB can be sent.", True)
        with self.lock:
            self.forget_old()
            if len(self.by_state) >= MOST_OPEN:
                return answer("Several people are sending spectra right now. Try again in a few minutes.", True)
            try:
                self.counted.take("attach")
            except limits.Reached as e:
                return answer(str(e), True)
            state, token = secrets.token_urlsafe(24), secrets.token_urlsafe(32)
            self.by_state[state] = self.by_token[token] = Open(arguments, Path(tempfile.mkdtemp(prefix=".upload-", dir=self.samples.root)), self.now())
        target = {"fileId": file["id"], "url": f"{self.address}attached/{token}", "headers": {"Content-Type": "application/octet-stream"}, "credentials": "omit"}
        return {"resultType": "input_required", "requestState": state, "_meta": {NAME: {"uploads": [target]}}}

    def expected(self, token: str) -> Open | None:
        """The upload that an address belongs to. Each address takes one file, once."""
        with self.lock:
            found = self.by_token.get(token)
            if not found or found.started or found.since < self.now() - SENT_WITHIN:
                return None
            found.started = True
            return found

    def finish(self, arguments: dict, state: str) -> dict:
        with self.lock:
            self.forget_old()
            found = self.by_state.get(state)
            if not found or json.dumps(found.arguments, sort_keys=True) != json.dumps(arguments, sort_keys=True):
                raise MCPError(-32602, "This upload is not known, or it is finished. Start again with the file.")
            del self.by_state[state]  # used, whatever comes out
            self.by_token = {t: x for t, x in self.by_token.items() if x is not found}
        try:
            file = arguments["file"]
            stated = file.get("digest") or {}
            if not found.arrived or found.file.stat().st_size != file["size"] or stated and digest_of(found.file) != stated.get("value"):
                return answer("The file did not arrive completely. Try again.", True)
            return answer(json.dumps(self.samples.add(found.file)))
        except upload.Refused as e:
            return answer(str(e), True)
        finally:
            shutil.rmtree(found.folder, ignore_errors=True)


def add_route(server, attached: Attached) -> None:
    from anyio import fail_after
    from starlette.requests import ClientDisconnect
    from starlette.responses import Response

    @server.custom_route("/attached/{token}", methods=["PUT"])
    async def receive(request):
        found = attached.expected(request.path_params["token"])
        if not found:
            return Response(status_code=404)
        size = found.arguments["file"]["size"]
        try:
            with fail_after(upload.SENDING):
                await upload.receive(request, found.file, most=size)
        except (upload.Refused, TimeoutError, ClientDisconnect, OSError):  # OSError: forgotten meanwhile
            return Response(status_code=400)
        found.arrived = found.file.stat().st_size == size
        return Response(status_code=200 if found.arrived else 400)
