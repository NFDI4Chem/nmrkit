"""Signing in to the dataset browser with ORCID, or with a name and password.

A small server of its own beside `dataset browse`, which has no login. The web server in front (ops/dataset-browser/Caddyfile)
asks it about every request at /auth/check, and passes on to the browser the name that it answers. It listens on
127.0.0.1 only, because it believes that web server who has given the right password.

Everybody with an ORCID iD can sign in. They are newcomers then (see people.py), and what they save is stored under their
iD. The file of --people makes an iD a named person, under the name they had before if they had one, or shuts it out:

    0000-0002-1825-0097 alice
    0000-0001-5109-3700 -
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import hmac
import html
import json
import os
import re
import secrets
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable, Optional

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response

from app.modules.people import ORCID, is_orcid

NAME = re.compile(r"[\w.@-]{1,64}", re.A)
SHUT_OUT = "-"
DAYS = 14  # as in Nutmeg
SESSION, ATTEMPT = "__Host-nmr-session", "__Host-nmr-attempt"
ATTEMPT_SECONDS = 600
CALLBACK = "/auth/login/orcid/callback"
USER_HEADER = "X-Dataset-User"
ISSUERS = ("https://orcid.org", "https://sandbox.orcid.org")
HEADERS = {
    "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer",
    "Cross-Origin-Resource-Policy": "same-origin"}

# The address of a compound follows a #, which browsers don't send, so the page hands it on itself.
SCRIPT = "for (const a of document.querySelectorAll('a[data-next]')) a.search = '?next=' + encodeURIComponent(location.hash.slice(1));"
STYLE = """
body{margin:0;min-height:100vh;display:grid;place-items:center;background:#f9fafb;color:#111827;font:16px/1.5 system-ui,sans-serif}
main{box-sizing:border-box;width:min(24rem,calc(100vw - 2rem));padding:2rem;background:#fff;border:1px solid #e5e7eb;border-radius:.75rem;text-align:center}
h1{margin:0 0 .25rem;font-size:1.25rem}p{margin:.5rem 0 0;color:#4b5563;font-size:.875rem}
.orcid{display:flex;align-items:center;justify-content:center;gap:.5rem;margin-top:1.5rem;padding:.625rem 1rem;border:1px solid #d1d5db;border-radius:.5rem;color:#111827;font-weight:600;text-decoration:none}
.orcid:hover{background:#f3f4f6}.other{display:inline-block;margin-top:1rem;color:#0f766e;font-size:.875rem}
.problem{padding:.75rem;background:#fef2f2;border:1px solid #fecaca;border-radius:.5rem;color:#991b1b}
a:focus-visible{outline:2px solid #0f766e;outline-offset:2px}
"""
ICON = """<svg width="24" height="24" viewBox="0 0 256 256" aria-hidden="true"><circle cx="128" cy="128" r="128" fill="#a6ce39"/><g fill="#fff"><path d="M70.9 79.1h15.4v107.1H70.9z"/><path d="M108.9 79.1h41.6c39.6 0 57 28.3 57 53.6 0 27.5-21.5 53.6-56.8 53.6h-41.8V79.1zm15.4 93.3h24.5c34.9 0 42.9-26.5 42.9-39.7 0-21.5-13.7-39.7-43.7-39.7h-23.7v79.4z"/><circle cx="78.6" cy="56.8" r="10.1"/></g></svg>"""


def hashed(text: str) -> str:
    return f"'sha256-{base64.b64encode(hashlib.sha256(text.encode()).digest()).decode()}'"


CSP = f"default-src 'none'; script-src {hashed(SCRIPT)}; style-src {hashed(STYLE)}; img-src data:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"


class Signer:
    """Notes that a browser keeps for us in a cookie and cannot change."""

    def __init__(self, key: str) -> None:
        self.key = key.encode()

    def mark(self, kind: str, text: str) -> str:
        return hmac.new(self.key, f"{kind}.{text}".encode(), hashlib.sha256).hexdigest()

    def seal(self, kind: str, note: dict, seconds: int) -> str:
        text = base64.urlsafe_b64encode(json.dumps({**note, "until": int(time.time()) + seconds}).encode()).decode()
        return f"{text}.{self.mark(kind, text)}"

    def read(self, kind: str, sealed: str) -> Optional[dict]:
        text, _, mark = sealed.partition(".")
        if not hmac.compare_digest(mark.encode(), self.mark(kind, text).encode()):
            return None
        note = json.loads(base64.urlsafe_b64decode(text))
        return note if note["until"] > time.time() else None


def read_people(path: Optional[Path]) -> dict[str, str]:
    """The name for each ORCID iD that has one in the file."""
    found: dict[str, str] = {}
    if path is None or not path.is_file():
        return found
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        words = line.partition("#")[0].split()
        if not words:
            continue
        if len(words) != 2 or not is_orcid(words[0]) or not NAME.fullmatch(words[1]) or ORCID.fullmatch(words[1]) or words[0] in found:
            raise ValueError(f"{path.name}, line {number}: expected an ORCID iD, once, and a name")
        found[words[0]] = words[1]
    return found


class People:
    """The file of --people, read again when it has changed. With a mistake in it, what it said before stays valid."""

    def __init__(self, path: Optional[Path]) -> None:
        self.path = path
        self.found = read_people(path)
        self.seen = self._version()

    def _version(self) -> Optional[tuple[int, int]]:
        try:
            state = self.path.stat() if self.path else None
        except OSError:
            return None
        return state and (state.st_mtime_ns, state.st_size)

    def name(self, orcid: str) -> str:
        """The name to save under; empty for somebody who is shut out."""
        if (version := self._version()) != self.seen:
            self.seen = version
            try:
                self.found = read_people(self.path)
            except (OSError, ValueError) as error:
                print(f"not taken: {error}", file=sys.stderr, flush=True)
        name = self.found.get(orcid, orcid)
        return "" if name == SHUT_OUT else name


class Passwords:
    """The names that have a password, from the file that the web server in front uses. A session ends when its line is changed or taken out."""

    def __init__(self, path: Optional[Path], signer: Signer) -> None:
        self.path, self.signer = path, signer

    def mark(self, name: str) -> str:
        """What is noted in a session about the password; empty if there is none for this name."""
        try:
            lines = self.path.read_text(encoding="utf-8").splitlines() if self.path else []
        except OSError:
            return ""
        line = next((words for words in map(str.split, lines) if words[:1] == [name]), None)
        return self.signer.mark("password", " ".join(line))[:32] if line else ""


def ask_orcid(issuer: str, form: dict[str, str]) -> dict:
    """Exchange the code that a visitor came back with. The answer names the person, and comes from ORCID itself."""
    request = urllib.request.Request(f"{issuer}/oauth/token", urllib.parse.urlencode(form).encode(), {"Accept": "application/json"})
    with urllib.request.urlopen(request, timeout=20) as response:
        return json.loads(response.read(100_000))


def create_app(site: str, key: str, client: str = "", secret: str = "", issuer: str = ISSUERS[0], people: Optional[Path] = None, users: Optional[Path] = None,
               ask: Callable[[str, dict[str, str]], dict] = ask_orcid) -> FastAPI:
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    signer, names, callback = Signer(key), People(people), site + CALLBACK
    passwords = Passwords(users, signer)
    with_orcid = bool(client and secret)

    def keep(response: Response, cookie: str, value: str, seconds: int) -> None:
        response.set_cookie(cookie, value, max_age=seconds, path="/", secure=True, httponly=True, samesite="lax")

    def page(problem: str = "", status: int = 200) -> HTMLResponse:
        orcid = f'<a class="orcid" data-next href="/auth/login/orcid">{ICON}Sign in with ORCID</a>' if with_orcid else ""
        said = f'<p class="problem" role="alert">{html.escape(problem)}</p>' if problem else ""
        return HTMLResponse(
            f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Sign in - NMR dataset browser</title><link rel="icon" href="data:,"><style>{STYLE}</style></head>
<body><main><h1>NMR dataset browser</h1><p>Sign in to see the dataset. What you save is stored under your name or ORCID iD.</p>{said}
{orcid}<a class="other" data-next href="/auth/password">Use a name and password</a></main><script>{SCRIPT}</script></body></html>""",
            status, {"Content-Security-Policy": CSP})

    def enter(note: dict, target: str) -> RedirectResponse:
        """Only a page of the browser itself, never another address."""
        response = RedirectResponse("/#" + urllib.parse.quote(target[:300], safe="/"), 303)
        keep(response, SESSION, signer.seal("session", note, DAYS * 86400), DAYS * 86400)
        return response

    def who(request: Request) -> Optional[dict]:
        """Who is signed in: the name to save under and the one to show."""
        note = signer.read("session", request.cookies.get(SESSION, ""))
        if note is None:
            return None
        if "orcid" in note:  # looked up each time, so that a change of the file holds for those who are signed in too
            name = names.name(note["orcid"])
            return {"name": name, "shown": note["shown"], "orcid": note["orcid"]} if name else None
        mark = passwords.mark(note["name"])
        return {"name": note["name"], "shown": note["name"], "orcid": ""} if mark and mark == note["password"] else None

    @app.middleware("http")
    async def careful(request: Request, call_next):
        response = await call_next(request)
        for header, value in HEADERS.items():
            response.headers[header] = value
        return response

    @app.get("/auth/check")
    def check(request: Request):
        person = who(request)
        if person:
            return Response(headers={USER_HEADER: person["name"]})
        if request.headers.get("X-Forwarded-Method", "GET") == "GET" and "text/html" in request.headers.get("accept", ""):
            return RedirectResponse("/auth/login", 303)  # browsers keep what follows the #
        return JSONResponse({"detail": "You are signed out. Reload the page to sign in again."}, 401)

    @app.get("/auth/me")
    def me(request: Request):
        return who(request) or {}

    @app.get("/auth/login")
    def login(request: Request):
        return page()

    @app.get("/auth/login/orcid")
    def to_orcid(next: str = ""):
        if not with_orcid:
            return page("Signing in with ORCID is not set up yet.", 404)
        state = secrets.token_urlsafe(24)
        query = {"client_id": client, "response_type": "code", "scope": "openid", "redirect_uri": callback, "state": state}
        response = RedirectResponse(f"{issuer}/oauth/authorize?{urllib.parse.urlencode(query)}", 303)
        keep(response, ATTEMPT, signer.seal("attempt", {"state": state, "next": next[:300]}, ATTEMPT_SECONDS), ATTEMPT_SECONDS)
        return response

    @app.get(CALLBACK)
    def from_orcid(request: Request, code: str = "", state: str = "", error: str = ""):
        attempt = signer.read("attempt", request.cookies.get(ATTEMPT, ""))
        if not with_orcid or attempt is None or not hmac.compare_digest(attempt["state"].encode(), state.encode()):
            response = page("This sign-in has expired. Please try again.", 400)
        elif error or not code:
            response = page("ORCID did not sign you in. Please try again.", 400)
        else:
            response = finish(code, attempt["next"])
        response.delete_cookie(ATTEMPT, path="/", secure=True, httponly=True, samesite="lax")
        return response

    def finish(code: str, target: str) -> Response:
        try:
            answer = ask(issuer, {"client_id": client, "client_secret": secret, "grant_type": "authorization_code", "code": code, "redirect_uri": callback})
            orcid = str(answer["orcid"])
        except (OSError, ValueError, KeyError, TypeError) as error:  # without what was sent, which holds the secret
            print(f"ORCID did not answer as expected: {type(error).__name__} {getattr(error, 'code', '')}", file=sys.stderr, flush=True)
            return page("ORCID could not be reached or refused the sign-in. Please try again.", 502)
        if not is_orcid(orcid):
            return page("ORCID's answer could not be read. Please try again.", 502)
        if not names.name(orcid):
            return page(f"The ORCID iD {orcid} has no access to this site.", 403)
        return enter({"orcid": orcid, "shown": str(answer.get("name") or orcid)[:100]}, target)

    @app.get("/auth/password")
    def password(request: Request, next: str = ""):
        """Reached only with the right password: the web server in front has checked it, and sets the header."""
        name = request.headers.get(USER_HEADER, "")
        mark = passwords.mark(name)
        return enter({"name": name, "password": mark}, next) if mark and NAME.fullmatch(name) else page("The name or password is not right.", 403)

    @app.post("/auth/logout")
    def logout():
        response = JSONResponse({})
        response.delete_cookie(SESSION, path="/", secure=True, httponly=True, samesite="lax")
        return response

    return app


def main() -> int:
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--people", type=Path, help="file with ORCID iDs and the names they stand for")
    parser.add_argument("--users", type=Path, help="file with names and hashes of passwords, which the web server in front checks")
    a = parser.parse_args()
    for file in filter(None, [a.people, a.users]):
        if not (file.is_file() and os.access(file, os.R_OK)):
            sys.exit(f"{file} is not a file that user {os.getuid()} can read")
    site, key, issuer = os.environ.get("SITE", ""), os.environ.get("SESSION_SECRET_KEY", ""), os.environ.get("ORCID_ISSUER") or ISSUERS[0]
    if not site.startswith(("https://", "http://localhost")):
        sys.exit("SITE must be the address that people open")
    if len(key) < 32:
        sys.exit("SESSION_SECRET_KEY must have at least 32 characters, e.g. from: openssl rand -hex 32")
    if issuer not in ISSUERS:
        sys.exit(f"ORCID_ISSUER must be one of {', '.join(ISSUERS)}")
    try:
        app = create_app(site.rstrip("/"), key, os.environ.get("ORCID_CLIENT_ID", ""), os.environ.get("ORCID_CLIENT_SECRET", ""), issuer, a.people, a.users)
    except ValueError as error:
        sys.exit(str(error))
    uvicorn.run(app, host="127.0.0.1", port=a.port, access_log=False)  # its lines would hold ORCID's codes
    return 0


if __name__ == "__main__":
    sys.exit(main())
