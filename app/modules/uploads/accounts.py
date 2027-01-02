"""The nmrXiv accounts that people connected, so that they do it once.

A token lets its owner publish in somebody's name. So the file with the tokens is encrypted, and its key lies in another
place than the uploads: a copy of the uploads alone gives nobody a token. Who controls this server can read both.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import secrets
import threading
import time
from pathlib import Path

try:
    from cryptography.fernet import Fernet, InvalidToken
except ImportError:  # then they are only in memory, and a person connects again after a restart
    Fernet = None

MINUTES = 15  # to sign in to nmrXiv and come back
log = logging.getLogger(__name__)


def write_private(file: Path, content: bytes) -> None:
    file.parent.mkdir(parents=True, exist_ok=True)
    unfinished = file.with_name(file.name + ".part")
    unfinished.unlink(missing_ok=True)
    with os.fdopen(os.open(unfinished, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as out:
        out.write(content)
    unfinished.replace(file)


class Accounts:
    """By person: the token, the name in nmrXiv, and the address of the nmrXiv that it is for."""

    def __init__(self, address: str = "", file: Path | None = None, key: Path | None = None):
        self.address, self.file = address, file if Fernet and key else None
        self.lock = threading.Lock()
        self.all: dict[str, dict] = {}
        self.leaving: dict[str, dict] = {}  # who is on the way to nmrXiv
        if self.file:
            try:
                if not key.exists():
                    write_private(key, Fernet.generate_key())
                self.box = Fernet(key.read_bytes())
                self.all = json.loads(self.box.decrypt(self.file.read_bytes())) if self.file.exists() else {}
            except (OSError, ValueError, InvalidToken):
                log.exception("the connected nmrXiv accounts cannot be read, so people have to connect again")
                if not hasattr(self, "box"):
                    self.file = None

    def _save(self) -> None:
        if self.file:
            try:
                write_private(self.file, self.box.encrypt(json.dumps(self.all).encode()))
            except OSError:
                log.exception("the connected nmrXiv accounts were not saved")

    def get(self, person: str) -> tuple[str, str]:
        """Token and name. Empty if there is none for this nmrXiv: a test site has its own accounts."""
        found = self.all.get(person, {})
        return (found["token"], found["name"]) if found.get("address") == self.address else ("", "")

    def put(self, person: str, token: str, name: str) -> None:
        with self.lock:
            self.all[person] = {"token": token, "name": name, "address": self.address}
            self._save()

    def remove(self, person: str) -> None:
        with self.lock:
            if self.all.pop(person, None):
                self._save()

    # Connecting by signing in to nmrXiv

    def leave(self, person: str, back: str) -> tuple[str, str]:
        """What goes with the person to nmrXiv: a word by which they are known when they come back, and the hash of a secret that stays here."""
        state, verifier = secrets.token_urlsafe(24), secrets.token_urlsafe(48)
        self.leaving[person] = {"state": state, "verifier": verifier, "back": back, "at": time.monotonic()}
        return state, base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).decode().rstrip("=")

    def come_back(self, person: str, state: str) -> tuple[str, str]:
        """The secret and the page where the person was. The secret is empty if they did not leave from here, or too long ago."""
        found = self.leaving.pop(person, None)
        if not found or not secrets.compare_digest(found["state"].encode(), state.encode()):
            return "", ""
        return (found["verifier"] if time.monotonic() - found["at"] < MINUTES * 60 else ""), found["back"]
