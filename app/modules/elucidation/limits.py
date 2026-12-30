"""How much one person can use the public server in a day.

There are no accounts, and assistants do not say who is asking: all of them call from the same few addresses. The code of an uploaded
sample therefore stands for the person. Calls without a code share one limit. Uploads come from the person's browser and are counted by
address. Only a keyed hash of the address is held, in memory, and the key is new every day.
"""

from __future__ import annotations

import hashlib
import ipaddress
import secrets
import threading
import time
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass


@dataclass(frozen=True)
class Most:
    """Calls per day (UTC)."""
    each: int  # for one sample, or one address for uploads
    shared: int  # for all calls without a code
    every: int  # for everybody together


MOST = {"read": Most(30, 0, 2000), "solve": Most(40, 200, 1500), "check": Most(200, 2000, 10000), "look": Most(300, 0, 20000), "upload": Most(10, 10, 200),
        "attach": Most(0, 200, 200)}  # attached files all come from the assistant's own servers
WORDS = {"read": "readings of spectra", "solve": "calculations of structures", "check": "predictions", "look": "views of results and spectra", "upload": "uploads", "attach": "attached files"}

EXAMPLE = "example"  # stands for all samples that anyone may try; no code of an upload has seven letters


class Reached(ValueError):
    """No more today; the text is for the person or the assistant."""


class Limits:
    def __init__(self, now=time.time) -> None:
        self.now = now
        self.lock = threading.Lock()
        self.day = -1
        self.counts: Counter = Counter()
        self.key = b""
        self.running: set[str] = set()

    def _today(self) -> None:
        if (day := int(self.now() // 86400)) != self.day:
            self.day, self.key = day, secrets.token_bytes(16)
            self.counts.clear()

    def wait(self) -> int:
        """Seconds until the counts start again."""
        return int(86400 - self.now() % 86400) + 1

    def take(self, kind: str, who: str = "") -> None:
        """Counts one call, or raises if there are none left. `who` is empty for calls without a code."""
        most = MOST[kind]
        with self.lock:
            self._today()
            hours = max(1, round(self.wait() / 3600))
            again = f"Try again in about {hours} hour{'s' if hours > 1 else ''}, after midnight UTC."
            if self.counts[kind, None] >= most.every:
                raise Reached(f"The server has reached its limit of {WORDS[kind]} for today. {again}")
            share = most.every // 2 if who == EXAMPLE else most.each if who else most.shared
            if self.counts[kind, who] >= share:
                if who:
                    raise Reached(f"The limit of {share} {WORDS[kind]} a day is reached{'' if kind == 'upload' else ' for this sample'}. {again}")
                raise Reached(f"The limit of {WORDS[kind]} without a sample code is reached for today. Give the code of the sample in `sample`, or: {again}")
            self.counts[kind, None] += 1
            self.counts[kind, who] += 1

    def give_back(self, kind: str, who: str = "") -> None:
        """For a call that was not carried out."""
        with self.lock:
            for key in ((kind, None), (kind, who)):
                if self.counts[key] > 0:  # none after midnight
                    self.counts[key] -= 1

    @contextmanager
    def alone(self, who: str):
        """One long calculation at a time for each sample, so that one person cannot take all places. Gives False if one is running.
        Many people can use an example at once."""
        if who == EXAMPLE:
            who = ""
        with self.lock:
            free = not who or who not in self.running
            if free and who:
                self.running.add(who)
        try:
            yield free
        finally:
            if free and who:
                with self.lock:
                    self.running.discard(who)

    def visitor(self, address: str) -> str:
        """A name for an address that cannot be turned back. A home or phone has a whole /64 of IPv6 addresses, so they count as one."""
        try:
            ip = ipaddress.ip_address(address)
        except ValueError:
            return "unknown"
        if ip.version == 6:
            ip = ip.ipv4_mapped or ipaddress.ip_network((ip, 64), strict=False).network_address
        with self.lock:
            self._today()
            return hashlib.blake2b(ip.packed, key=self.key, digest_size=16).hexdigest()


def address(request, proxy: str) -> str:
    """The visitor's address. What `X-Forwarded-For` says only counts if the request comes from our own proxy, and only its last entry:
    a visitor can write the others."""
    direct = request.client.host if request.client else ""
    if proxy and direct == proxy:
        return request.headers.get("x-forwarded-for", "").split(",")[-1].strip()
    return direct
