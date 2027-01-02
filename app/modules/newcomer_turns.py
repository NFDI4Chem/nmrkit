"""Calculations for people whom nobody knows wait for their turn, so that they never take the whole server."""
from __future__ import annotations

import asyncio
from collections import Counter

from fastapi.responses import JSONResponse

from app.modules.people import is_newcomer

AT_ONCE = 2  # calculations for all newcomers together
WAITING = 4  # of one newcomer, with the one that runs


class NewcomerTurns:
    """`paths` are the addresses behind which something is calculated, `header` the one that names the person."""

    def __init__(self, app, header: str, paths: set[str]) -> None:
        self.app, self.header, self.paths = app, header.lower().encode(), paths
        self.turn = asyncio.Semaphore(AT_ONCE)
        self.asked: Counter = Counter()

    async def __call__(self, scope, receive, send) -> None:
        who = ""
        if self.header and scope["type"] == "http" and scope["path"] in self.paths:
            who = dict(scope["headers"]).get(self.header, b"").decode("latin-1").strip()
        if not is_newcomer(who):
            return await self.app(scope, receive, send)
        if self.asked[who] >= WAITING:
            return await JSONResponse({"detail": "Your earlier calculations are still running. Please try again in a moment."}, 429)(scope, receive, send)
        self.asked[who] += 1
        try:
            async with self.turn:
                await self.app(scope, receive, send)
        finally:
            self.asked[who] -= 1
            if not self.asked[who]:
                del self.asked[who]
