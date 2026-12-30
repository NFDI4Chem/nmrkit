"""Tells in the log of the dataset browser which requests take long, and what the server is doing meanwhile.

A request that is stuck never finishes, so a thread of its own looks for those that are still running. It writes what every
thread is waiting for, because the cause can be in another request.
"""

from __future__ import annotations

import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SLOW = 10  # seconds
EVERY = 2  # seconds between two looks
CODE = str(Path(__file__).parent)


def say(text: str) -> None:
    print(f"{time.strftime('%H:%M:%S', time.gmtime())} slow: {text}", file=sys.stderr, flush=True)


def short(path: str) -> str:
    """Without the names of files, which can name a compound."""
    return "/".join(path.split("/")[:5])


def doing() -> str:
    """How many threads are at which place: the innermost line of the browser, and the innermost of all."""
    places = Counter()
    for number, frame in sys._current_frames().items():
        if number == threading.get_ident():
            continue
        inner, own = f"{Path(frame.f_code.co_filename).name}:{frame.f_lineno} {frame.f_code.co_name}", ""
        while frame and not own:
            if frame.f_code.co_filename.startswith(CODE):
                own = f"{Path(frame.f_code.co_filename).name}:{frame.f_lineno} {frame.f_code.co_name}"
            frame = frame.f_back
        if own:  # the others wait for work
            places[f"{own} in {inner}"] += 1
    return "; ".join(f"{count}x {place}" for place, count in places.most_common(12)) or "nothing"


class SlowRequests:
    """Middleware. `pools` are those whose queues are told, by name."""

    def __init__(self, app, pools: dict[str, ThreadPoolExecutor]):
        self.app, self.pools = app, pools
        self.running: dict[int, dict] = {}
        self.watching = threading.Lock()
        self.watched = False

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        self.watch()
        request = {"what": f"{scope['method']} {short(scope['path'])}", "began": time.monotonic(), "answering": None, "told": False}
        self.running[id(request)] = request

        async def sending(message):
            if request["answering"] is None:
                request["answering"] = time.monotonic()
            await send(message)

        try:
            await self.app(scope, receive, sending)
        finally:
            del self.running[id(request)]
            took = time.monotonic() - request["began"]
            if took >= SLOW:
                first = f"{request['answering'] - request['began']:.1f} s until the answer began" if request["answering"] else "without an answer"
                say(f"{request['what']} ended after {took:.1f} s, {first}")

    def watch(self) -> None:
        with self.watching:
            if not self.watched:
                self.watched = True
                threading.Thread(target=self.look, daemon=True, name="slow-requests").start()

    def look(self) -> None:
        while True:
            time.sleep(EVERY)
            try:
                self.tell()
            except Exception as error:  # the next look may work
                say(f"could not look: {type(error).__name__}")

    def tell(self) -> None:
        late = [r for r in list(self.running.values()) if not r["told"] and time.monotonic() - r["began"] >= SLOW]
        for request in late:
            request["told"] = True
            say(f"{request['what']} still {'sending' if request['answering'] else 'without an answer'} after {time.monotonic() - request['began']:.0f} s")
        if late:
            queues = ", ".join(f"{name} {pool._work_queue.qsize()}" for name, pool in self.pools.items())
            say(f"{len(self.running)} requests running, waiting for a free thread: {queues}. Threads: {doing()}")
