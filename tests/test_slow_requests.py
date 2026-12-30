import contextlib
import io
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest import mock

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.modules import slow_requests


class Slow(unittest.TestCase):
    def test_tells_of_a_request_while_it_is_stuck(self):
        go_on, pool, app = threading.Event(), ThreadPoolExecutor(1), FastAPI()

        @app.get("/api/samples/{sid}/files/{name}")
        def file(sid: str, name: str):
            go_on.wait(10)
            return name

        @app.get("/quick")
        def quick():
            return "done"

        app.add_middleware(slow_requests.SlowRequests, pools={"files": pool})
        pool.submit(go_on.wait, 10)
        pool.submit(go_on.wait, 10)
        log = io.StringIO()
        with mock.patch.multiple(slow_requests, SLOW=0.3, EVERY=0.05, CODE=__file__), contextlib.redirect_stderr(log), TestClient(app) as client, ThreadPoolExecutor(1) as person:
            self.assertEqual(client.get("/quick").json(), "done")
            answer = person.submit(client.get, "/api/samples/N1/files/menthol.sdf")
            until = time.monotonic() + 5
            while "Threads" not in log.getvalue() and time.monotonic() < until:
                time.sleep(0.05)
            stuck = log.getvalue()
            go_on.set()
            self.assertEqual(answer.result(5).json(), "menthol.sdf")
        self.assertIn("GET /api/samples/N1/files still without an answer after", stuck)
        self.assertIn("waiting for a free thread: files 1", stuck)
        self.assertRegex(stuck, r"test_slow_requests.py:\d+ file in threading.py")
        self.assertIn("GET /api/samples/N1/files ended after", log.getvalue())
        self.assertNotIn("menthol", log.getvalue())
        self.assertNotIn("quick", log.getvalue())
