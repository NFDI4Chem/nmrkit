"""Signing in to the dataset browser, with a pretended ORCID."""
import asyncio
import tempfile
import unittest
import urllib.error
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from fastapi.testclient import TestClient

from app.modules.newcomer_turns import NewcomerTurns
from app.modules.people import is_newcomer, is_orcid
from app.modules.signin import CALLBACK, SESSION, USER_HEADER, Signer, create_app, read_people

SITE, KEY = "https://data.example.org", "k" * 32
ALICE, SHUT_OUT, NEW = "0000-0002-1825-0097", "0000-0001-5109-3700", "0000-0002-1694-233X"
PAGE = {"accept": "text/html"}


class Signin(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.people = Path(folder.name) / "people"
        self.people.write_text(f"# known\n{ALICE} alice\n{SHUT_OUT} -  # asked to leave\n")
        self.users = Path(folder.name) / "users"
        self.users.write_text("bob $2a$14$one\n\ncarol $2a$14$two\n")
        self.answer, self.asked = {"orcid": ALICE, "name": "Alice Example"}, []
        self.app = create_app(SITE, KEY, "APP-1", "s3cret", people=self.people, users=self.users, ask=self.ask)
        self.web = self.visitor()

    def visitor(self):
        return TestClient(self.app, base_url=SITE, follow_redirects=False)

    def ask(self, issuer, form):
        self.asked.append((issuer, form))
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer

    def start(self, web, target=""):
        return parse_qs(urlparse(web.get("/auth/login/orcid", params={"next": target}).headers["location"]).query)

    def sign_in(self, web, target=""):
        return web.get(CALLBACK, params={"code": "abc", "state": self.start(web, target)["state"][0]})

    def test_orcid(self):
        there = self.web.get("/auth/login/orcid")
        self.assertTrue(there.headers["location"].startswith("https://orcid.org/oauth/authorize?"))
        query = self.start(self.web)
        self.assertEqual((query["scope"], query["client_id"], query["redirect_uri"]), (["openid"], ["APP-1"], [SITE + CALLBACK]))
        self.assertNotIn("s3cret", there.headers["location"])
        back = self.sign_in(self.web, "check/CN9RFTBA4")
        self.assertEqual((back.status_code, back.headers["location"]), (303, "/#check/CN9RFTBA4"))
        for part in ("Secure", "HttpOnly", "SameSite=lax", "Path=/"):
            self.assertIn(part, back.headers["set-cookie"])
        self.assertEqual(self.asked[0][1]["client_secret"], "s3cret")
        self.assertEqual(self.web.get("/auth/check").headers[USER_HEADER], "alice")
        self.assertEqual(self.web.get("/auth/me").json(), {"name": "alice", "shown": "Alice Example", "orcid": ALICE})
        self.web.post("/auth/logout")
        self.assertEqual(self.web.get("/auth/check").status_code, 401)

    def test_anybody_with_an_orcid_id(self):
        self.answer = {"orcid": NEW, "name": None}
        self.sign_in(self.web)
        self.assertEqual(self.web.get("/auth/check").headers[USER_HEADER], NEW)
        self.people.write_text(f"{NEW} -\n# shut out later\n")
        self.assertEqual(self.web.get("/auth/check").status_code, 401)

    def test_shut_out(self):
        self.answer = {"orcid": SHUT_OUT}
        self.assertEqual(self.sign_in(self.web).status_code, 403)
        self.assertEqual(self.web.get("/auth/check").status_code, 401)

    def test_only_who_started_can_come_back(self):
        state = self.start(self.web)["state"][0]
        self.assertEqual(self.visitor().get(CALLBACK, params={"code": "abc", "state": state}).status_code, 400)
        self.assertEqual(self.web.get(CALLBACK, params={"code": "abc", "state": "other"}).status_code, 400)
        self.assertEqual(self.web.get(CALLBACK, params={"code": "abc", "state": state}).status_code, 400)  # one try each
        self.assertEqual(self.asked, [])

    def test_orcid_fails(self):
        for self.answer in (urllib.error.HTTPError("u", 400, "s3cret", {}, None), {"orcid": "alice"}, {}, []):
            back = self.sign_in(self.web)
            self.assertEqual(back.status_code, 502)
            self.assertNotIn("s3cret", back.text)
        back = self.web.get(CALLBACK, params={"error": "access_denied", "state": self.start(self.web)["state"][0]})
        self.assertEqual(back.status_code, 400)

    def test_target_stays_on_the_site(self):
        self.assertEqual(self.sign_in(self.web, "https://evil.example/\r\nx: y").headers["location"], "/#https%3A//evil.example/%0D%0Ax%3A%20y")

    def test_forged_cookies(self):
        good = Signer(KEY).seal("session", {"orcid": ALICE, "shown": "A"}, 60)
        text, _, mark = good.partition(".")
        bad = ["x", "", ".", f"{text}.", f"{text}x.{mark}", Signer("other" * 8).seal("session", {"orcid": ALICE, "shown": "A"}, 60),
               Signer(KEY).seal("attempt", {"orcid": ALICE, "shown": "A"}, 60), Signer(KEY).seal("session", {"orcid": ALICE, "shown": "A"}, -1)]
        for cookie, status in [(good, 200), *((b, 401) for b in bad)]:
            self.assertEqual(self.visitor().get("/auth/check", headers={"cookie": f"{SESSION}={cookie}"}).status_code, status, cookie)

    def test_password(self):
        back = self.web.get("/auth/password", params={"next": "check"}, headers={USER_HEADER: "bob"})
        self.assertEqual(back.headers["location"], "/#check")
        self.assertEqual(self.web.get("/auth/check").headers[USER_HEADER], "bob")
        self.assertEqual(self.visitor().get("/auth/password").status_code, 403)
        self.assertEqual(self.visitor().get("/auth/password", headers={USER_HEADER: "mallory"}).status_code, 403)
        for line, status in (("bob $2a$14$one", 200), ("bob $2a$14$new", 401), ("carol $2a$14$two", 401)):
            self.users.write_text(line)
            self.assertEqual(self.web.get("/auth/check").status_code, status, line)

    def test_pages_lead_to_the_sign_in(self):
        self.assertEqual(self.web.get("/auth/check", headers=PAGE).headers["location"], "/auth/login")
        self.assertEqual(self.web.get("/auth/check", headers={**PAGE, "X-Forwarded-Method": "PUT"}).status_code, 401)
        self.assertIn("Sign in with ORCID", self.web.get("/auth/login").text)
        without = TestClient(create_app(SITE, KEY), base_url=SITE)
        self.assertNotIn("Sign in with ORCID", without.get("/auth/login").text)
        self.assertEqual(without.get("/auth/login/orcid").status_code, 404)

    def test_people(self):
        for text in ("alice", "0000-0002-1825-0098 alice", f"{ALICE} {NEW}", f"{ALICE} a\n{ALICE} b", f"{ALICE} a b"):
            self.people.write_text(text)
            with self.assertRaises(ValueError):
                read_people(self.people)
        self.assertTrue(is_orcid(NEW) and is_newcomer(NEW))
        self.assertFalse(is_newcomer("alice") or is_newcomer(""))


class Turns(unittest.IsolatedAsyncioTestCase):
    async def test_newcomers_wait_for_their_turn(self):
        running, most, go = [], [], asyncio.Event()

        async def work(scope, receive, send):
            running.append(1)
            most.append(len(running))
            await go.wait()
            running.pop()

        said = []

        async def send(message):
            said.append(message.get("status"))

        turns = NewcomerTurns(work, "X-User", {"/api/predict"})

        def ask(who, path="/api/predict"):
            return asyncio.create_task(turns({"type": "http", "path": path, "headers": [(b"x-user", who.encode())]}, None, send))

        tasks = [ask(NEW) for _ in range(5)] + [ask(ALICE)]
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        self.assertEqual((len(running), [s for s in said if s]), (2, [429]))
        tasks += [ask("bob"), ask(NEW, "/api/votes")]
        await asyncio.sleep(0)
        self.assertEqual(len(running), 4)
        go.set()
        await asyncio.gather(*tasks)
        self.assertEqual((len(most), turns.asked), (7, {}))


if __name__ == "__main__":
    unittest.main()
