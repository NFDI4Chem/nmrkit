"""The server behind `dataset browse`, tested on a made-up dataset."""
import gzip
import hashlib
import io
import json
import os
import sqlite3
import tempfile
import threading
import time
import unittest
from unittest import mock
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi.testclient import TestClient
from rdkit import Chem
from rdkit.Chem import rdDepictor

from app.modules.compound_search import CompoundSearch
from app.modules import compound_assignments, shift_prediction
from app.modules.dataset.common import UsageError
from app.modules.dataset_browser import AT_ONCE, BucketStore, FolderStore, create_app, make_ready
from app.modules.hose.combined import Weights
from app.modules.shift_prediction import ShiftPrediction, with_hydrogens

SID, OTHER = "N2345678A", "N2345678B"
HERE = {"origin": "http://localhost:8765"}
DATASET = {
    "standardised/index.csv": f"\ufeffid,experiments,nuclei\n{SID},1,1H\n{OTHER},1,1H\n",
    f"standardised/{SID}/bagit.txt": "BagIt-Version: 1.0\n",
    f"standardised/{SID}/data/{SID}/1/fid": "signal",
    "original/index.csv": "\ufeffid,source,source_path,compound_name,cas,licence,credit\n"
                          f"{SID},lab,/home/someone,menthol,89-78-1,CC0,Ada\n",
    "original/compounds.csv": f"\ufeffcompound_id,name,cas,sample_ids\nC2345678A,menthol,89-78-1,{SID}\n",
    "original/compound-samples.csv": f"\ufeffcompound_id,sample_id,source,note\nC2345678A,{SID},lab,\n,{OTHER},lab,mentions menthol\n",
    f"original/{SID}/source.json": "secret",
}


class FakeS3:
    """The calls the browser makes, on a dictionary."""

    class exceptions:
        class ClientError(Exception):
            response = {"Error": {"Code": "404"}}

        class NoSuchKey(ClientError):
            pass

    def __init__(self, files):
        self.files = files

    def get_paginator(self, _):
        return self

    def paginate(self, Bucket, Prefix):
        yield {"Contents": [{"Key": k, "Size": len(v), "ETag": '""'} for k, v in self.files.items() if k.startswith(Prefix)]}

    def head_object(self, Bucket, Key):
        if Key not in self.files:
            raise self.exceptions.ClientError
        return {"ETag": hashlib.md5(self.files[Key]).hexdigest()}

    def get_object(self, Bucket, Key):
        if Key not in self.files:
            raise self.exceptions.NoSuchKey
        body = io.BytesIO(self.files[Key])
        body.iter_chunks = lambda size: iter(lambda: body.read(size), b"")
        return {"ContentLength": len(self.files[Key]), "Body": body, "ETag": hashlib.md5(self.files[Key]).hexdigest()}

    def put_object(self, Bucket, Key, Body, ContentType, IfMatch=None, IfNoneMatch=None):
        self.files[Key] = Body


class BrowserTest(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name) / "root"
        for name, text in DATASET.items():
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        self.web = Path(work.name) / "web"
        self.web.mkdir()
        (self.web / "index.html").write_text("<p>app</p>")
        self.client = self.serve(FolderStore(self.root))

    def serve(self, store):
        return TestClient(create_app(store, "Ada", self.web), base_url="http://localhost:8765", raise_server_exceptions=False)

    def save(self, revision=0, sid=SID, headers=HERE, **fields):
        return self.client.put(f"/api/samples/{sid}/metadata", json={"revision": revision, "fields": fields}, headers=headers)

    def test_opens_while_the_storage_is_slow_with_files(self):
        store, go_on, waiting = FolderStore(self.root), threading.Event(), threading.Semaphore(0)
        self.addCleanup(go_on.set)
        opened = store.open

        def slow(key):
            if key.startswith("standardised/N"):
                waiting.release()
                go_on.wait(20)
            return opened(key)

        store.open = slow
        served = self.serve(store)
        paths = [f"{SID}/data/{SID}/1/fid"] * AT_ONCE
        with ThreadPoolExecutor(2) as people:
            files = people.submit(served.post, "/api/files", json={"paths": paths}, headers=HERE)
            for _ in range(AT_ONCE):
                self.assertTrue(waiting.acquire(timeout=5))
            settings = people.submit(served.get, "/api/settings")
            try:
                self.assertEqual(settings.result(timeout=5).status_code, 200)
            finally:
                go_on.set()
            self.assertEqual(files.result(timeout=20).status_code, 200)

    def test_names_compounds_only_when_asked(self):
        samples, groups = self.client.get("/api/samples"), self.client.get("/api/groups")
        self.assertEqual([(s["id"], s["collection"]) for s in samples.json()], [(SID, "lab"), (OTHER, "")])
        self.assertEqual([s["licence"] for s in samples.json()], ["CC0", ""])
        self.assertEqual([(g["compound"], g["sample"]) for g in groups.json()], [("C2345678A", SID), ("", OTHER)])
        self.assertNotIn("menthol", samples.text + groups.text)
        answers = self.client.get("/api/answers")
        self.assertEqual(answers.json()["samples"][SID]["compound_name"], "menthol")
        self.assertEqual(answers.json()["compounds"]["C2345678A"]["cas"], "89-78-1")
        self.assertNotIn("someone", answers.text)

    def test_new_samples(self):
        # The date of the import is told only from the start on; what was there before is not news.
        for day, told in (("2026-12-27", None), ("2026-12-31", "2026-12-31")):
            (self.root / "original/index.csv").write_text(f"id,source,added\n{SID},lab,{day}\n", encoding="utf-8")
            (self.root / "original/compound-samples.csv").write_text(
                f"compound_id,sample_id,source,identified\nC2345678A,{SID},lab,{day}\n", encoding="utf-8")
            client = self.serve(FolderStore(self.root))
            self.assertEqual(client.get("/api/samples").json()[0].get("added"), told)
            self.assertEqual(client.get("/api/groups").json()[0].get("identified"), told)

    def test_gives_the_scores_of_the_quick_check(self):
        signals = [{"atoms": [2, 3], "observed": 20.0, "predicted": 19.0, "status": "good", "match": "match", "hose": "C-3", "spheres": 4}]
        carbon = {"moved": 0, "solvent": "CDCl3", "verdict": "fits", "reason": "", "mean_deviation": 1.0, "unexplained": [], "signals": signals,
                  "score": 9, "counts": {"match": 2}}
        authors = {"result": "review", "rows": [{"nucleus": "13C", "atoms": [2], "shift": 20.0}], "issues": [],
                   "swaps": [{"nucleus": "13C", "atoms": [[2], [3, 4]], "gain": 5.0}]}
        report = {"verdict": "fits", "molfile": "any", "method": {"name": "table"},
                  "samples": [{"sample_id": SID, "verdict": "fits", "notes": [], "13C": carbon, "assignment_check": authors}]}
        check = compound_assignments.assessment(report, {})
        self.assertEqual((check["method"], check["samples"][0]["results"][0]["score"]), ({"name": "table"}, 9))
        self.assertEqual(check["samples"][0]["authors"]["rows"][0]["atoms"], [1])  # counted from 0 here
        self.assertEqual(check["samples"][0]["authors"]["swaps"][0]["atoms"], [[1], [2, 3]])
        found = compound_assignments.assignments(report, [], {})["signals"][0]
        self.assertEqual((found["match"], found["hose"], found["spheres"]), ("match", "C-3", 4))

    def test_works_without_a_compound_table(self):
        (self.root / "original" / "compounds.csv").unlink()
        (self.root / "original" / "compound-samples.csv").unlink()
        self.assertEqual(self.client.get("/api/groups").json(), [])
        self.assertEqual(self.client.get("/api/answers").json()["compounds"], {})

    def test_serves_the_files_of_a_bag_and_nothing_else(self):
        listed = self.client.post("/api/bags", json={"samples": [SID, OTHER]}, headers=HERE).json()
        self.assertEqual({sid: sorted(f["path"] for f in files) for sid, files in listed.items()}, {SID: ["bagit.txt", f"data/{SID}/1/fid"], OTHER: []})
        self.assertEqual(self.client.post("/api/bags", json={"samples": ["index.csv"]}, headers=HERE).status_code, 422)
        self.assertEqual(self.client.get(f"/api/samples/{SID}/files/data/{SID}/1/fid").content, b"signal")
        for path in ("missing", "data", f"%2e%2e/%2e%2e/original/{SID}/source.json", f"..%5c..%5coriginal/{SID}/source.json"):
            self.assertEqual(self.client.get(f"/api/samples/{SID}/files/{path}").status_code, 404, path)

    def test_gives_the_peaks_of_the_atoms(self):
        self.assertEqual(self.client.get("/api/compounds/C2345678A/assignments").json(), {"molfile": "", "signals": [], "check": None, "groups": [], "users": []})
        self.assertEqual(self.client.get("/api/compounds/index/assignments").status_code, 422)
        mol = Chem.MolFromSmiles("COc1ccccc1")
        rdDepictor.Compute2DCoords(mol)
        carbon = {"moved": 1.5, "peaks": [161.1, 31.5], "solvent": "CDCl3", "verdict": "fits", "reason": "", "mean_deviation": 1.1,
                  "unexplained": [31.5], "signals": [
                      {"atoms": [3], "observed": 161.1, "predicted": 160.0, "status": "good"},
                      {"atoms": [1], "observed": None, "predicted": 55.0, "status": "not found"}]}
        report = {"smiles": "", "inchikey": Chem.MolToInchiKey(mol), "molfile": Chem.MolToMolBlock(mol), "verdict": "fits",
                  "samples": [{"sample_id": SID, "verdict": "fits", "notes": [], "13C": carbon}]}
        path = self.root / "quickcheck/reports/C2345678A.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(report))
        (self.root / "hose").mkdir()
        (self.root / "hose/shifts.csv.gz").write_bytes(gzip.compress(
            f"compound_id,sample_id,origin,nucleus,atom,shift\nC2345678A,{SID},author,13C,3,113.9\n"
            f"C2345678A,{SID},automatic,13C,0,55.1\n".encode()))
        found = self.serve(FolderStore(self.root)).get("/api/compounds/C2345678A/assignments").json()
        self.assertEqual(found["molfile"], report["molfile"])
        self.assertEqual([s.get("off") for s in found["signals"]], [1.1, None, None])
        self.assertEqual(found["check"]["samples"][0]["results"][0]["unexplained"], [30.0])
        self.assertEqual({k: found["check"]["samples"][0]["results"][0][k] for k in ("expected", "found", "peaks")}, {"expected": 2, "found": 1, "peaks": [159.6, 30.0]})
        self.assertEqual([(s["origin"], s["atoms"], s["shift"], s["status"]) for s in found["signals"]],
                         [("quick check", [2], 159.6, "good"), ("quick check", [0], None, "not found"),
                          ("author", [3, 7], 113.9, "good")])

    def test_shows_a_report_without_letting_it_use_the_server(self):
        self.assertEqual(self.client.get("/api/compounds/C2345678A/quickcheck.html").status_code, 404)
        path = self.root / "quickcheck/reports/C2345678A.html"
        path.parent.mkdir(parents=True)
        path.write_text("<p>fits</p>")
        page = self.client.get("/api/compounds/C2345678A/quickcheck.html")
        self.assertEqual(page.text, "<p>fits</p>")
        self.assertTrue(page.headers["content-security-policy"].startswith("sandbox;"))

    def test_shows_the_runs_of_ailsa(self):
        self.assertEqual(self.client.get("/api/ailsa").json(), {"runs": []})
        self.assertEqual(self.client.get("/api/ailsa/CASE001/page.html").status_code, 404)
        self.assertEqual(self.client.get("/api/ailsa/CASE001").status_code, 404)
        self.assertEqual(self.client.get("/api/ailsa/index/page.html").status_code, 422)
        (self.root / "ailsa/runs").mkdir(parents=True)
        (self.root / "ailsa/runs.json").write_text('{"runs": [{"case": "CASE001"}]}')
        (self.root / "ailsa/runs/CASE001.html.gz").write_bytes(gzip.compress(b"<p>run</p>"))
        (self.root / "ailsa/runs/CASE001.json.gz").write_bytes(gzip.compress(b'{"seconds": 90}'))
        client = self.serve(FolderStore(self.root))
        self.assertEqual(client.get("/api/ailsa/CASE001").json(), {"seconds": 90})
        self.assertTrue(client.get("/api/settings").json()["ailsa"])
        self.assertEqual(client.get("/api/ailsa").json()["runs"][0]["case"], "CASE001")
        for encoding in ("gzip", "identity"):
            page = client.get("/api/ailsa/CASE001/page.html", headers={"Accept-Encoding": encoding})
            self.assertEqual(page.text, "<p>run</p>")
            self.assertTrue(page.headers["content-security-policy"].startswith("sandbox allow-scripts; default-src 'none';"))
            self.assertNotIn("allow-same-origin", page.headers["content-security-policy"])

    def test_reviews_of_matches(self):
        self.assertEqual(self.client.get("/api/matches").json()["matches"], [])
        (self.root / "original/index.csv").write_text(f"id,source,inchikey\n{SID},lab,X\n{OTHER},lab,\n", encoding="utf-8")
        self.client = self.serve(FolderStore(self.root))
        match = {"sample": OTHER, "proposed": "CCO", "inchikey": "LFQSCWFLJHTTHZ-UHFFFAOYSA-N"}
        (self.root / "matches").mkdir()
        (self.root / "matches/proposals.json.gz").write_bytes(gzip.compress(json.dumps({"matches": [match, {**match, "sample": SID}]}).encode()))
        self.assertTrue(self.client.get("/api/settings").json()["matches"])
        self.assertEqual(self.client.get("/api/matches").json()["matches"], [match])  # the other one has a compound

        def review(sid=OTHER, **given):
            return self.client.put(f"/api/matches/{sid}/review", json={"verdict": "correct", "proposed": "CCO", **given}, headers=HERE)

        self.assertEqual([review(SID).status_code, review(proposed="CCC").status_code, review(verdict="wrong", structure="OCC").status_code], [404, 409, 422])
        self.assertEqual(review().json()["review"]["counts"], {"correct": 1})
        changed = review(verdict="wrong", structure="COC", note="an ether").json()["review"]
        self.assertEqual((changed["counts"], changed["mine"]["structure"]["smiles"]), ({"wrong": 1}, "COC"))
        self.assertEqual(self.client.get("/api/matches").json()["reviews"][OTHER]["mine"]["note"], "an ether")
        self.assertEqual([line["what"] for line in self.client.get(f"/api/samples/{OTHER}/history").json()], ["match reviewed"] * 2)
        self.assertIsNone(review(verdict="").json()["review"])

    def test_links_pages_about_the_dataset_that_exist(self):
        self.assertEqual(self.client.get("/api/settings").json(), {"lookup": "", "statistics": "", "statisticsLink": "", "diversity": "", "prediction": False, "ailsa": False, "proposals": False, "matches": False, "nutmeg": "", "uploads": False, "newcomer": False, "signin": False})
        self.assertEqual(self.client.get("/api/diversity.html").status_code, 404)
        (self.root / "hose").mkdir()
        (self.root / "hose/report.html").write_text("<p>diverse</p>")
        self.assertEqual(self.client.get("/api/diversity.html").text, "<p>diverse</p>")
        (self.root / "hose/diversity.html").write_text("<script>1</script>")
        page = self.client.get("/api/diversity.html")
        self.assertEqual(page.text, "<script>1</script>")
        self.assertTrue(page.headers["content-security-policy"].startswith("sandbox allow-scripts; default-src 'none';"))
        self.assertNotIn("allow-same-origin", page.headers["content-security-policy"])
        self.assertTrue(page.headers["content-type"].startswith("text/html"))
        (self.root / "hose/diversity.html").unlink()
        self.assertEqual(self.client.get("/api/diversity.html").text, "<p>diverse</p>")
        for url, shown in (("https://example.org/stats", "https://example.org/stats"), ("javascript:alert(1)", "")):
            client = TestClient(create_app(FolderStore(self.root), "", self.web, url), base_url="http://localhost:8765")
            settings = client.get("/api/settings").json()
            self.assertEqual((settings["statistics"], settings["statisticsLink"]), ("", shown))
            self.assertTrue(settings["diversity"])

    def test_shows_the_page_about_the_lookup_table(self):
        self.assertEqual(self.client.get("/api/lookup.html").status_code, 404)
        (self.root / "hose").mkdir()
        (self.root / "hose/lookup.html").write_text("<script>1</script>")
        page = self.client.get("/api/lookup.html")
        self.assertEqual(page.text, "<script>1</script>")
        policy = page.headers["content-security-policy"]
        self.assertTrue(policy.startswith("sandbox allow-scripts allow-popups allow-popups-to-escape-sandbox; default-src 'none';"))
        self.assertNotIn("allow-same-origin", policy)
        self.assertTrue(self.client.get("/api/settings").json()["lookup"])

    def test_shows_the_statistics_page_of_the_dataset(self):
        client = TestClient(create_app(FolderStore(self.root), "", self.web, "https://example.org/stats"), base_url="http://localhost:8765")
        self.assertEqual(client.get("/api/statistics.html").status_code, 404)
        (self.root / "statistics").mkdir()
        (self.root / "statistics/page.html").write_text("<p>one</p>")
        before = client.get("/api/settings").json()
        self.assertTrue(before["statistics"])
        self.assertEqual(before["statisticsLink"], "")
        page = client.get("/api/statistics.html")
        self.assertEqual(page.text, "<p>one</p>")
        self.assertTrue(page.headers["content-security-policy"].startswith("sandbox allow-scripts; default-src 'none';"))
        (self.root / "statistics/page.html").write_text("<p>newer</p>")
        self.assertEqual(client.get("/api/statistics.html").text, "<p>newer</p>")
        self.assertNotEqual(client.get("/api/settings").json()["statistics"], before["statistics"])

    def renewed(self, arrived):
        """Ask until the table made in the background is there."""
        with mock.patch("app.modules.dataset_browser.PAUSE", 0):
            for _ in range(200):
                if arrived():
                    return
                time.sleep(0.01)
        self.fail("The table was not renewed")

    def test_searches_the_current_table(self):
        def ask(structure):
            return self.client.post("/api/search", json={"structure": structure, "mode": "exact"}, headers=HERE)

        self.assertEqual(ask("COc1ccccc1").json(), [])
        self.assertEqual(ask("C1CC").status_code, 422)
        (self.root / "original/compounds.csv").write_text(
            "compound_id,name,smiles,inchikey\nC2345678B,anisole,COc1ccccc1,RDOXTESZEPMUJZ-UHFFFAOYSA-N\n")
        self.renewed(lambda: ask("COc1ccccc1").json() == [{"compound": "C2345678B"}])

    def test_downloads_a_bag_as_one_zip(self):
        answer = self.client.get(f"/api/samples/{SID}/bag.zip")
        self.assertIn(f'"{SID}.zip"', answer.headers["content-disposition"])
        with zipfile.ZipFile(io.BytesIO(answer.content)) as z:
            self.assertIsNone(z.testzip())
            self.assertEqual({n: z.read(n) for n in z.namelist()},
                             {"bagit.txt": b"BagIt-Version: 1.0\n", f"data/{SID}/1/fid": b"signal"})
        self.assertEqual(self.client.get(f"/api/samples/{OTHER}/bag.zip").status_code, 404)

    def test_downloads_several_bags_as_one_zip(self):
        address = "/api/compounds/C2345678A/bags.zip"
        answer = self.client.get(address, params={"sample": [SID, OTHER, SID]})
        self.assertIn('"C2345678A.zip"', answer.headers["content-disposition"])
        with zipfile.ZipFile(io.BytesIO(answer.content)) as z:
            self.assertIsNone(z.testzip())
            self.assertEqual(sorted(z.namelist()), [f"{SID}/bagit.txt", f"{SID}/data/{SID}/1/fid"])
        self.assertEqual(self.client.get(address, params={"sample": OTHER}).status_code, 404)
        self.assertEqual(self.client.get(address, params={"sample": "../x"}).status_code, 422)
        self.assertEqual(self.client.get(address).status_code, 422)

    def test_saves_metadata_with_its_history_outside_the_bag(self):
        before = {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
        self.assertEqual(self.save(notes="first", custom={"pH": "7"}).json()["revision"], 1)
        self.assertEqual(self.save(1, notes="second").json()["revision"], 2)
        saved = json.loads((self.root / "metadata" / f"{SID}.json").read_text(encoding="utf-8"))
        self.assertEqual((saved["fields"]["notes"], saved["author"]), ("second", "Ada"))
        self.assertEqual([h["fields"]["notes"] for h in saved["history"]], ["first"])
        self.assertEqual(before, {p: p.read_bytes() for p in before})
        self.assertEqual([s["described"] for s in self.client.get("/api/samples").json()], [True, False])

    def test_tells_the_history_of_a_sample(self):
        for store in (FolderStore(self.root), BucketStore(FakeS3({k: v.encode() for k, v in DATASET.items()}), "b")):
            self.client = self.serve(store)
            address = f"/api/samples/{SID}/history"
            self.assertEqual(self.client.get(address).json(), [])
            self.save(notes="first")
            self.save(1, notes="second")
            for vote in ("up", "down"):
                self.assertEqual(self.client.put("/api/compounds/C2345678A/vote", json={"vote": vote}, headers=HERE).status_code, 200)
            store.note(SID, {"at": "2026-12-28", "what": "molecule suggested", "where": "suggestions/Bo.json", "by": "Bo", "values": {"smiles": ["", "CCO"]}})
            latest, first = self.client.get(address).json()
            self.assertEqual((latest["by"], latest["what"], latest["details"]), ("Ada", "metadata saved", ["notes: first -> second"]))
            self.assertEqual(first["details"], ["notes: (empty) -> first"])
            both = self.client.get(address, params={"compound": "C2345678A"})
            self.assertEqual([line["details"] for line in both.json()][:2], [["vote: up -> down"], ["vote: (empty) -> up"]])
            self.assertNotIn("Bo", both.text)  # nobody should follow the suggestions of others
            self.assertEqual(self.client.get(address, params={"compound": "../x"}).status_code, 422)

    def test_does_not_overwrite_a_newer_version(self):
        self.save(notes="theirs")
        self.assertEqual(self.save(0, notes="mine").status_code, 409)
        self.assertEqual(self.client.get(f"/api/samples/{SID}/metadata").json()["fields"]["notes"], "theirs")

    def test_refuses_wrong_metadata(self):
        for fields in ({"cas": "89-78-2"}, {"cas": "menthol"}, {"unknown": "x"}, {"quality": "great"}):
            self.assertEqual(self.save(**fields).status_code, 422, fields)
        self.assertEqual(self.save(sid=OTHER).status_code, 404)
        self.assertFalse((self.root / "metadata").exists())
        self.assertEqual(self.save(cas="89-78-1").status_code, 200)

    def test_sorts_compounds_by_verdict_and_by_who_assigned_them(self):
        files = {k: v.encode() for k, v in DATASET.items()}
        client = self.serve(BucketStore(FakeS3(files), "b"))
        self.assertEqual(client.get("/api/status").json(), {})
        files["quickcheck/index.csv"] = b"compound_id,verdict,13C_found,1H_found\nC2345678A,fits,0,4\nC2345678B,does not fit,0,\nC2345678C,fits,3,3\n"
        files["hose/shifts.csv.gz"] = gzip.compress(b"compound_id,origin\nC2345678C,author\nC2345678A,automatic\n")
        self.assertEqual(client.get("/api/status").json(), {
            "C2345678A": {"check": "fits", "worst": 0, "assigned": "automatic", "users": False},
            "C2345678B": {"check": "does not fit", "worst": 0, "assigned": "none", "users": False},
            "C2345678C": {"check": "fits", "worst": 0, "assigned": "authors", "users": False}})

    def test_saves_what_people_assign(self):
        def drawn(smiles):
            mol = Chem.MolFromSmiles(smiles)
            rdDepictor.Compute2DCoords(mol)
            return Chem.MolToMolBlock(mol)

        molfile, key = drawn("CCO"), "assignments/C2345678A/" + SID + "/Ada.json"
        files = {k: v.encode() for k, v in DATASET.items()}
        report = {"molfile": molfile, "smiles": "CCO", "inchikey": Chem.MolToInchiKey(Chem.MolFromSmiles("CCO")), "verdict": "fits", "samples": []}
        files["quickcheck/reports/C2345678A.json"] = json.dumps(report).encode()
        client = self.serve(BucketStore(FakeS3(files), "b"))

        def put(assignments, updated="", sid=SID, cid="C2345678A", mol=molfile):
            return client.put(f"/api/compounds/{cid}/samples/{sid}/assignments", headers=HERE,
                              json={"updated": updated, "molfile": mol, "assignments": assignments})

        def one(shift, atoms, **more):
            return {"spectrum": f"{SID}/1", "nucleus": "13C", "shift": shift, "atoms": atoms, **more}

        first = put([one(18.1, [0], confirms="automatic")]).json()
        saved = json.loads(files[key])
        self.assertEqual((saved["person"], saved["assignments"][0]["atoms"], saved["smiles"]), ("Ada", [1], "CCO"))
        self.assertEqual(client.get("/api/status").json()["C2345678A"], {"check": "", "worst": 0, "assigned": "none", "users": True})

        # Another window, another structure, impossible atoms
        self.assertEqual(put([]).status_code, 409)
        self.assertEqual(put([], first["updated"], mol=drawn("CCN")).status_code, 409)
        self.assertEqual(put([one(18.1, [2])], first["updated"]).status_code, 422)
        self.assertEqual(put([one(18.1, [7])], first["updated"]).status_code, 422)
        self.assertEqual(put([], first["updated"], sid=OTHER).status_code, 404)

        second = put([one(18.1, [0], confirms="automatic"), one(58.0, [1])], first["updated"]).json()
        again = json.loads(files[key])["assignments"]
        self.assertEqual(again[0]["at"], saved["assignments"][0]["at"])  # untouched, so it keeps its time

        # A rebuilt report counts the atoms the other way round
        files["quickcheck/reports/C2345678A.json"] = json.dumps({**report, "molfile": drawn("OCC")}).encode()
        users = client.get("/api/compounds/C2345678A/assignments").json()["users"]
        self.assertEqual([a["atoms"] for a in users[0]["assignments"]], [[2], [1]])
        # and another structure must not take them over
        files["quickcheck/reports/C2345678A.json"] = json.dumps({**report, "molfile": drawn("CCN")}).encode()
        users = client.get("/api/compounds/C2345678A/assignments").json()["users"]
        self.assertEqual((users[0]["assignments"], users[0]["lost"]), ([], 2))

        files["quickcheck/reports/C2345678A.json"] = json.dumps(report).encode()
        self.assertEqual(put([], second["updated"]).json()["updated"], "")
        self.assertEqual(files[key], b"{}")
        self.assertEqual(client.get("/api/status").json(), {})
        self.assertEqual(client.get("/api/compounds/C2345678A/assignments").json()["users"], [])

    def test_follows_the_scale_that_the_bag_corrected(self):
        molfile = Chem.MolToMolBlock(Chem.MolFromSmiles("CCO"))
        result = {"solvent": "CDCl3", "verdict": "fits", "reason": "", "mean_deviation": 1, "moved": 1.5, "unexplained": [30.0],
                  "signals": [{"atoms": [1], "observed": 18.0, "predicted": 18.2, "status": "good"}]}
        files = {k: v.encode() for k, v in DATASET.items()}
        files["quickcheck/reports/C2345678A.json"] = json.dumps({"molfile": molfile, "smiles": "CCO", "inchikey": "", "verdict": "fits", "samples": [
            {"sample_id": SID, "verdict": "fits", "notes": "", "13C": result}]}).encode()
        files["review/scales.csv"] = f"id,experiment,nucleus,add_ppm,certain\n{SID},2,13C,1.4,yes\n{SID},1,1H,0.3,yes\n{OTHER},2,13C,9,yes\n".encode()

        def shown():
            answer = self.client.get("/api/compounds/C2345678A/assignments").json()
            check = answer["check"]["samples"][0]["results"][0]
            return answer["signals"][0]["shift"], check["moved"], check["unexplained"], [a["shift"] for u in answer["users"] for a in u["assignments"]]

        self.client = self.serve(BucketStore(FakeS3(files), "b"))
        saved = self.client.put(f"/api/compounds/C2345678A/samples/{SID}/assignments", headers=HERE, json={
            "updated": "", "molfile": molfile, "assignments": [{"spectrum": f"{SID}/2", "nucleus": "13C", "shift": 56.5, "atoms": [1]}]})
        self.assertEqual(saved.status_code, 200)
        self.assertEqual(shown(), (16.5, 1.5, [28.5], [56.5]))
        # The bag is built again, with its 13C spectrum on the right scale
        files["standardised/index.csv"] = f"id,experiments,nuclei,moved_scale\n{SID},2,1H;13C,2_13c\n{OTHER},1,1H,\n".encode()
        self.client = self.serve(BucketStore(FakeS3(files), "b"))
        self.assertEqual(shown(), (17.9, 0.1, [29.9], [57.9]))
        # The check may not have noticed what the bag corrected; the solvent is in its place all the same
        report = json.loads(files["quickcheck/reports/C2345678A.json"])
        report["samples"][0]["13C"]["moved"] = 0
        files["quickcheck/reports/C2345678A.json"] = json.dumps(report).encode()
        self.assertEqual(shown(), (19.4, 0, [31.4], [57.9]))

    def behind_login(self):
        s3 = FakeS3({k: v.encode() for k, v in DATASET.items()})
        return TestClient(create_app(BucketStore(s3, "b"), "Ada", web=self.web, user_header="X-User"), base_url="http://localhost:8765"), s3

    def test_keeps_what_people_found_when_they_checked(self):
        served, s3 = self.behind_login()

        def check(cid="C2345678A", person="bob", **given):
            return served.put(f"/api/compounds/{cid}/check", json=given, headers={**HERE, "X-User": person})

        ethanol = Chem.MolToInchiKey(Chem.MolFromSmiles("CCO"))
        self.assertEqual(set(check(verdict="correct", wrong="structure", note=" fine ", inchikey=ethanol).json()["check"]), {"verdict", "note", "inchikey", "at"})
        found = check(verdict="wrong", wrong="structure", samples=[SID], structure="OCC=C", inchikey=ethanol).json()["check"]
        self.assertEqual((found["structure"]["smiles"], found["structure"]["formula"], found["samples"]), ("C=CCO", "C3H6O", [SID]))
        self.assertEqual(check(verdict="wrong", structure="OCC", inchikey=ethanol).status_code, 422)  # the one it has
        self.assertEqual(check(verdict="wrong", structure="C(", inchikey=ethanol).status_code, 422)
        check(person="eve", verdict="unsure")
        everyone = served.get("/api/checks", headers={"X-User": "eve"}).json()
        self.assertEqual((everyone["me"], {p: c["verdict"] for p, c in everyone["checks"]["C2345678A"].items()}), ("eve", {"bob": "wrong", "eve": "unsure"}))
        self.assertIsNone(check(verdict="").json()["check"])
        self.assertEqual(list(served.get("/api/checks").json()["checks"]["C2345678A"]), ["eve"])
        self.assertEqual(check(person="", verdict="correct").status_code, 403)
        self.assertEqual(sorted(k for k in s3.files if k.startswith("checks/")), ["checks/bob.json", "checks/eve.json"])

    def test_tells_how_badly_a_compound_fits_and_what_is_doubtful(self):
        (self.root / "quickcheck").mkdir()
        (self.root / "quickcheck/index.csv").write_text(
            "compound_id,verdict,13C_verdict,13C_expected,13C_found,13C_unexplained,13C_mean_deviation,1H_verdict,1H_expected,1H_found\n"
            "C2345678A,look at it,look at it,8,6,2,3,fits,4,1\nC2345678B,fits,fits,8,8,0,1,,,\n")
        (self.root / "quickcheck/doubtful.csv").write_text(
            f"\ufeffgroup,sure,sample_id,compound_id,what_looks_wrong,suggestion\n1 other,sure,{SID},C2345678B,another compound,take it away\n"
            f"8 our own fault,,{SID},C2345678A,,\n")
        found = self.client.get("/api/status").json()
        self.assertEqual([found[c]["worst"] for c in ("C2345678A", "C2345678B")], [1.0, 0])
        self.assertEqual(found["C2345678B"]["doubts"], [{"rank": 0, "sample": SID, "sure": "sure", "looks": "another compound", "suggestion": "take it away"}])
        self.assertNotIn("doubts", found["C2345678A"])

    def test_keeps_what_people_report(self):
        served, s3 = self.behind_login()
        as_ = lambda person: {**HERE, "X-User": person}  # noqa: E731
        self.assertEqual(served.post("/api/issues", json={"page": "C2345678A", "text": " Peaks overlap "}, headers=as_("bob")).json(), {"saved": True})
        self.assertEqual(served.post("/api/issues", json={"text": "x"}, headers=as_("")).status_code, 403)
        self.assertEqual(served.post("/api/issues", json={"text": "  "}, headers=as_("bob")).status_code, 422)
        [(number, issue)] = served.get("/api/issues", headers=as_("eve")).json()["people"]["bob"].items()
        self.assertEqual((issue["page"], issue["text"]), ("C2345678A", "Peaks overlap"))
        settle = lambda done, name=number: served.put(f"/api/issues/{name}", json={"person": "bob", "done": done}, headers=as_("eve"))  # noqa: E731
        self.assertEqual(settle(True).json()["people"]["bob"][number]["done"]["by"], "eve")
        self.assertNotIn("done", settle(False).json()["people"]["bob"][number])
        self.assertEqual(settle(True, "0" * 12).status_code, 404)
        self.assertEqual([k for k in s3.files if k.startswith("issues/")], ["issues/bob.json"])

    def test_keeps_the_votes_of_each_person(self):
        served, s3 = self.behind_login()

        def vote(person, choice, cid="C2345678A"):
            return served.put(f"/api/compounds/{cid}/vote", json={"vote": choice}, headers={**HERE, "X-User": person})

        self.assertEqual(vote("bob", "up").json()["vote"]["vote"], "up")
        vote("eve/../x", "down")
        vote("bob", "down")
        found = served.get("/api/votes", headers={"X-User": "bob"}).json()
        self.assertEqual(found["me"], "bob")
        self.assertEqual({p: v["vote"] for p, v in found["votes"]["C2345678A"].items()}, {"bob": "down", "eve/../x": "down"})
        self.assertEqual(sorted(k for k in s3.files if k.startswith("votes/")), ["votes/bob.json", "votes/eve%2F..%2Fx.json"])
        self.assertIsNone(vote("bob", "").json()["vote"])
        self.assertEqual(list(served.get("/api/votes").json()["votes"]["C2345678A"]), ["eve/../x"])
        self.assertEqual(vote("", "up").status_code, 403)
        self.assertEqual(vote("bob", "maybe").status_code, 422)
        self.assertEqual(vote("bob", "up", "nonsense").status_code, 422)

    def test_refuses_other_web_sites(self):
        for headers in ({"origin": "http://evil.example"}, {"origin": "null"}, {}):
            self.assertEqual(self.save(headers=headers).status_code, 403, headers)
        self.assertEqual(self.client.get("/api/samples", headers={"host": "evil.example"}).status_code, 400)

    def test_works_the_same_on_a_bucket(self):
        files = {k: v.encode() for k, v in DATASET.items()}
        self.client = self.serve(BucketStore(FakeS3(files), "b"))
        self.assertEqual(len(self.client.get("/api/samples").json()), 2)
        self.assertEqual(self.client.get(f"/api/samples/{SID}/files/data/{SID}/1/fid").content, b"signal")
        self.assertEqual(self.client.get(f"/api/samples/{SID}/files/missing").status_code, 404)
        self.assertEqual(self.save(notes="x").status_code, 200)
        self.assertEqual(json.loads(files[f"metadata/{SID}.json"])["fields"]["notes"], "x")
        self.assertEqual([x["described"] for x in self.client.get("/api/samples").json()], [True, False])

    def test_renews_a_rebuilt_table_while_the_old_one_is_shown(self):
        files = {k: v.encode() for k, v in DATASET.items()}
        s3 = FakeS3(files)
        read = []
        s3.get_object = lambda Bucket, Key: read.append(Key) or FakeS3.get_object(s3, Bucket, Key)
        client = self.serve(BucketStore(s3, "b"))
        for _ in range(2):
            self.assertEqual(client.get("/api/samples").json()[0]["licence"], "CC0")
            self.assertEqual(client.get("/api/answers").json()["compounds"]["C2345678A"]["name"], "menthol")
            self.assertEqual(client.get("/api/groups").json()[0], {"compound": "C2345678A", "sample": SID, "collection": "lab"})
        self.assertEqual(sorted(set(read)), ["original/compound-samples.csv", "original/compounds.csv", "original/index.csv", "standardised/index.csv"])
        self.assertEqual(len(read), 5)  # samples and answers each read original/index.csv
        for name in ("original/index.csv", "original/compounds.csv", "original/compound-samples.csv"):
            files[name] = files[name].replace(b"CC0", b"CC-BY").replace(b"menthol", b"anethol").replace(b",lab,", b",shop,")
        self.assertEqual(client.get("/api/samples").json()[0]["licence"], "CC0")
        self.assertEqual(client.get("/api/answers").json()["compounds"]["C2345678A"]["name"], "menthol")
        self.assertEqual(len(read), 5)  # not again so soon
        # What people save shows at once all the same.
        files[f"metadata/{SID}.json"] = b"{}"
        self.assertTrue(client.get("/api/samples").json()[0]["described"])
        self.renewed(lambda: b"shop" in client.get("/api/groups").content and b"CC-BY" in client.get("/api/samples").content
                     and b"anethol" in client.get("/api/answers").content)
        self.assertEqual(client.get("/api/samples").json()[0]["licence"], "CC-BY")
        self.assertEqual(client.get("/api/answers").json()["compounds"]["C2345678A"]["name"], "anethol")
        self.assertEqual(client.get("/api/groups").json()[0]["collection"], "shop")
        plain = client.get("/api/groups", headers={"accept-encoding": "identity"})
        self.assertNotIn("content-encoding", plain.headers)
        self.assertEqual(plain.json(), client.get("/api/groups").json())

    def test_keeps_the_old_table_when_the_new_one_cannot_be_read(self):
        files = {k: v.encode() for k, v in DATASET.items()}
        client = self.serve(BucketStore(FakeS3(files), "b"))
        old = client.get("/api/answers").json()
        files["original/compounds.csv"] = b"\xff"
        with mock.patch("app.modules.dataset_browser.PAUSE", 0), mock.patch("sys.stderr", io.StringIO()):
            for _ in range(5):
                self.assertEqual(client.get("/api/answers").json(), old)
                time.sleep(0.02)

    def test_prepares_the_tables_and_the_search_before_anyone_asks(self):
        with mock.patch("app.modules.dataset_browser.CompoundSearch", side_effect=CompoundSearch) as built:
            make_ready(self.client.app.state.prepare)
            self.assertEqual(built.call_count, 1)
            self.client.post("/api/search", json={"structure": "C", "mode": "exact"}, headers=HERE)
            self.assertEqual(built.call_count, 1)

    def test_gives_several_files_of_a_bag_in_one_answer(self):
        def ask(*paths):
            return self.client.post("/api/files", json={"paths": paths}, headers=HERE)

        signal, text = f"{SID}/data/{SID}/1/fid", f"{SID}/bagit.txt"
        self.assertEqual(ask(signal, text).content, b"%016d%016d" % (6, 19) + b"signalBagIt-Version: 1.0\n")
        self.assertEqual(ask(text).content, b"%016dBagIt-Version: 1.0\n" % 19)
        (self.root / "standardised" / signal).write_text("rebuilt")
        self.assertEqual(ask(signal).content, b"%016drebuilt" % 7)
        with mock.patch("app.modules.dataset_browser.SMALL", 3):  # read one after the other
            self.assertEqual(ask(signal, signal).content, b"%016d%016d" % (7, 7) + b"rebuiltrebuilt")
        for paths in ((signal, f"{SID}/missing"), ("index.csv",), ("../original/index.csv",), (f"{SID}/../../original/{SID}/source.json", text)):
            self.assertEqual(ask(*paths).status_code, 404, paths)
        self.assertEqual(ask().status_code, 422)

    def test_says_when_the_storage_fails(self):
        class Broken:
            def list(self, prefix):
                raise OSError("https://storage.example?key=secret")
            open = version = list
        answer = self.serve(Broken()).get("/api/samples")
        self.assertEqual(answer.status_code, 502)
        self.assertNotIn("secret", answer.text)

    def test_serves_the_app(self):
        answer = self.client.get("/")
        self.assertIn("app", answer.text)
        self.assertIn("connect-src 'self'", answer.headers["content-security-policy"])
        self.assertEqual(self.client.get("/api/nothing").status_code, 404)


class SearchTest(unittest.TestCase):
    """Alanine as L, D and without stereochemistry, and two aromatic compounds."""

    ROWS = [
        # The SMILES of L is wrong on purpose: the InChI decides.
        ("L", "C[C@@H](N)C(O)=O", "InChI=1S/C3H7NO2/c1-2(4)3(5)6/h2H,4H2,1H3,(H,5,6)/t2-/m0/s1", "QNAYBMKLOCPYGJ-REOHCLBHSA-N"),
        ("D", "C[C@@H](N)C(O)=O", "InChI=1S/C3H7NO2/c1-2(4)3(5)6/h2H,4H2,1H3,(H,5,6)/t2-/m1/s1", "QNAYBMKLOCPYGJ-UWTATZPHSA-N"),
        ("flat", "CC(N)C(O)=O", "", "QNAYBMKLOCPYGJ-UHFFFAOYSA-N"),
        ("anisole", "COc1ccccc1", "", "RDOXTESZEPMUJZ-UHFFFAOYSA-N"),
        ("phenetole", "CCOc1ccccc1", "", "DLRJIFUOBPOJNS-UHFFFAOYSA-N"),
        ("unreadable", "[H", "", ""),
    ]

    def setUp(self):
        self.search = CompoundSearch([dict(zip(("compound_id", "smiles", "inchi", "inchikey"), row)) for row in self.ROWS])

    def found(self, query, mode):
        return [f["compound"] for f in self.search.find(query, mode)]

    def test_keeps_stereoisomers_apart(self):
        self.assertEqual(self.found("C[C@H](N)C(=O)O", "exact"), ["L"])
        self.assertEqual(self.found("C[C@H](N)C(=O)O", "any-stereo"), ["L", "D", "flat"])
        self.assertEqual(self.found("C[C@H](N)C(=O)O", "substructure"), ["L"])
        self.assertEqual(self.found("CC(N)C(=O)O", "substructure"), ["L", "D", "flat"])

    def test_finds_parts_and_similar_compounds(self):
        self.assertEqual(self.found("C1=CC=CC=C1", "substructure"), ["anisole", "phenetole"])
        self.assertEqual(self.found("[#8]-[CH3]", "substructure"), ["anisole"])
        similar = self.search.find("COc1ccccc1", "similar")
        self.assertEqual(similar[0], {"compound": "anisole", "similarity": 1.0})
        self.assertNotIn("L", [f["compound"] for f in similar])

    def test_says_when_it_cannot_read_the_query(self):
        for query, mode in (("[H", "substructure"), ("[#8]-[CH3", "similar"), ("C1CC", "exact")):
            with self.assertRaises(ValueError):
                self.search.find(query, mode)


class Prediction(unittest.TestCase):
    def test_draws_every_hydrogen_and_keeps_the_numbers_of_the_other_atoms(self):
        drawn = with_hydrogens(Chem.MolFromSmiles("C[C@H](O)F"))
        self.assertEqual(drawn["hydrogens"], [[4, 5, 6], [7], [8], []])
        full = Chem.MolFromMolBlock(drawn["full_molfile"], removeHs=False)
        self.assertEqual([a.GetSymbol() for a in full.GetAtoms()], list("CCOFHHHHH"))
        self.assertEqual(Chem.MolToSmiles(Chem.RemoveHs(full)), Chem.CanonSmiles("C[C@H](O)F"))

    def test_fetches_the_table_once_for_each_build(self):
        with tempfile.TemporaryDirectory() as work:
            root, cache = Path(work) / "root", Path(work) / "cache"
            (root / "hose").mkdir(parents=True)
            prediction = ShiftPrediction(FolderStore(root), cache)
            with self.assertRaises(KeyError):
                prediction.database()
            (root / "hose/corpus.sqlt.gz").write_bytes(gzip.compress(b"first"))
            first = prediction.database()
            self.assertEqual(first.read_bytes(), b"first")
            self.assertEqual(prediction.database(), first)
            (root / "hose/corpus.sqlt.gz").write_bytes(gzip.compress(b"the second"))
            second = prediction.database()
            self.assertEqual(second.read_bytes(), b"the second")
            (root / "hose/cumulative.sqlt.gz").write_bytes(gzip.compress(b"better"))
            self.assertEqual(prediction.database().read_bytes(), b"better")
            self.assertEqual(len(list(cache.iterdir())), 1)

    def test_joins_the_table_with_csp5_only_where_it_can(self):
        prediction, db, asked = ShiftPrediction(None), sqlite3.connect(":memory:"), []

        def spectrum(smiles, table, weights=None, solvent=""):
            asked.append((bool(weights), solvent))
            if weights and smiles != "CC":
                raise RuntimeError("no memory") if smiles == "CO" else UsageError("CSP5 needs the package torch")
            return {"joined": bool(weights)}

        with mock.patch.object(shift_prediction, "spectrum", spectrum), mock.patch.object(shift_prediction, "find_spec", return_value=None) as installed:
            self.assertFalse(prediction.shifts(db, None, "CC", "CDCl3")["joined"])
            installed.return_value = "here"
            self.assertFalse(prediction.shifts(db, None, "CC", "CDCl3")["joined"])  # a table without weights
            Weights({("13C", 6): 0.3}).write(db)
            self.assertTrue(prediction.shifts(db, None, "CC", "CDCl3")["joined"])
            with self.assertLogs(shift_prediction.__name__):
                self.assertFalse(prediction.shifts(db, None, "CO", "CDCl3")["joined"])
            self.assertFalse(prediction.shifts(db, None, "CN", "CDCl3")["joined"])
        self.assertEqual(asked, [(False, ""), (False, ""), (True, "CDCl3"), (True, "CDCl3"), (False, ""), (True, "CDCl3"), (False, "")])

    def test_tells_which_networks_predict(self):
        with tempfile.TemporaryDirectory() as work, mock.patch.object(shift_prediction, "find_spec", return_value="here") as installed:
            root = Path(work) / "root"
            (root / "hose").mkdir(parents=True)
            db = sqlite3.connect(Path(work) / "table")
            Weights({("13C", 6): 0.3}).write(db)
            db.commit()
            db.close()
            (root / "hose/cumulative.sqlt.gz").write_bytes(gzip.compress((Path(work) / "table").read_bytes()))
            prediction = ShiftPrediction(FolderStore(root), Path(work) / "cache")
            with mock.patch.dict(os.environ, {"SHIFT_MODEL_1H": str(Path(work) / "table")}):  # any file that is there
                self.assertEqual(prediction.about()["networks"], {"13C": "CSP5", "1H": "our own"})
                better = prediction.about()["errors"]["1H"]["network"]
                self.assertEqual([name for name, _ in prediction.about()["steps"]["1H"]][-1], "Our own network, averaged")
                self.assertEqual(prediction.about()["table"], {})
                (root / "hose/cumulative.json").write_text(json.dumps({"rows": 5, "sources": [], "example": [], "more": 1}))
                self.assertEqual(prediction.about()["table"], {"codes": 5, "sources": [], "example": []})
            with mock.patch.dict(os.environ, {"SHIFT_MODEL_1H": str(Path(work) / "none")}):
                self.assertEqual(prediction.about()["networks"], {"13C": "CSP5", "1H": "CSP5"})
                self.assertGreater(prediction.about()["errors"]["1H"]["network"], better)
            installed.return_value = None
            self.assertEqual(prediction.about(), {})


if __name__ == "__main__":
    unittest.main()
