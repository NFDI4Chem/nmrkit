"""The server behind `dataset browse`, tested on a made-up dataset."""
import io
import json
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from app.modules.dataset_browser import BucketStore, FolderStore, create_app

SID, OTHER = "N2345678A", "N2345678B"
HERE = {"origin": "http://localhost:8765"}
DATASET = {
    "standardised/index.csv": f"\ufeffid,experiments,nuclei\n{SID},1,1H\n{OTHER},1,1H\n",
    f"standardised/{SID}/bagit.txt": "BagIt-Version: 1.0\n",
    f"standardised/{SID}/data/{SID}/1/fid": "signal",
    "original/index.csv": f"\ufeffid,source,source_path,compound_name,cas\n{SID},lab,/home/someone,menthol,89-78-1\n",
    "original/compounds.csv": f"\ufeffcompound_id,name,cas,sample_ids\nC2345678A,menthol,89-78-1,{SID}\n",
    "original/compound-samples.csv": f"\ufeffcompound_id,sample_id,source,note\nC2345678A,{SID},lab,\n,{OTHER},lab,mentions menthol\n",
    f"original/{SID}/source.json": "secret",
}


class FakeS3:
    """The three calls the browser makes, on a dictionary."""

    class exceptions:
        class NoSuchKey(Exception):
            pass

    def __init__(self, files):
        self.files = files

    def get_paginator(self, _):
        return self

    def paginate(self, Bucket, Prefix):
        yield {"Contents": [{"Key": k, "Size": len(v), "ETag": '""'} for k, v in self.files.items() if k.startswith(Prefix)]}

    def get_object(self, Bucket, Key):
        if Key not in self.files:
            raise self.exceptions.NoSuchKey
        body = io.BytesIO(self.files[Key])
        body.iter_chunks = lambda size: iter(lambda: body.read(size), b"")
        return {"ContentLength": len(self.files[Key]), "Body": body}

    def put_object(self, Bucket, Key, Body, ContentType):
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

    def test_names_compounds_only_when_asked(self):
        samples, groups = self.client.get("/api/samples"), self.client.get("/api/groups")
        self.assertEqual([(s["id"], s["collection"]) for s in samples.json()], [(SID, "lab"), (OTHER, "")])
        self.assertEqual([(g["compound"], g["sample"]) for g in groups.json()], [("C2345678A", SID), ("", OTHER)])
        self.assertNotIn("menthol", samples.text + groups.text)
        answers = self.client.get("/api/answers")
        self.assertEqual(answers.json()["samples"][SID]["compound_name"], "menthol")
        self.assertEqual(answers.json()["compounds"]["C2345678A"]["cas"], "89-78-1")
        self.assertNotIn("someone", answers.text)

    def test_works_without_a_compound_table(self):
        (self.root / "original" / "compounds.csv").unlink()
        (self.root / "original" / "compound-samples.csv").unlink()
        self.assertEqual(self.client.get("/api/groups").json(), [])
        self.assertEqual(self.client.get("/api/answers").json()["compounds"], {})

    def test_serves_the_files_of_a_bag_and_nothing_else(self):
        paths = [f["path"] for f in self.client.get(f"/api/samples/{SID}/files").json()]
        self.assertEqual(sorted(paths), ["bagit.txt", f"data/{SID}/1/fid"])
        self.assertEqual(self.client.get(f"/api/samples/{SID}/files/data/{SID}/1/fid").content, b"signal")
        for path in ("missing", "data", f"%2e%2e/%2e%2e/original/{SID}/source.json", f"..%5c..%5coriginal/{SID}/source.json"):
            self.assertEqual(self.client.get(f"/api/samples/{SID}/files/{path}").status_code, 404, path)
        self.assertEqual(self.client.get(f"/api/samples/{OTHER}/files").status_code, 404)
        self.assertEqual(self.client.get("/api/samples/index.csv/files").status_code, 422)

    def test_saves_metadata_with_its_history_outside_the_bag(self):
        before = {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
        self.assertEqual(self.save(notes="first", custom={"pH": "7"}).json()["revision"], 1)
        self.assertEqual(self.save(1, notes="second").json()["revision"], 2)
        saved = json.loads((self.root / "metadata" / f"{SID}.json").read_text(encoding="utf-8"))
        self.assertEqual((saved["fields"]["notes"], saved["author"]), ("second", "Ada"))
        self.assertEqual([h["fields"]["notes"] for h in saved["history"]], ["first"])
        self.assertEqual(before, {p: p.read_bytes() for p in before})
        self.assertEqual([s["described"] for s in self.client.get("/api/samples").json()], [True, False])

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

    def test_says_when_the_storage_fails(self):
        class Broken:
            def list(self, prefix):
                raise OSError("https://storage.example?key=secret")
            open = list
        answer = self.serve(Broken()).get("/api/samples")
        self.assertEqual(answer.status_code, 502)
        self.assertNotIn("secret", answer.text)

    def test_serves_the_app(self):
        answer = self.client.get("/")
        self.assertIn("app", answer.text)
        self.assertIn("connect-src 'self'", answer.headers["content-security-policy"])
        self.assertEqual(self.client.get("/api/nothing").status_code, 404)


if __name__ == "__main__":
    unittest.main()
