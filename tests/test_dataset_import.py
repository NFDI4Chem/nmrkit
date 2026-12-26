"""JEOL and Varian files, shared tables and the import command, tested on made-up samples."""
import argparse
import contextlib
import hashlib
import io
import json
import os
import struct
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

from botocore.exceptions import ClientError

from app import cli
from app.modules.dataset import bucket_bags, importer, jeol, registry, varian
from app.modules.dataset.common import RULES, Blocked, load_rules
from app.modules.dataset.registry import read_csv
from app.modules.dataset.sources import Sample, Source, nmrxiv
from app.modules.dataset.tables import merge_table, read_table
from tests.test_dataset import ACQUS, READER

ACQUS = ACQUS.replace("USERA1= <menthol>", "USERA1= <x>")
PROCPAR = """tn 2 2 8 0 0 2 1 0 1 64
1 "C13"
0 
samplename 2 2 8 0 0 2 1 0 1 64
1 "menthol"
0 
comment 2 2 8 0 0 2 1 0 1 64
2 "menthol
second line"
"menthol"
0 
ni 7 1 32767 0 0 2 1 0 1 64
1 0 
0 
sfrq 1 1 1000 0 0 2 1 0 1 64
1 125.7 
3 1 2 3 
h1freq 1 1 1000 0 0 2 1 0 1 64
1 499.9 
0 
seqfil 2 2 8 0 0 2 1 0 1 64
1 "s2pul"
0 
solvent 2 2 8 0 0 2 1 0 1 64
1 "cdcl3"
0 
"""


def make_jdf(title=b"menthol", little=True) -> bytes:
    order = "<" if little else ">"

    def record(name, kind, value):
        content = value.encode().ljust(16) if kind == 0 else struct.pack(order + "d", value).ljust(16, b"\0")
        return b"\7" * 4 + bytes(12) + content + struct.pack(order + "i", kind) + name.encode().ljust(28)

    records = [record("X_DOMAIN", 0, "Proton"), record("SAMPLE_ID", 0, "menthol"), record("SOLVENT", 0, "CHLOROFORM-D"),
               record("EXPERIMENT", 0, "proton.jxp"), record("FIELD_STRENGTH", 2, 11.7473), record("SHIM_Z1", 2, 5.0)]
    block = struct.pack(order + "4I", 64, 0, len(records) - 1, len(records)) + b"".join(records)
    head = bytearray(1360)
    head[:9] = b"JEOL.NMR" + bytes([int(little)])
    head[12] = 1
    for start, size in jeol.FREE_TEXT:
        head[start:start + size] = title.ljust(size, b"\0")[:size]
    head[808:814] = b"Proton"
    start = 1360 + len(block)
    signal = bytes(range(64))
    values = struct.pack(order + "2d", 0.001, 0.002)
    struct.pack_into(">8I", head, 1220, *[start] * 8)
    struct.pack_into(">8I", head, 1252, 0, len(values), *[0] * 6)
    context = b'sample_id => "menthol"'
    struct.pack_into(">4I", head, 1204, 0, 0, 1360, len(block))
    start += len(values)
    struct.pack_into(">IQQI", head, 1284, start, len(signal), start + len(signal), len(context))
    return bytes(head) + block + values + signal + context


class FakeS3:
    """The S3 calls that the import uses, with conditional writes as on Ceph."""

    class exceptions:
        class NoSuchKey(Exception):
            pass

    def __init__(self):
        self.buckets = {}
        self.before_put = None
        self.copied = 0

    def objects(self, bucket):
        return self.buckets.setdefault(bucket, {})

    def etag(self, body):
        return hashlib.md5(body).hexdigest()

    def get_paginator(self, _):
        return self

    def paginate(self, Bucket, Prefix):
        yield {"Contents": [{"Key": k, "Size": len(v), "ETag": f'"{self.etag(v)}"'}
                            for k, v in sorted(self.objects(Bucket).items()) if k.startswith(Prefix)]}

    def get_object(self, Bucket, Key, Range=None):
        if Key not in self.objects(Bucket):
            raise self.exceptions.NoSuchKey
        body = self.objects(Bucket)[Key]
        etag = self.etag(body)
        if Range:
            first, last = Range.removeprefix("bytes=").split("-")
            body = body[int(first):int(last) + 1]
        return {"Body": io.BytesIO(body), "ETag": f'"{etag}"'}

    def download_file(self, Bucket, Key, Filename):
        Path(Filename).write_bytes(self.objects(Bucket)[Key])

    def put_object(self, Bucket, Key, Body, IfMatch=None, IfNoneMatch=None):
        if self.before_put and (IfMatch or IfNoneMatch):
            hook, self.before_put = self.before_put, None
            hook()
        there = self.objects(Bucket).get(Key)
        if (IfNoneMatch and there is not None) or (IfMatch and (there is None or self.etag(there) != IfMatch)):
            raise ClientError({"Error": {"Code": "PreconditionFailed"}, "ResponseMetadata": {"HTTPStatusCode": 412}}, "PutObject")
        self.objects(Bucket)[Key] = Body if isinstance(Body, bytes) else Body.read()

    def copy_object(self, Bucket, Key, CopySource):
        self.copied += 1
        self.objects(Bucket)[Key] = self.objects(CopySource["Bucket"])[CopySource["Key"]]

    def delete_object(self, Bucket, Key):
        self.objects(Bucket).pop(Key, None)


class TestSource(Source):
    __test__ = False
    name = "test"

    def __init__(self, samples, left_out=None):
        super().__init__()
        self.list, self.left_out = samples, left_out

    def samples(self, known):
        return iter(self.list)

    def fetch(self, sample, folder):
        if sample.path == "empty":
            raise Blocked("nothing in it")
        with zipfile.ZipFile(folder / "x.zip", "w") as z:
            z.writestr("bag/menthol/1/acqus", ACQUS.format(pulprog="zg30", solvent="CDCl3"))
            z.writestr("bag/menthol/1/fid", sample.path.encode())
            z.writestr("bag/simulated.jdf", b"not read")
            z.writestr("bag/export.jdf", make_jdf())
        return self.left_out


class Vendors(unittest.TestCase):
    rules = load_rules(RULES)

    def test_jeol(self):
        for little in (True, False):
            blob = make_jdf(little=little)
            clean = jeol.clean_jdf(blob, self.rules, [])
            self.assertNotIn(b"menthol", clean)
            self.assertNotIn(b"SHIM_Z1", clean)
            self.assertEqual(jeol.signal(clean), jeol.signal(blob))
            self.assertIn(struct.pack(("<" if little else ">") + "2d", 0.001, 0.002), clean)
            self.assertEqual(jeol.clean_jdf(clean, self.rules, []), clean)
            self.assertEqual(jeol.facts(clean), {"nuclei": "1H", "program": "proton.jxp", "solvent": "CDCl3", "mhz": "500"})

    def test_damaged_jeol(self):
        for blob in (b"JEOL", make_jdf()[:1500]):
            with self.assertRaises(Blocked):
                jeol.clean_jdf(blob, self.rules, [])

    def test_varian(self):
        clean = varian.clean_procpar(PROCPAR, self.rules, [])
        self.assertNotIn("menthol", clean)
        self.assertEqual(varian.clean_procpar(clean, self.rules, []), clean)
        self.assertEqual(varian.facts(clean), {"nuclei": "13C", "program": "s2pul", "solvent": "CDCl3", "mhz": "500"})


class Tables(unittest.TestCase):
    def test_merge_keeps_what_others_write_meanwhile(self):
        s3 = FakeS3()
        merge_table(s3, "b", "t.csv", [{"id": "A", "v": "1"}, {"id": "B", "v": "1"}], {"A", "B"}, ["id", "v"])
        s3.before_put = lambda: merge_table(s3, "b", "t.csv", [{"id": "C", "v": "1", "w": "ü"}], {"C"}, ["id", "v", "w"])
        merge_table(s3, "b", "t.csv", [{"id": "A", "v": "2"}], {"A", "D"}, ["id", "v"])
        rows, columns, _ = read_table(s3, "b", "t.csv")
        self.assertEqual([(r["id"], r["v"], r["w"]) for r in rows], [("A", "2", ""), ("B", "1", ""), ("C", "1", "ü")])
        self.assertEqual(columns, ["id", "v", "w"])

    def test_rows_of_others_are_refused(self):
        with self.assertRaises(ValueError):
            merge_table(FakeS3(), "b", "t.csv", [{"id": "A"}], {"B"}, ["id"])


class Importing(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.s3 = FakeS3()
        self.options = {"root": tmp.name, "bucket": "data", "rules": RULES, "workers": 1, "limit": None, "only": None, "cache": None,
                        "ids": [], "source": None, "blocked": False}

    def call(self, function, *args, **changes):
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            code = function(argparse.Namespace(**{**self.options, **changes}), load_rules(RULES), self.s3, *args)
        return code, said.getvalue()

    def rows(self, key="original/index.csv"):
        return read_table(self.s3, "data", key)[0]

    def test_import_and_rebuild(self):
        samples = [Sample("a", title="menthol", name="menthol", inchikey="KEY", licence="CC BY", credit="Someone", sharing="internal only"),
                   Sample("b", title="held", licence="?", hold="no clear licence"),
                   Sample("c", title="calculated", kind="predicted"), Sample("empty")]
        code, said = self.call(importer.run_import, TestSource(samples, ["x.zip: bag/export.jdf"]))
        self.assertEqual(code, 0, said)
        self.assertIn("SKIPPED  empty: nothing in it", said)
        rows = {r["source_path"]: r for r in self.rows()}
        self.assertEqual({k: r["anonymised"] for k, r in rows.items()}, {"a": "clean", "b": "held"})
        self.assertEqual((rows["a"]["inchikey"], rows["a"]["licence"], rows["a"]["credit"]), ("KEY", "CC BY", "Someone"))
        a, b = rows["a"]["id"], rows["b"]["id"]
        self.assertEqual([(r["id"], r["sharing"]) for r in self.rows("anonymised/index.csv")], [(a, "internal only")])
        there = self.s3.objects("data")
        self.assertEqual(sorted(k for k in there if k.startswith("anonymised/N")), [f"anonymised/{a}/1/acqus", f"anonymised/{a}/1/fid"])
        self.assertIn(f"original/{b}/files/x.zip", there)
        self.assertNotIn(b"menthol", there[f"anonymised/{a}/1/acqus"])

        self.assertEqual(self.call(importer.run_import, TestSource(samples))[0], 0)  # nothing is imported twice
        self.assertEqual(len(self.rows()), 2)

        there[f"anonymised/{a}/9/fid"] = b"left by an older build"
        code, said = self.call(importer.rebuild, ids=[a, b])
        self.assertEqual(code, 0, said)
        self.assertNotIn(f"anonymised/{a}/9/fid", there)
        self.assertEqual([r["anonymised"] for r in self.rows()], ["clean", "clean"])

    def test_changed_sample_is_reported(self):
        self.call(importer.run_import, TestSource([Sample("a", version="1")]))
        self.assertIn("CHANGED at the source", self.call(importer.run_import, TestSource([Sample("a", version="2")]))[1])


class Bags(unittest.TestCase):
    def test_jeol_and_varian(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root, sid = Path(tmp.name), "N22222222"
        copy = root / "anonymised" / sid
        rules = load_rules(RULES)
        two = PROCPAR.replace('"C13"', '"H1"').replace("1 0 \n", "1 64 \n").replace('"s2pul"', '"gHSQCAD"') + 'dn 2 2 8 0 0 2 1 0 1 64\n1 "C13"\n0 \n'
        for n, text in (("1", PROCPAR), ("2", two)):
            (copy / n).mkdir(parents=True)
            (copy / n / "fid").write_bytes(n.encode())
            (copy / n / "procpar").write_text(varian.clean_procpar(text, rules, []))
        (copy / "jeol").mkdir()
        (copy / "jeol/1.jdf").write_bytes(jeol.clean_jdf(make_jdf(), rules, []))
        (root / "anonymised/index.csv").write_text(f"id,sharing\n{sid},internal only\n")
        script = root / "reader.py"

        def call(command, broken=False):
            script.write_text(READER.replace("BROKEN", str(broken)))
            said = io.StringIO()
            with contextlib.redirect_stdout(said), mock.patch.dict(os.environ, {"NMR_CLI": f"{sys.executable} {script}"}):
                return cli.main(["dataset", command, "--all", "--root", str(root)]), said.getvalue()

        code, said = call("bag")
        self.assertEqual(code, 0, said)
        self.assertEqual(call("validate"), (0, "1 checked, 0 with problems\n"))
        row = read_csv(root / "standardised/index.csv")[0]
        self.assertEqual((row["sharing"], row["not_in_viewer"]), ("internal only", "2"))
        schema = json.loads((root / "standardised" / sid / "data" / sid / "nmrxiv-meta/bio-schema.json").read_text())
        self.assertEqual([p["description"] for p in schema["hasPart"]], [f"{sid}/1", f"{sid}/2", f"{sid}/jeol/1.jdf"])
        hsqc = schema["hasPart"][1]
        self.assertEqual(hsqc["measurementTechnique"]["@id"], "CHMO:0000604")
        self.assertEqual(hsqc["keywords"], ["CDCl3", "2D", "1H", "13C"])

        s3 = FakeS3()
        there = s3.objects("b")
        there.update({p.relative_to(root).as_posix(): p.read_bytes() for p in copy.rglob("*") if p.is_file()})
        merge_table(s3, "b", "anonymised/index.csv", [{"id": sid, "sharing": "internal only"}], {sid}, ["id", "sharing"])
        merge_table(s3, "b", "original/index.csv", [{"id": sid, "source": "t", "anonymised_sha256": row["anonymised_sha256"]}], {sid},
                    ["id", "source", "anonymised_sha256"])
        there[f"standardised/{sid}/left"] = b"by an older bag"
        options = argparse.Namespace(bucket="b", ids=[], source=["t"], all=False, force=False, jobs=2, root=str(root / "work"))

        def build():
            said = io.StringIO()
            with contextlib.redirect_stdout(said), mock.patch.dict(os.environ, {"NMR_CLI": f"{sys.executable} {script}"}):
                return bucket_bags.bag_bucket(options, rules, s3), said.getvalue()

        code, said = build()
        self.assertEqual(code, 0, said)
        bag = root / "standardised" / sid
        self.assertEqual({k: v for k, v in there.items() if k.startswith(f"standardised/{sid}/")},
                         {p.relative_to(root).as_posix(): p.read_bytes() for p in bag.rglob("*") if p.is_file()})
        self.assertEqual(s3.copied, 5)
        self.assertEqual(read_table(s3, "b", "standardised/index.csv")[0], [row])
        self.assertIn("1 already up to date", build()[1])
        there[f"anonymised/{sid}/1/fid"], options.force = b"changed", True
        self.assertIn("not the one in original/index.csv", build()[1])

        (copy / "1/fid").write_bytes(b"changed")
        self.assertEqual(call("bag", broken=True)[0], 1)  # any other experiment that does not open is an error


class NmrXiv(unittest.TestCase):
    def bag(self, study):
        out = io.BytesIO()
        with zipfile.ZipFile(out, "w") as z:
            z.writestr("data/m/nmrxiv-meta/bio-schema.json", json.dumps(study))
        return out.getvalue()

    def test_metadata(self):
        molecule = {"name": "menthol", "iupacName": "5-methyl-2-propan-2-ylcyclohexan-1-ol", "inChIKey": "KEY", "smiles": "C"}
        study = {"@id": "10.1/x", "name": "sample 1", "datePublished": "2024-01-01", "author": [{"author": {"name": "A B"}}],
                 "license": {"name": "Attribution No Derivatives"}, "about": {"hasBioChemEntityPart": [molecule]}, "hasPart": [None]}
        s3 = FakeS3()
        s3.objects("nmrxiv-public").update({
            "archive/.zip": b"x", "archive/S10.zip": self.bag(study), "archive/S9.zip": self.bag({**study, "license": {"name": "© Authors"}}),
            "archive/S11.zip": self.bag({**study, "datePublished": "2030-01-01"}),
            "archive/S12.zip": self.bag(study)})
        listed = [{"identifier": f"NMRXIV:S{n}", "is_public": n != 12, "molecules": [{"cas": "89-78-1"}]} for n in (9, 10, 11, 12)]
        source = nmrxiv.NmrXiv(s3=s3, today="2026-01-01", public=lambda: nmrxiv.public_samples(
            lambda number: {"meta": {"last_page": 2}, "data": listed[number - 1::2]}))
        with contextlib.redirect_stdout(io.StringIO()) as said:
            held, sample = source.samples()
        self.assertIn("1 with a release date in the future, 1 that nmrXiv does not list as public", said.getvalue())
        self.assertEqual((sample.path, sample.name, sample.credit), ("https://nmrxiv.org/S10", molecule["iupacName"], "A B"))
        self.assertTrue(sample.sharing.startswith("internal only") and not sample.hold)
        self.assertTrue(held.hold)
        self.assertEqual((sample.clues, sample.cas), ("sample 1;menthol", "89-78-1"))
        with tempfile.TemporaryDirectory() as folder:
            source.fetch(sample, Path(folder))
            self.assertEqual([p.name for p in Path(folder).iterdir()], ["S10.zip"])


class Evidence(unittest.TestCase):
    def test_run_numbers_are_not_cas_numbers(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name in ("email_M26_21_1.pdf", "89-78-1.pdf"):
                (folder / name).write_bytes(b"%PDF")

            def cas(stated):
                rows, _ = registry.evidence("N1", folder, [("", folder)], stated)
                return [r["value"] for r in rows if r["kind"] == "cas"]

            self.assertEqual(cas({"name": "menthol"}), ["89-78-1"])
            self.assertEqual(cas(None), ["26-21-1", "89-78-1"])


if __name__ == "__main__":
    unittest.main()
