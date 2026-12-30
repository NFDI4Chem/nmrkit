"""JEOL and Varian files, shared tables and the import command, tested on made-up samples."""
import argparse
import contextlib
import hashlib
import importlib.util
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
from app.modules.dataset import (
    anonymise, bags, bucket_bags, compounds, formulas, importer, jeol, registry, stats, stats_page, varian,
)
from app.modules import history
from app.modules.dataset.common import RULES, Blocked, UsageError, load_rules
from app.modules.dataset.corrections import correct_solvent
from app.modules.dataset.registry import read_csv
from app.modules.dataset.sources import Sample, Source, chemotion, nmrxiv
from app.modules.dataset.tables import merge_table, read_table, table_bytes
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
"""  # noqa: W291


POINTS = struct.pack(">6d", 0, 0.0288, 0.0576, 0.144, 0, 0)  # measured points, big-endian in every file


def make_jdf(title=b"menthol", little=True, values=POINTS) -> bytes:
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

    def put_object(self, Bucket, Key, Body, ContentType=None, IfMatch=None, IfNoneMatch=None):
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
            self.assertEqual(jeol.clean_jdf(clean, self.rules, []), clean)
            self.assertEqual(jeol.facts(clean), {"nuclei": "1H", "program": "proton.jxp", "solvent": "CDCl3", "mhz": "500"})

    def test_jeol_list_of_measured_points(self):
        for little in (True, False):
            notes = []
            clean = jeol.clean_jdf(make_jdf(little=little), self.rules, notes)
            start, length = struct.unpack_from(">I", clean, 1224)[0], struct.unpack_from(">I", clean, 1256)[0]
            self.assertEqual((clean[start:start + length], notes), (POINTS, []))
        for text in (b"menthol ", b"ABCDEFGH" * 2, b"A" * 7 + b"\0"):
            notes = []
            clean = jeol.clean_jdf(make_jdf(values=text), self.rules, notes)
            self.assertNotIn(text.strip(b"\0"), clean)
            self.assertEqual(len(notes), 1)

    def test_corrected_solvent_in_jeol(self):
        for little in (True, False):
            clean = jeol.clean_jdf(make_jdf(little=little), self.rules, [])
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "jeol" / "1.jdf"
                path.parent.mkdir()
                path.write_bytes(clean)
                correct_solvent(Path(folder), {"solvent": "C6D6"}, self.rules, [])
                fixed = path.read_bytes()
            self.assertEqual(jeol.facts(fixed), {**jeol.facts(clean), "solvent": "C6D6"})
            self.assertEqual(jeol.signal(fixed), jeol.signal(clean))
            self.assertEqual(len(fixed), len(clean))

    def test_solvent_of_one_experiment(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            for number in "12":
                (folder / number).mkdir()
                (folder / number / "acqus").write_text(ACQUS.format(pulprog="zg30", solvent="CDCl3"))
            correct_solvent(folder, {"solvents": {"2": "dmso-d6"}}, self.rules, [])
            self.assertIn("<CDCl3>", (folder / "1" / "acqus").read_text())
            self.assertIn("<DMSO-d6>", (folder / "2" / "acqus").read_text())
            with self.assertRaises(Blocked):
                correct_solvent(folder, {"solvents": {"3": "DMSO-d6"}}, self.rules, [])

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

    def test_stated_solvent_replaces_the_one_in_the_files(self):
        code, said = self.call(importer.run_import, TestSource([Sample("a", title="x", solvent="D2O", note="TMS"), Sample("b", title="y", solvent="CDCl3")],
                                                               ["x.zip: bag/export.jdf"]))
        self.assertEqual(code, 0, said)
        ids = {r["source_path"]: r["id"] for r in self.rows()}
        self.assertEqual({r["id"]: r["solvent"] for r in self.rows("anonymised/index.csv")}, {ids["a"]: "D2O", ids["b"]: "CDCl3"})
        self.assertEqual({r["note"] for r in self.rows()}, {"TMS", ""})
        fixes = json.loads(self.s3.objects("data")["original/_sources/test/corrections.json"])["samples"]
        self.assertEqual(fixes, {ids["a"]: {"solvent": "D2O"}})
        self.call(importer.rebuild, ids=[ids["a"]])
        self.assertIn(b"<D2O>", self.s3.objects("data")[f"anonymised/{ids['a']}/1/acqus"])

    def test_changed_sample_is_reported(self):
        self.call(importer.run_import, TestSource([Sample("a", version="1")]))
        self.assertIn("CHANGED at the source", self.call(importer.run_import, TestSource([Sample("a", version="2")]))[1])


class Bags(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def call(self, function, *args, broken=0):
        script, said = self.root / "reader.py", io.StringIO()
        script.write_text(READER.replace("BROKEN", str(broken)).replace("NOISY", "False"))
        with contextlib.redirect_stdout(said), mock.patch.dict(os.environ, {"NMR_CLI": f"{sys.executable} {script}"}):
            return function(*args), said.getvalue()

    def dataset(self, *command, broken=0):
        return self.call(cli.main, ["dataset", *command, "--root", str(self.root / "data")], broken=broken)

    def test_jeol_varian_and_bucket(self):
        source = self.root / "menthol"
        two = PROCPAR.replace('"C13"', '"H1"').replace("1 0 \n", "1 64 \n").replace('"s2pul"', '"gHSQCAD"') + 'dn 2 2 8 0 0 2 1 0 1 64\n1 "C13"\n0 \n'
        for n, text in (("1", PROCPAR), ("2", two)):
            (source / n).mkdir(parents=True)
            (source / n / "fid").write_bytes(n.encode())
            (source / n / "procpar").write_text(text)
        (source / "x.jdf").write_bytes(make_jdf())
        self.dataset("add", str(source), "--source", "t")
        code, said = self.dataset("run", "--all")
        self.assertEqual(code, 0, said)
        data = self.root / "data"
        original = read_csv(data / "original/index.csv")
        sid = original[0]["id"]

        s3 = FakeS3()
        there = s3.objects("b")
        there.update({p.relative_to(data).as_posix(): p.read_bytes() for p in data.rglob("*") if p.is_file()})
        there[f"standardised/{sid}/left"] = b"by an older bag"
        there["standardised/collections.json"] = b'{"t": {"licence": "CC0-1.0"}}'
        there["original/_sources/t/corrections.json"] = json.dumps({"samples": {sid: {"exclude": ["1"]}}}).encode()
        before = {k: v for k, v in there.items() if not k.startswith("standardised/")}

        def build(broken=0, **options):
            a = argparse.Namespace(**{"bucket": "b", "ids": [], "source": ["t"], "all": False, "force": False, "jobs": 2,
                                      "root": str(self.root / "work"), **options})
            return self.call(bucket_bags.bag_bucket, a, load_rules(RULES), s3, broken=broken)

        code, said = build(broken=9)
        self.assertEqual(code, 1, said)
        self.assertIn(f"standardised/{sid}/left", there)  # the old bag stays until a new one is valid
        del there["original/_sources/t/corrections.json"], before["original/_sources/t/corrections.json"]
        code, said = build()
        self.assertEqual(code, 0, said)
        self.assertNotIn(f"standardised/{sid}/left", there)
        self.assertEqual({k: v for k, v in there.items() if not k.startswith(("standardised/", "history/"))}, before)
        self.assertEqual({(e["what"], e["where"]) for e in history.read(s3, "b", sid)},
                         {("files changed", f"standardised/{sid}/"), ("entry added", "standardised/index.csv")})
        self.assertGreaterEqual(s3.copied, 5)
        row = read_table(s3, "b", "standardised/index.csv")[0][0]
        self.assertEqual((row["not_in_viewer"], row["pulse_programs"] != ""), ("2_hsqc", True))
        self.assertIn("1 already up to date", build()[1])
        merge_table(s3, "b", "standardised/index.csv", [{**row, "pulse_programs": ""}], {sid}, list(row))
        self.assertIn("1 already up to date", build()[1])  # but the row gets what the clean copy says
        self.assertEqual(read_table(s3, "b", "standardised/index.csv")[0], [row])
        there["standardised/collections.json"] = b"{}"
        self.assertIn("1 built", build()[1])

        put, asked, listed = s3.put_object, [], there["original/index.csv"]

        def refuse(**what):
            asked.append(what["Key"])
            raise ClientError({"Error": {"Code": "QuotaExceeded"}, "ResponseMetadata": {"HTTPStatusCode": 403}}, "PutObject")

        other = sid[:-1] + ("2" if sid[-1] != "2" else "3")  # a second sample, for which nothing may be sent
        for key in [k for k in there if k.startswith(f"original/{sid}/")]:
            there[key.replace(sid, other)] = there[key]
        merge_table(s3, "b", "original/index.csv", [{**original[0], "id": other}], {other}, list(original[0]))
        there["standardised/collections.json"] = b'{"t": {"licence": "CC-BY-4.0"}}'
        s3.put_object = refuse
        code, said = build(jobs=1)
        s3.put_object = put
        self.assertEqual((code, len({k.split("/")[1] for k in asked})), (1, 1), said)
        self.assertIn("0 built, 1 failed", said)
        self.assertIn("the storage is full", said)
        for key in [k for k in there if other in k]:
            there.pop(key)
        there["original/index.csv"] = listed
        there["standardised/collections.json"] = b"{}"
        self.assertIn("1 built", build(force=True)[1])

        for key, body in there.items():
            (data / key).parent.mkdir(parents=True, exist_ok=True)
            (data / key).write_bytes(body)
        self.assertEqual(self.dataset("validate", "--all"), (0, "1 checked, 0 with problems\n"))
        payload = next((data / "standardised" / sid / "data").iterdir())
        schema = json.loads((payload / "nmrxiv-meta/bio-schema.json").read_text())
        self.assertEqual([p["description"] for p in schema["hasPart"]], ["1_13c", "2_hsqc", "3_1h"])
        hsqc = schema["hasPart"][1]
        self.assertEqual(hsqc["measurementTechnique"]["@id"], "CHMO:0000604")
        self.assertEqual(hsqc["keywords"], ["cdcl3", "2D", "1H", "13C"])
        rows = [{**r, "anonymised": "held"} for r in original]
        merge_table(s3, "b", "original/index.csv", rows, {sid}, list(rows[0]))
        with self.assertRaises(UsageError):
            build(ids=[sid])

    def test_raw_varian_2d_is_named_after_its_folder(self):
        def spectrum(folder, dimension, name):
            return {"info": {"dimension": dimension, "name": name}, "selector": {"files": [f"data/menthol/{folder}/fid"]}}
        spectra = [spectrum("4_hsqc", 2, "gc2hsqcse"), spectrum("1_1h", 1, "1_1h")]
        tidy = bags.tidy_nmrium({"nmriumState": {"data": {"sources": [], "spectra": spectra}}})
        names = [s["info"]["name"] for s in tidy["nmriumState"]["data"]["spectra"]]
        self.assertEqual(names, ["1_1h", "menthol/4_hsqc"])

    def test_published_bag_is_kept_as_it_is(self):
        files = {"data/m/1_1h/fid": b"1", "data/m/nmrxiv-meta/bio-schema.json": json.dumps({"hasPart": [None, {"description": "1_1h"}]}).encode(),
                 "data/m/nmrxiv-meta/S1.nmrium": json.dumps({"nmriumState": {"data": {"spectra": []}}}).encode()}
        lines = "".join(f"{hashlib.sha256(v).hexdigest()} {k}\n" for k, v in files.items()).encode()
        files |= {"bagit.txt": b"BagIt-Version: 1.0\n", "bag-info.txt": b"Source-Organization: nmrXiv\n", "manifest-sha256.txt": lines}
        files["tagmanifest-sha256.txt"] = f"{hashlib.sha256(lines).hexdigest()} manifest-sha256.txt\n".encode()
        home = self.root / "original/N22222222/files"
        home.mkdir(parents=True)
        with zipfile.ZipFile(home / "S1.zip", "w") as z:
            for name, body in files.items():
                z.writestr(name, body)
        row = {"id": "N22222222", "source": "nmrxiv", "sharing": "internal only"}
        made, problems = bags.make_bag(self.root, row, {}, {}, {}, [], None, {})
        self.assertEqual((problems, made["not_in_viewer"], made["sharing"]), ([], "1_1h", "internal only"))
        bag = self.root / "standardised/N22222222"
        self.assertEqual({p.relative_to(bag).as_posix(): p.read_bytes() for p in bag.rglob("*") if p.is_file()}, files)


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


class Chemotion(unittest.TestCase):
    CC = {"rightsIdentifier": "CC-BY-SA-4.0"}

    def metadata(self, licence, *names):
        analyses = [{"name": n, "analyses": f"analysis_{i}", "license": licence, "description": "",
                     "variableMeasured": [{"name": "Title", "value": "AB-1;x"}]} for i, n in enumerate(names)]
        molecule = {"name": "menthol", "inChIKey": "KEY", "smiles": "C", "molecularFormula": "CH4"}
        return {"@id": "https://doi.org/10.1/x", "name": "AB-1", "license": licence, "dateModified": "2024", "author": [{"name": "A B"}],
                "hasPart": {"folderName": "sample_1", "about": {"hasBioChemEntityPart": molecule, "hasPart": analyses}}}

    def bag(self, folder, metadata, files, manifest=""):
        path = Path(folder) / "bag.zip"
        with zipfile.ZipFile(path, "w") as z:
            z.writestr("data/publication-metadata.json", json.dumps(metadata))
            z.writestr("manifest-md5.txt", manifest)
            for name, content in files.items():
                z.writestr(name, content)
        return path

    def test_metadata(self):
        sample = Sample("CRD-1")
        chemotion.describe(sample, self.metadata(self.CC, "1H--13C heteronuclear single quantum coherence", "mass spectrometry (MS)"))
        self.assertEqual((sample.name, sample.inchikey, sample.licence, sample.credit, sample.hold),
                         ("menthol", "KEY", "CC-BY-SA-4.0", "A B", ""))
        self.assertIn("share alike", sample.sharing)
        self.assertIn("AB-1 x", sample.clues)
        for licence in ("", {"rightsIdentifier": "CC-BY-ND-4.0"}):
            sample = Sample("CRD-1")
            chemotion.describe(sample, self.metadata(licence, "13C NMR"))
            self.assertTrue(sample.hold)

    def test_calculated_spectra_are_not_taken(self):
        self.assertTrue(chemotion.is_nmr({"name": "1H NMR", "description": "calculated: C 70.1, found: C 70.0"}))
        self.assertFalse(chemotion.is_nmr({"name": "1H NMR", "description": "Calculated NMR spectrum"}))

    def test_bag(self):
        raw = io.BytesIO()
        with zipfile.ZipFile(raw, "w") as z:
            z.writestr("10/acqus", "x")
            z.writestr("10/pdata/1/1r", "x")
        first, second, mass = (f"data/sample_1/analysis_{i}/dataset_{i}/" for i in range(3))
        files = {first + "a.zip": raw.getvalue(), first + "a.dx": "x", first + "a.infer.json": "{}", second + "b.dx": "x",
                 second + "b.edit.jdx": "x", second + "b.processed_1.jdx": "x", mass + "ms.jdx": "x"}
        with tempfile.TemporaryDirectory() as work:
            metadata = self.metadata(self.CC, "1H NMR", "13C NMR", "mass spectrometry (MS)")
            out = Path(work) / "out"
            left_out = chemotion.unpack_bag(self.bag(work, metadata, files), out)
            self.assertEqual(left_out, [first + "a.dx", second + "b.edit.jdx", second + "b.processed_1.jdx"])
            self.assertTrue((out / first / "a.dx").is_file())
            self.assertFalse((out / first / "a.infer.json").exists() or (out / mass).exists())
            with self.assertRaises(Blocked):
                chemotion.unpack_bag(self.bag(work, metadata, files, f"{'0' * 32}  {second}b.dx\n"), out)
            with self.assertRaises(Blocked):
                chemotion.unpack_bag(self.bag(work, metadata, {mass + "ms.jdx": "x"}), out)

    def test_rows_of_a_2d_file_are_not_sample_codes(self):
        self.assertEqual(anonymise.values_only("##PAGE= F1=2162.75\n##PAGE= F12-16\n##ALPHA= 1"), "\n F12-16\n 1")

    def test_edited_copy_is_used_if_there_is_nothing_else(self):
        self.assertEqual(chemotion.leave_out(["d/a.edit.jdx", "d/a.peak.jdx"], lambda name: False), ["d/a.peak.jdx"])

    def test_known_samples_are_skipped(self):
        source = chemotion.Chemotion()
        source.urls = lambda: [f"{chemotion.SITE}/zip/samples/2024/1/publication_Sample_{n}.zip" for n in (1, 2, 2)]
        self.assertEqual([s.path for s in source.samples({"CRD-1"})], ["CRD-2"])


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


class Compounds(unittest.TestCase):
    MENTHOL, OTHER_MENTHOL = "NOOLISFMXDJSKH-KXUCPTDWSA-N", "NOOLISFMXDJSKH-UTLUCORTSA-N"
    ANISOLE = "RDOXTESZEPMUJZ-UHFFFAOYSA-N"

    def build(self, s3, rows):
        s3.objects("b")[compounds.INDEX] = table_bytes(rows, registry.INDEX_COLUMNS)
        with contextlib.redirect_stdout(io.StringIO()):
            compounds.run(argparse.Namespace(bucket="b", look_up=False), {}, s3)
        return [read_table(s3, "b", key)[0] for key in (compounds.COMPOUNDS, compounds.LINKS)]

    def test_compounds(self):
        rows = [
            {"id": "N1", "source": "x", "compound_name": "26li", "inchikey": self.MENTHOL, "cas": "2216-51-5"},
            {"id": "N2", "source": "y", "compound_name": "menthol", "inchikey": self.MENTHOL},
            {"id": "N3", "source": "y", "compound_name": "neomenthol", "inchikey": self.OTHER_MENTHOL},
            {"id": "N4", "source": "y", "compound_name": "menthol; anisole", "inchikey": f"{self.MENTHOL}; {self.ANISOLE}",
             "cas": "100-66-3"},
            {"id": "N5", "source": "z", "compound_name": "l-menthol", "cas": "2216-51-5"},
            {"id": "N6", "source": "z", "compound_name": "anisole", "cas": "100-66-3"},
            {"id": "N7", "source": "z", "compound_name": "sample 7"}]
        s3 = FakeS3()
        table, links = self.build(s3, rows)
        by_key = {c["inchikey"] or c["cas"]: c for c in table}
        menthol, other = by_key[self.MENTHOL], by_key[self.OTHER_MENTHOL]
        self.assertEqual((menthol["name"], menthol["samples"], menthol["sample_ids"], menthol["sources"]),
                         ("menthol", "4", "N1; N2; N4; N5", "x; y; z"))
        self.assertEqual((menthol["same_skeleton"], other["same_skeleton"]), (other["compound_id"], menthol["compound_id"]))
        # the CAS number of the mixture could belong to either compound, so it says nothing about anisole
        self.assertEqual(by_key["100-66-3"]["sample_ids"], "N6")
        self.assertEqual([(x["compound_id"], x["matched_by"]) for x in links if x["sample_id"] == "N7"], [("", "")])
        self.assertEqual(sum(x["sample_id"] == "N4" for x in links), 2)

        ids = {c["inchikey"] or c["cas"]: c["compound_id"] for c in table}
        rows[3]["inchikey"] = rows[3]["cas"] = ""
        rows.append({"id": "N8", "source": "x", "compound_name": "anisole", "inchikey": self.ANISOLE, "cas": "100-66-3"})
        again = {c["inchikey"]: c for c in self.build(s3, rows[::-1])[0]}
        self.assertEqual(again[self.MENTHOL]["compound_id"], ids[self.MENTHOL])
        self.assertIn(again[self.ANISOLE]["compound_id"], (ids["100-66-3"], ids[self.ANISOLE]))
        self.assertEqual(again[self.ANISOLE]["samples"], "2")

    def test_day_of_identification(self):
        s3, rows = FakeS3(), [{"id": "N1", "source": "x", "inchikey": self.MENTHOL}, {"id": "N2", "source": "x", "compound_name": "sample 2"}]

        def days():
            return {x["sample_id"]: x["identified"] for x in self.build(s3, rows)[1]}

        self.assertEqual(days(), {"N1": "", "N2": ""})
        rows[1]["inchikey"] = self.ANISOLE
        rows.append({"id": "N3", "source": "x", "inchikey": self.ANISOLE})  # new, and came with its compound
        first = days()
        self.assertRegex(first.pop("N2"), r"^20\d\d-\d\d-\d\d$")
        self.assertEqual(first, {"N1": "", "N3": ""})
        links = [{**x, "identified": x["identified"] and "2026-12-30"} for x in read_table(s3, "b", compounds.LINKS)[0]]
        s3.objects("b")[compounds.LINKS] = table_bytes(links, compounds.LINK_COLUMNS)
        self.assertEqual(days(), {"N1": "", "N2": "2026-12-30", "N3": ""})  # kept in later runs

    def test_placeholders_are_not_compounds(self):
        ethane = "OTMSDBZUPAUEDD-UHFFFAOYSA-N"
        table, links = self.build(FakeS3(), [{"id": "N1", "source": "x", "compound_name": "ethane", "inchikey": ethane},
                                             {"id": "N2", "source": "x", "inchikey": f"{ethane}; {self.MENTHOL}"}])
        self.assertEqual([c["inchikey"] for c in table], [self.MENTHOL])
        self.assertEqual([(x["compound_id"], x["compounds_in_sample"]) for x in links], [("", ""), (table[0]["compound_id"], "2")])
        self.assertIn("lists ethane, a placeholder", links[0]["note"])

    @unittest.skipUnless(importlib.util.find_spec("rdkit"), "needs RDKit")
    def test_looked_up_structure(self):
        s3, rows = FakeS3(), [{"id": "N1", "source": "x", "compound_name": "anisole", "cas": "100-66-3"}]
        before = self.build(s3, rows)[0][0]

        def service(path):
            return {"info": {"version": "9"}} if path == "/openapi.json" else {"canonical_smiles": "COc1ccccc1", "cids": ["7519"]}

        answers = compounds.look_up(["100-66-3"], service, pause=0)
        self.assertEqual((answers[0]["inchikey"], answers[0]["formula"]), (self.ANISOLE, "C7H8O"))
        s3.objects("b")[compounds.LOOKED_UP] = table_bytes(answers, compounds.LOOKED_UP_COLUMNS)
        table, links = self.build(s3, rows)
        self.assertEqual((table[0]["compound_id"], table[0]["inchikey"]), (before["compound_id"], self.ANISOLE))
        self.assertEqual(links[0]["matched_by"], "CAS number, structure looked up")

    @unittest.skipUnless(importlib.util.find_spec("rdkit"), "needs RDKit")
    def test_smiles_that_does_not_fit(self):
        key, inchi = "QNAYBMKLOCPYGJ-REOHCLBHSA-N", "InChI=1S/C3H7NO2/c1-2(4)3(5)6/h2H,4H2,1H3,(H,5,6)/t2-/m0/s1"
        right, mirrored, flat = "C[C@H](N)C(=O)O", "C[C@@H](N)C(=O)O", "CC(N)C(=O)O"
        self.assertEqual(compounds.disagreement(right, inchi, key), "")
        self.assertEqual(compounds.disagreement(mirrored, inchi, key), "SMILES is the mirror image of the InChI")
        self.assertIn("SMILES leaves", compounds.disagreement(flat, inchi, key))
        self.assertIn("InChI leaves", compounds.disagreement(right, inchi.split("/t")[0], "QNAYBMKLOCPYGJ-UHFFFAOYSA-N"))
        self.assertIn("cannot read", compounds.disagreement("C(C)(C)(C)(C)C", inchi, key))
        self.assertIn("belong together", compounds.disagreement(right, inchi, self.ANISOLE))
        rows = [{"id": f"N{n}", "source": "x", "inchikey": key, "inchi": inchi, "smiles": x} for n, x in enumerate([mirrored, mirrored])]
        s3 = FakeS3()
        self.assertEqual([c["review"] for c in self.build(s3, rows)[0]], ["SMILES is the mirror image of the InChI"])
        table, _ = self.build(s3, [*rows, {**rows[0], "id": "N9", "smiles": right}])
        self.assertEqual([(c["smiles"], c["review"]) for c in table], [(right, "")])

    @unittest.skipUnless(importlib.util.find_spec("rdkit"), "needs RDKit")
    def test_non_standard_inchi(self):
        table, _ = self.build(FakeS3(), [{"id": "N1", "source": "x", "smiles": "COc1ccccc1", "inchikey": "RDOXTESZEPMUJZ-UHFFFAOYNA-N",
                                          "inchi": "InChI=1/C7H8O/c1-8-7-5-3-2-4-6-7/h2-6H,1H3"}])
        self.assertEqual([(c["inchikey"], c["inchi"][:9], c["review"]) for c in table], [(self.ANISOLE, "InChI=1S/", "")])

    def test_stereo_from_names(self):
        flat = {"source": "x", "inchikey": self.ANISOLE, "inchi": "InChI=1S/C7H8O/c1-8-7-5-3-2-4-6-7/h2-6H,1H3"}
        rows = [{**flat, "id": "N1", "compound_name": "(Rp)-phane"}, {**flat, "id": "N2", "compound_name": "C7H8O"}]
        s3 = FakeS3()
        first = self.build(s3, rows)[0]
        self.assertEqual([(c["stereo"], c["samples"], c["review"]) for c in first],
                         [("", "2", "a sample name states (Rp), the others leave it open")])
        rows += [{**flat, "id": "N3", "compound_name": "(Sp) phane"}, {**flat, "id": "N4", "original_name": "SG-V1 rac"}]
        table, links = self.build(s3, rows)
        by = {c["stereo"]: c for c in table}
        self.assertEqual({k: c["sample_ids"] for k, c in by.items()}, {"Rp": "N1", "": "N2", "Sp": "N3", "rac": "N4"})
        self.assertEqual(by[""]["compound_id"], first[0]["compound_id"])
        self.assertEqual(by["Rp"]["review"], "stereochemistry (Rp) comes only from the sample name")
        self.assertEqual({x["sample_id"]: x["compound_id"] for x in links}, {c["sample_ids"]: c["compound_id"] for c in table})
        again = {c["stereo"]: c["compound_id"] for c in self.build(s3, rows[::-1])[0]}
        self.assertEqual(again, {k: c["compound_id"] for k, c in by.items()})

    def test_names_do_not_split_a_stated_structure(self):
        row = {"source": "x", "inchikey": self.MENTHOL, "inchi": "InChI=1S/C10H20O/c1/t8-,9+,10-/m1/s1"}
        table, _ = self.build(FakeS3(), [{**row, "id": "N1", "compound_name": "DL-Menthol"}, {**row, "id": "N2", "compound_name": "menthol"}])
        self.assertEqual([c["samples"] for c in table], ["2"])
        self.assertIn("says racemic", table[0]["review"])

    def test_stated_stereo(self):
        for name, stereo in {"(R_S)-R16": "R_S", "(S_S)-R16": "S_S", "rac-X": "rac", "(±)-X": "rac", "(−)-pinene": "-", "L-Serine": "L",
                             "(2R)-x": "", "TSK-R25-A": "", "diketo_L_selectride": "", "4-(p)-x": "", "trace": ""}.items():
            self.assertEqual(compounds.stated_stereo({"compound_name": name}), stereo, name)

    def test_two_runs_at_once(self):
        s3 = FakeS3()
        s3.before_put = lambda: s3.objects("b").update({compounds.COMPOUNDS: b"compound_id,inchikey,cas"})
        with self.assertRaises(UsageError):
            self.build(s3, [{"id": "N1", "source": "x", "inchikey": self.MENTHOL}])


class Statistics(unittest.TestCase):
    def test_names(self):
        for program, dimension, nuclei, expected in [
                ("zg30", 1, ["1H"], "1H"), ("noesypr1d", 1, ["1H"], "1H"), ("deptsp135", 1, ["13C"], "DEPT"), ("jmod", 1, ["13C"], "APT"),
                ("hsqcedetgpsisp2.3", 2, ["1H", "13C"], "HSQC"), ("hsqcdietgpsisp.2", 2, ["1H", "13C"], "HSQC"),
                ("hsqcetgpml", 2, ["1H", "13C"], "HSQC-TOCSY"), ("dipsi2phpr", 2, ["1H", "1H"], "TOCSY"),
                ("ledbpgp2s", 2, ["1H", "1H"], "DOSY"), ("unknown", 2, ["1H", "1H"], "Other 2D"), ("", 1, [], "Other 1D")]:
            self.assertEqual(stats.experiment_name(program, dimension, nuclei), expected, program)
        self.assertEqual([stats.magnet(m) for m in ("399.9", "601", "61", "", "431")], ["400", "600", "60", "", "Other"])
        self.assertEqual(stats.weight_class(99), "under 100")
        self.assertEqual(stats.weight_class(100), "100–200")
        self.assertEqual(stats.weight_class(1200), "1000 or more")
        self.assertEqual(stats.atoms("2C2H6O.HCl"), {"C": 4, "H": 13, "O": 2, "Cl": 1})
        self.assertEqual(stats.licence_name("Creative Commons Attribution Non Commercial Share Alike 4.0 International (CC BY-NC-SA 4.0)"), "CC BY-NC-SA")
        self.assertEqual(stats.licence_name("CC-BY-4.0"), "CC BY")
        names = {"5 mm PABBO BB-1H/D Z-GRD Z108618/0120", "Z108618_0120", "CP TCI 600S3", ""}
        full = stats.full_probe_names(names)
        self.assertEqual(full["Z108618_0120"], "5 mm PABBO BB-1H/D Z-GRD Z108618/0120")
        self.assertEqual({n: stats.probe_type(full[n]) for n in names}, {
            "5 mm PABBO BB-1H/D Z-GRD Z108618/0120": "Broadband observe, room temperature", "Z108618_0120": "Broadband observe, room temperature",
            "CP TCI 600S3": "Inverse, cryogenic", "": "Not stated"})
        self.assertEqual(stats.fact_row(["Proton", "Carbon13"], 2, "", "None", "")["nuclei"], "1H-13C")

    @unittest.skipUnless(importlib.util.find_spec("rdkit"), "needs RDKit")
    def test_figures(self):
        s3, spectrum = FakeS3(), "##.OBSERVE NUCLEUS= ^13C\n##.SOLVENT NAME= CDCl3\n##END=\n"
        index = [{"id": "N2", "source": "x", "anonymised": "clean", "licence": "CC-BY-4.0"},
                 {"id": "N3", "source": "y", "anonymised": "clean", "licence": "CC-BY-4.0"},
                 {"id": "N4", "source": "y", "anonymised": "held", "licence": ""},
                 # imported after the compound table was made: one of a known compound, two of a new one, one without a structure
                 {"id": "N5", "source": "z", "anonymised": "clean", "licence": "cc-zero", "inchikey": "K1", "formula": "C10H20O"},
                 {"id": "N6", "source": "z", "anonymised": "clean", "licence": "cc-by-4.0", "inchikey": "K2", "formula": "C2H6O"},
                 {"id": "N7", "source": "z", "anonymised": "clean", "licence": "cc-by-4.0", "inchikey": "K2", "formula": "C2H6O"},
                 {"id": "N8", "source": "z", "anonymised": "clean", "licence": "cc-by-4.0"}]
        s3.objects("b").update({
            "original/index.csv": table_bytes(index, registry.INDEX_COLUMNS),
            "original/compounds.csv": table_bytes([{"compound_id": "C1", "formula": "C10H20O", "inchikey": "K1", "samples": "2", "sources": "x; y"}],
                                                  compounds.COMPOUND_COLUMNS),
            "original/compound-samples.csv": table_bytes([{"compound_id": "C1", "sample_id": s, "source": "-"} for s in ("N2", "N3")]
                                                         + [{"compound_id": "", "sample_id": "N4", "source": "y"}],
                                                         compounds.LINK_COLUMNS),
            "anonymised/N2/1/acqus": b"##$NUC1= <1H>\n##$PULPROG= <zg30>\n##$SOLVENT= <DMSO>\n##$BF1= 400.1\n##$TE= 298.1\n##$NS= 16\n",
            "anonymised/N2/1/fid": b"1", "anonymised/N2/jcamp/1.jdx": spectrum.encode(), "anonymised/N3/jcamp/1.jdx": spectrum.encode()})
        with tempfile.TemporaryDirectory() as root:
            def run(group=()):
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(stats.run(argparse.Namespace(bucket="b", root=root, licence=["y=CC0-1.0"], group=group), {}, s3), 0)
                rows = json.loads((Path(root) / "stats.json").read_text(encoding="utf-8"))["rows"]
                return {(r["chart"], r["source"], r["label"]): r["count"] for r in rows}

            counts = run()
            before = dict(s3.objects("b"))
            # the second run remembers the spectra, and reads none of them again
            with mock.patch.object(stats, "bruker_facts", side_effect=AssertionError), mock.patch.object(stats, "jcamp_facts", side_effect=AssertionError):
                self.assertEqual(run(), counts)
            grouped = run(["both=x,y"])
            self.assertEqual([grouped["totals", "both", x] for x in ("compounds", "samples", "spectra")], [1, 3, 2])
            self.assertEqual((grouped["totals", "all", "compounds"], grouped["sources_per_compound", "all", "2"]), (2, 1))
            self.assertEqual(s3.objects("b"), before)
        # the JCAMP file beside raw data is not a second spectrum
        self.assertEqual([counts["totals", s, "spectra"] for s in ("all", "x", "y")], [2, 1, 1])
        self.assertEqual([counts["totals", s, "compounds"] for s in ("all", "x", "y", "z")], [2, 1, 1, 2])
        self.assertEqual((counts["totals", "all", "samples"], counts["totals", "all", "samples with spectra"]), (7, 2))
        self.assertEqual((counts["structure", "all", "With a known structure"], counts["structure", "all", "Without a structure"]), (5, 2))
        self.assertEqual((counts["totals", "all", "samples not in the compound table"], counts["samples_per_compound", "all", "3"]), (4, 1))
        self.assertEqual((counts["solvent", "x", "DMSO-d6"], counts["temperature", "x", "298 K"], counts["magnet", "x", "400"]), (1, 1, 1))
        self.assertEqual((counts["weight", "all", "100–200"], counts["licence", "y", "CC0"], counts["licence", "z", "CC0"]), (1, 1, 1))
        self.assertEqual(counts["exports", "x", "without raw data of the same nuclei"], 1)

    def test_statistics_page(self):
        s3 = FakeS3()
        page = """<p data-draw="n"></p><script>const S = ['x']; dash.draw('n', (el) => { el.textContent = dash.data('stats').data[0].count; });</script>"""
        rows = [{"chart": "totals", "source": s, "group": "", "label": "</script>", "count": 7} for s in ("x", "new")]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "stats.json").write_text(json.dumps({"made": "2026-01-01T00:00:00+00:00", "command": "c", "rows": rows}), encoding="utf-8")
            (root / "d3.js").write_text("var d3 = {};", encoding="utf-8")

            def run(text):
                (root / "index.html").write_text(text, encoding="utf-8")
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    stats_page.run(argparse.Namespace(root=folder, page=str(root / "index.html"), d3=str(root / "d3.js"), bucket="b"), {}, s3)
                return out.getvalue()

            self.assertIn("does not name the source new;", run(page))
            self.assertEqual(sorted(s3.objects("b")), ["statistics/page.html", "statistics/stats.json"])
            made = s3.objects("b")["statistics/page.html"].decode()
            self.assertIn(page, made)
            self.assertNotIn("%%", made)
            # a figure cannot end the script it stands in
            self.assertEqual(made.count("</script>"), 3)
            self.assertEqual(json.loads((root / "dashboard.json").read_text(encoding="utf-8"))["rows"], rows)
            with self.assertRaisesRegex(stats_page.UsageError, "dash.report"):
                run(page + "<script>dash.report()</script>")


if __name__ == "__main__":
    unittest.main()


class Formulas(unittest.TestCase):
    def test_rules(self):
        def shows(experiment, program="", nuclei="1H-13C"):
            return formulas.shows({"experiment": experiment, "program": program, "nuclei": nuclei})

        self.assertEqual(shows("HSQC", "hsqcedetgpsisp2.3"), {"HSQC", "multiplicity"})
        self.assertEqual(shows("HSQC", "hsqcetgpsi2"), {"HSQC"})
        self.assertEqual(shows("HMQC"), {"HSQC"})
        self.assertEqual(shows("HMBC", nuclei="1H-15N"), set())
        self.assertEqual(shows("DEPT", "deptsp135", "13C"), {"multiplicity"})
        self.assertEqual(shows("DEPT", "deptqgpsp", "13C"), {"multiplicity", "13C"})
        self.assertEqual(shows("APT", "jmod", "13C"), {"multiplicity", "13C"})
        full = {"HSQC", "HMBC", "13C", "multiplicity"}
        self.assertEqual(formulas.lacking(full, full, "C10H16O", False, 11), [])
        self.assertEqual(formulas.lacking({"multiplicity", "HMBC"}, full - {"13C"}, "C40H60KS", True, 40), [
            "HSQC is not Bruker data", "no 13C", "contains K, S", "40 or more heavy atoms", "several parts"])

    @unittest.skipUnless(importlib.util.find_spec("rdkit"), "needs RDKit")
    def test_list(self):
        def of(smiles, formula="", inchi=""):
            return formulas.formula_of({"smiles": smiles, "formula": formula, "inchi": inchi})

        self.assertEqual(of("CCO", "C2H6O"), ("C2H6O", "", ""))
        self.assertEqual(of("CCN.Cl", "C2H7N.ClH"), ("C2H8ClN", "C2H7N", "2 parts"))
        self.assertEqual(of("[2H]C([2H])([2H])O", "CHD3O"), ("CH4O", "", "contains deuterium, given as H"))
        self.assertEqual(of("C[N+](C)(C)C", "C4H12N"), ("C4H12N", "", "charge +1"))
        self.assertIn("disagree", of("CCO", "", "InChI=1S/CH4O/c1-2/h2H,1H3")[2])
        self.assertEqual(of("", "C2H6O")[0], "C2H6O")

        index = [{"id": i, "anonymised": state} for i, state in (("N1", "clean"), ("N2", "blocked"), ("N3", "clean"), ("N4", "clean"))]
        links = [{"compound_id": "C1", "sample_id": i, "compounds_in_sample": n} for i, n in (("N4", "1"), ("N1", "1"), ("N2", "1"), ("N3", "2"))]
        spectra = [{"id": i, "path": f"anonymised/{i}/{e}", "experiment": e, "program": "jmod", "nuclei": "", "format": "Bruker", "processed": "yes" if i == "N1" else ""}
                   for i in ("N1", "N2", "N3", "N4") for e in ("APT", "HSQC", "HMBC")]
        disputed = [{"id": "N4", "experiment": "APT"}]
        rows = formulas.list_formulas(index, [{"compound_id": "C1", "smiles": "CCO", "formula": "C2H6O", "inchi": "", "name": "ethanol"}], links, spectra, disputed)
        # neither blocked samples nor mixtures; and nothing but the listed columns
        self.assertEqual([(r["id"], r["formula"], r["usable"], r["raw_only"]) for r in rows],
                         [("N1", "C2H6O", "yes", ""), ("N4", "C2H6O", "", "HSQC;HMBC")])
        self.assertEqual((rows[0]["note"], rows[1]["note"]), ("", "left out, also under another compound: APT"))
        self.assertEqual((list(rows[0]), rows[0]["heavy_atoms"]), (formulas.COLUMNS, 3))
