"""The Zenodo source, tested on made-up records."""
import argparse
import contextlib
import hashlib
import http.client
import io
import json
import re
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

from app.modules.dataset.common import Blocked
from app.modules.dataset.sources import zenodo
from app.modules.dataset.sources.zenodo_groups import group, label_of, readable
from tests.test_dataset import enter_context

ACQUS = "##TITLE= x\n##END=\n"


def bruker(*folders: str) -> dict[str, str]:
    return {f"{folder}/{name}": ACQUS + folder for folder in folders for name in ("acqus", "fid")}


def samples(*folders: str, **options) -> dict[str, list[str]]:
    return {label: g.experiments for label, g in group(list(bruker(*folders)), options, "archive").items()}


class Labels(unittest.TestCase):
    def test_folder_names(self):
        for path, label in {
                "data/3a/1": "3a", "data/3a/13C NMR/1": "3a", "10a_Carbon/1": "10a", "raw/Compound 4/HSQC/3": "4",
                "x/1d/1H/10": "1d", "3a-3p/3b/13C": "3b", "x/5c/major/1": "5c major", "NMR/1H/1": "",
                "x/1H-imidazole-4-carbonitrile/1": "1H-imidazole-4-carbonitrile", "14k/1H.fid": "14k"}.items():
            with self.subTest(path):
                self.assertEqual(label_of(path, False)[0], label)

    def test_single_files(self):
        self.assertEqual(label_of("x/S5_proton-1-1.jdf", True)[0], "S5")

    def test_isotope_or_compound(self):
        """13c beside 13a is a compound; 13C beside 1H is a spectrum."""
        self.assertEqual(set(samples("x/13a/1", "x/13b/1", "x/13c/1", "x/13c/2")), {"13a", "13b", "13c"})
        self.assertEqual(samples("x/7/13C/1", "x/7/1H/1"), {"7": ["x/7/13C/1", "x/7/1H/1"]})

    def test_options(self):
        self.assertEqual(set(samples("a/3/1", "b/4/1", include="/a/")), {"3"})
        self.assertEqual(set(samples("a/3/1", "a/3 crude/1")), {"3"})
        self.assertEqual(set(samples("JA-7-fr2/1", "JA-7-fr3/1", sample=r"/(JA-\d+)")), {"JA-7"})
        self.assertEqual(set(samples("x/1/1", "y/2/1", whole="cubebin")), {"cubebin"})

    def test_solvent_is_no_circular_dichroism(self):
        found = group(["10c CD3OD/nmr_fid.dx", "10c CD/scan.dx"], {"sample": r"/(\d+c) "}, "archive")
        self.assertEqual([g.experiments for g in found.values()], [["10c CD3OD/nmr_fid.dx"]])

    def test_parameters_without_signal(self):
        self.assertEqual(group(["x/3/1/acqus"], {}, "archive"), {})

    def test_names(self):
        self.assertEqual(readable("′".encode().decode("cp437")), "′")
        self.assertEqual(readable("сompound"), "compound")  # the first letter was Cyrillic

    def test_the_list_of_records_can_be_read(self):
        for rid, options in json.loads(zenodo.RECORDS.read_text(encoding="utf-8"))["records"].items():
            self.assertTrue(rid.isdigit())
            self.assertLessEqual(set(options), {"include", "exclude", "sample", "whole", "per_archive", "merge", "keep_mixtures"})
            for key in ("include", "exclude", "sample"):
                re.compile(options.get(key) or "")


class Records(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cache = Path(tmp.name)
        self.files: dict[str, bytes] = {}
        enter_context(self, mock.patch.object(zenodo, "request", self.request))
        enter_context(self, contextlib.redirect_stdout(io.StringIO()))

    def request(self, url, start=0, end=None):
        answer = io.BytesIO(self.files[url][start:end])
        answer.status = 206
        return answer

    def source(self, members: dict[str, str], licence="cc-by-4.0", options=None):
        out = io.BytesIO()
        with zipfile.ZipFile(out, "w") as z:
            for name, content in members.items():
                z.writestr(name, content)
        self.files["http://x/a"] = out.getvalue()
        record = {"id": 5, "doi": "10.5281/zenodo.5", "modified": "2026", "files": [
            {"key": "a.zip", "size": len(out.getvalue()), "checksum": "md5:" + hashlib.md5(out.getvalue()).hexdigest(), "links": {"self": "http://x/a"}}],
            "metadata": {"creators": [{"name": "Doe, J."}], "license": licence and {"id": licence}}}
        self.files[zenodo.API + "5"] = json.dumps(record).encode()
        source = zenodo.Zenodo(self.cache)
        source.records = {"5": options or {}}
        enter_context(self, mock.patch.object(zenodo.labels, "look_up_name", None))
        enter_context(self, mock.patch.object(zenodo.labels, "read_names", lambda names: {}))
        return source

    def fetch(self, source, sample) -> list[str]:
        with tempfile.TemporaryDirectory() as folder:
            source.fetch(sample, Path(folder))
            return [n for p in Path(folder).iterdir() for n in zipfile.ZipFile(p).namelist()]

    def test_samples(self):
        source = self.source({**bruker("data/3a/1", "data/3b/1"), "data/3a/report.pdf": "x"})
        found = {s.path: s for s in source.samples(set())}
        self.assertEqual(set(found), {"5/3a", "5/3b"})
        self.assertEqual((found["5/3a"].licence, found["5/3a"].credit, found["5/3a"].hold), ("cc-by-4.0", "Doe, J.", ""))
        self.assertEqual(found["5/3a"].inchikey, "")
        self.assertIn("no structure stated clearly", found["5/3a"].review)
        self.assertEqual(self.fetch(source, found["5/3a"]), ["3a/1/acqus", "3a/1/fid"])
        self.assertTrue(source.archives)
        self.fetch(source, found["5/3b"])
        self.assertFalse(source.archives)  # deleted with its last sample
        self.assertEqual([p for p in (self.cache / "archives").rglob("*") if p.is_file()], [])

    def test_continued(self):
        """A record of which some samples are in the bucket still gives the others."""
        source = self.source(bruker("3a/1", "3b/1", "3c/1"))
        found = {s.path: s for s in source.samples({"5/3a", "5/3b"})}
        self.assertEqual(self.fetch(source, found["5/3c"]), ["3c/1/acqus", "3c/1/fid"])

    def test_part_of_a_large_archive(self):
        """Only what is needed is downloaded, and it can be read."""
        source = self.source({"skip/a.bin": "x" * 5000, **bruker("3a/1"), "film.mov": "y" * 5000, "x/3a.mol": "m" * 9, "z.bin": "z" * 5000})
        with mock.patch.object(zenodo, "SMALL", 0), mock.patch.object(zenodo, "GAP", 100):
            samples = list(source.samples())
        [archive] = [p for p in (self.cache / "archives").rglob("*") if p.is_file()]
        self.assertEqual([archive.read_bytes().count(c * 5000) for c in (b"x", b"y", b"z")], [0, 0, 0])
        self.assertEqual(sorted(self.fetch(source, samples[0])), ["3a/1/acqus", "3a/1/fid", "x/3a.mol"])

    def test_all_known(self):
        """A record that is in the bucket already is not downloaded."""
        source = self.source(bruker("3a/1", "3b/1"))
        with mock.patch.object(zenodo, "download", side_effect=AssertionError):
            self.assertEqual({s.path for s in source.samples({"5/3a", "5/3b"})}, {"5/3a", "5/3b"})
        self.assertEqual((self.cache / "finished.txt").read_text(), "5\n")

    def test_licences(self):
        for licence, hold, sharing in ((None, "no clear licence", ""), ("cc-by-nd-4.0", "", "no derivatives: internal use only"),
                                       ("other-open", "licence does not clearly allow changed copies: other-open", "")):
            with self.subTest(licence):
                sample, = self.source(bruker("3a/1"), licence).samples(set())
                self.assertEqual((sample.hold, sample.sharing), (hold, sharing))
                for path in self.cache.rglob("*.json"):
                    path.unlink()

    def test_given_structure(self):
        (self.cache / "structures.csv").write_text("record,label,name,smiles,basis\n5,3a,phenol,Oc1ccccc1,the paper's Table 1\n")
        sample, = self.source(bruker("3a/1")).samples(set())
        self.assertEqual((sample.name, sample.inchikey), ("phenol", "ISWSIDIOOBJBQZ-UHFFFAOYSA-N"))
        self.assertEqual(sample.review, "structure from the paper's Table 1")

    def test_name_only_with_a_structure(self):
        record = {"id": 1, "doi": "10.5281/zenodo.1", "metadata": {"license": {"id": "cc-by-4.0"}}}
        beside = zenodo.labels.Match("compound 8", name="References")
        self.assertEqual(zenodo.describe(record, "8", "compound 8", [], beside, None).name, "")
        self.assertEqual(zenodo.describe(record, "3", "Complex 3", [], None, None).name, "")
        self.assertEqual(zenodo.describe(record, "a", "anti-dihydroxylimonene", [], None, None).name, "anti-dihydroxylimonene")
        beside.inchikey, beside.name = "X", "menthol"
        self.assertEqual(zenodo.describe(record, "8", "compound 8", [], beside, None).name, "menthol")

    def test_small_molecule_looked_up(self):
        given = {"smiles": "NCCN", "basis": "a list"}
        self.assertEqual(zenodo.structure_of({"id": 1}, "1", None, given)["formula"], "C2H8N2")

    def test_paper(self):
        def paper(*dois):
            return zenodo.paper_of({"related_identifiers": [{"identifier": d} for d in dois]})

        self.assertEqual(paper("https://mestrelab.com/", "10.5281/zenodo.1", "10.1021/a.1"), "10.1021/a.1")
        self.assertEqual(paper("10.57992/nmrxiv.p231"), "")
        self.assertEqual(paper("10.3390/ ijms1"), "10.3390/ijms1")
        self.assertEqual(paper("https://pubs.acs.org/doi/10.1021/a.1"), "10.1021/a.1")

    def test_archive_number_is_no_compound(self):
        """The structure files of an archive are not looked at under its number."""
        source = self.source({**bruker("0/1"), "x/unnamed.mol": "m"})
        with mock.patch.object(zenodo.labels, "match_paper", return_value={}) as match_paper:
            list(source.samples())
        [path] = match_paper.call_args[0][2]
        self.assertFalse([p for p in path.parts if p.isdigit()])

    def test_lost_comma(self):
        self.assertEqual(zenodo.LOST_COMMA.sub(r"\1,", "3ah 4-(2-oxo-1 3-dioxolan-4-yl)"), "3ah 4-(2-oxo-1,3-dioxolan-4-yl)")

    def test_jcamp_of_another_method(self):
        source = self.source({"3a/a.jdx": "##TITLE=x\n##DATA TYPE=INFRARED SPECTRUM\n", "3b/b.jdx": "##TITLE=x\n##DATA TYPE= NMR SPECTRUM\n"})
        found = {s.path: s for s in source.samples(set())}
        with self.assertRaises(Blocked):
            self.fetch(source, found["5/3a"])
        self.assertEqual(self.fetch(source, found["5/3b"]), ["3b/b.jdx"])

    def test_wrong_checksum(self):
        with tempfile.TemporaryDirectory() as folder:
            self.files["http://x/f"] = b"abc"
            with self.assertRaises(OSError):
                zenodo.download("http://x/f", Path(folder) / "f", 3, "md5:0")

    def test_structures_found_later(self):
        """A structure is filled in where there was none; other rows stay."""
        self.source(bruker("3a/1"))
        (self.cache / "structures.csv").write_text("record,label,name,smiles,basis\n5,3a,phenol,Oc1ccccc1,Table 1\n5,3b,phenol,Oc1ccccc1,Table 1\n")
        rows = [{"id": "N1", "source": "zenodo", "source_path": "5/3a", "original_name": "3a", "compound_name": "3a", "inchikey": ""},
                {"id": "N2", "source": "zenodo", "source_path": "5/3b", "original_name": "3b", "compound_name": "3b", "inchikey": "KEPT"}]
        written = {}
        with mock.patch.object(zenodo, "read_table", lambda s3, bucket, key: (rows if key == zenodo.ORIGINAL else [], [], "")), \
                mock.patch.object(zenodo, "merge_table", lambda s3, bucket, key, new, ids, columns: written.update({key: (new, ids)})):
            zenodo.fill_in(argparse.Namespace(source="zenodo", cache=self.cache, bucket="b", dry_run=False), None, s3=object())
        new, ids = written[zenodo.ORIGINAL]
        self.assertEqual(ids, {"N1"})
        self.assertEqual((new[0]["compound_name"], new[0]["inchikey"]), ("phenol", "ISWSIDIOOBJBQZ-UHFFFAOYSA-N"))
        self.assertEqual(written[zenodo.EVIDENCE][0][0]["value"], "phenol")


class Broken(io.BytesIO):
    """An answer of a server that breaks off after 100,000 bytes."""
    status = 206

    def __init__(self, data: bytes, start: int, end: int) -> None:
        self.cut = end - start > 100_000
        super().__init__(data[start:min(end, start + 100_000)])

    def read(self, n: int = -1) -> bytes:
        if not (chunk := super().read(n)) and self.cut:
            raise http.client.IncompleteRead(b"")
        return chunk


class Parts(unittest.TestCase):
    def test_goes_on_where_the_connection_broke_off(self):
        data, asked = bytes(range(256)) * 2000, []

        def request(url, start, end):
            asked.append(start)
            return Broken(data, start, end)

        with tempfile.TemporaryDirectory() as folder, mock.patch.object(zenodo, "request", request):
            target = Path(folder) / "a.part"
            target.write_bytes(bytes(len(data)))
            zenodo.fetch_part("u", target, 0, len(data))
            self.assertEqual(target.read_bytes(), data)
        self.assertEqual(asked, [0, 100_000, 200_000, 300_000, 400_000, 500_000])

    def test_a_server_that_sends_nothing_is_an_oserror(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(zenodo, "request", side_effect=http.client.IncompleteRead(b"")):
            with self.assertRaises(OSError):
                zenodo.fetch_part("u", Path(folder) / "a.part", 0, 10)
