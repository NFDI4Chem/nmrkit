"""The history of samples, tested on a made-up bucket."""
import argparse
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from app import cli
from app.modules import history
from app.modules.bag_contents import contents_of, differences
from app.modules.dataset import storage
from app.modules.dataset.common import UsageError
from app.modules.dataset.tables import merge_table, table_bytes
from tests.test_dataset_import import FakeS3

A, B, INDEX = "N2345678A", "N2345678B", "original/index.csv"
LINKS = "original/compound-samples.csv"


class HistoryTest(unittest.TestCase):
    def setUp(self):
        self.s3 = FakeS3()
        self.files = self.s3.objects("b")
        self.files[INDEX] = table_bytes([{"id": A, "inchikey": "OLD", "note": ""}, {"id": B, "inchikey": "B", "note": ""}], ["id", "inchikey", "note"])
        history.begin("test", "Ada", "a reason")

    def lines(self, name=A):
        return history.read(self.s3, "b", name)

    def merge(self, *rows, ids=None):
        merge_table(self.s3, "b", INDEX, list(rows), ids or {r["id"] for r in rows}, ["id", "inchikey", "note"])

    def test_tables(self):
        self.merge({"id": A, "inchikey": "NEW", "note": None, "ignored": "x"}, {"id": B, "inchikey": "B", "note": ""})
        line, = self.lines()
        self.assertEqual(line["values"], {"inchikey": ["OLD", "NEW"]})
        self.assertEqual((line["by"], line["why"], line["what"], line["where"]), ("Ada", "a reason", "entry changed", INDEX))
        self.assertTrue(line["code"] and line["run"] and line["at"])
        self.assertEqual(self.lines(B), [])  # nothing changed there
        self.merge(ids={A})
        self.assertEqual([x["what"] for x in self.lines()], ["entry changed", "entry removed"])

    def test_numbers_are_compared_as_written(self):
        self.merge({"id": A, "inchikey": "OLD", "note": 4})
        self.merge({"id": A, "inchikey": "OLD", "note": 4})
        self.assertEqual([x["values"] for x in self.lines()], [{"note": ["", "4"]}])

    def test_two_writers(self):
        other = history.event("theirs", "")
        self.s3.before_put = lambda: self.files.update({history.key_of(A): history.as_lines([other])})
        history.append(self.s3, "b", A, [history.event("mine", "")])
        self.assertEqual([x["what"] for x in self.lines()], ["theirs", "mine"])

    def test_files(self):
        folder = f"standardised/{A}/"
        old = {folder + "same": (1, "a"), folder + "changed": (1, "b"), folder + "gone": (1, "c"), "other": (1, "d")}
        new = {folder + "same": (1, "a"), folder + "changed": (1, "x"), folder + "come": (1, "c")}
        for before, after in (({}, old), (old, new), (new, new)):
            history.record_files(self.s3, "b", A, folder, before, after)
        first, second = self.lines()
        self.assertEqual(first["files_added"], 3)
        self.assertEqual((second["files_added"], second["files_removed"], second["files_changed"]), (["come"], ["gone"], {"changed": ["b", "x"]}))

    def test_catch_up_finds_only_what_was_not_recorded(self):
        self.files[LINKS] = table_bytes([{"compound_id": "C1", "sample_id": A}, {"compound_id": "C2", "sample_id": A}], ["compound_id", "sample_id"])
        self.assertEqual(history.catch_up(self.s3, "b"), (2, 0))
        self.assertEqual(self.lines()[0]["state"][INDEX], [{"id": A, "inchikey": "OLD"}])
        self.assertEqual(history.catch_up(self.s3, "b"), (0, 0))

        self.merge({"id": A, "inchikey": "NEW", "note": ""})
        self.assertEqual(history.catch_up(self.s3, "b"), (0, 0))
        self.assertEqual(len(self.lines()), 2)

        self.merge({"id": A, "inchikey": "NEWER", "note": ""})
        self.files[INDEX] = self.files[INDEX].replace(b"NEWER", b"SECRETLY")
        self.files[LINKS] = table_bytes([{"compound_id": "C1", "sample_id": A}, {"compound_id": "C3", "sample_id": A}], ["compound_id", "sample_id"])
        self.assertEqual(history.catch_up(self.s3, "b"), (0, 1))
        found = [x for x in self.lines() if x.get("unrecorded")]
        self.assertEqual({x["where"] for x in found}, {INDEX, LINKS})
        by_table = {x["where"]: x for x in found}
        self.assertEqual(by_table[INDEX]["values"], {"inchikey": ["NEWER", "SECRETLY"]})
        self.assertEqual(by_table[LINKS]["rows_added"], [{"compound_id": "C3", "sample_id": A}])
        self.assertEqual(by_table[LINKS]["rows_removed"], [{"compound_id": "C2", "sample_id": A}])
        self.assertEqual(history.catch_up(self.s3, "b"), (0, 0))

    def test_a_catch_up_that_broke_off_starts_no_history_twice(self):
        history.catch_up(self.s3, "b")
        del self.files[history.SNAPSHOTS + "taken.json"]
        self.assertEqual(history.catch_up(self.s3, "b"), (0, 0))
        self.assertEqual(len(self.lines()), 1)

    def test_adds_earlier_changes_once(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "known.jsonl"
            path.write_text(json.dumps({"id": A, "at": "2026-12-28", "what": "bag replaced", "values": {"inchikey": ["X", "Y"]}}))
            self.assertEqual([history.add_known(self.s3, "b", path) for _ in range(2)], [1, 0])
            line, = self.lines()
            self.assertEqual((line["values"], line["recovered"], line["at"]), ({"inchikey": ["X", "Y"]}, True, "2026-12-28"))
            path.write_text(json.dumps({"id": A, "at": "yesterday", "what": "bag replaced"}))
            with self.assertRaises(UsageError):
                history.add_known(self.s3, "b", path)

    def test_sync_records_uploads_and_never_uploads_histories(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "original" / A / "fid"
            path.parent.mkdir(parents=True)
            for content in ("one", "two"):
                path.write_text(content)
                storage.sync(argparse.Namespace(bucket="b", root=folder, only="", upload=True), {}, self.s3)
            storage.sync(argparse.Namespace(bucket="b", root=folder, only="", upload=True), {}, self.s3)
        self.assertEqual([x["what"] for x in self.lines()], ["files added", "files changed"])
        self.assertNotIn(history.key_of(A), storage.remote_files(self.s3, "b", ""))

    def test_bag_contents(self):
        def bag(smiles, peaks):
            files = {"data/x/nmrxiv-meta/bio-schema.json": {"about": {"hasBioChemEntityPart": [{"smiles": smiles}] if smiles else []}},
                     "data/x/nmrxiv-meta/x.nmrium": {"nmriumState": {"data": {"spectra": [
                         {"info": {"name": "x/1"}, "ranges": {"values": [{"signals": [{"delta": p}], "integration": 1} for p in peaks]}},
                         {"info": {"name": "x/2"}, "zones": {"values": [{"signals": [{"x": {"delta": 1}, "y": {"delta": 2}}]}]}}]}}}}
            return contents_of(files, lambda name: json.dumps(files[name]).encode())

        self.assertEqual(differences(bag("", [1, 2]), bag("", [1, 2])), {})
        self.assertEqual(differences(bag("", [1, 2]), bag("CCO", [1, 3.5, 4])), {
            "compound 1 smiles": ["", "CCO"],
            "peaks of x/1": [{"peaks": 2, "integrals": 2, "only_here": ["2.000"]}, {"peaks": 3, "integrals": 3, "only_here": ["3.500", "4.000"]}]})
        self.assertEqual(bag("", [])["peaks of x/2"]["shifts"], ["1.000 / 2.000"])

    def test_command(self):
        with mock.patch("app.modules.dataset.storage.connect", return_value=self.s3), mock.patch("builtins.print") as said:
            self.assertEqual(cli.main(["dataset", "history", "--bucket", "b", "--catch-up", "--by", "Bo", "--why", "start"]), 0)
            self.assertEqual(cli.main(["dataset", "history", A, "--bucket", "b"]), 0)
            self.assertEqual(cli.main(["dataset", "history", "--bucket", "b"]), 2)
            self.assertEqual(cli.main(["dataset", "history", "../x", "--bucket", "b"]), 2)
        self.assertIn("by Bo", " ".join(str(c.args[0]) for c in said.call_args_list if c.args))
        self.assertEqual((self.lines()[0]["by"], self.lines()[0]["why"]), ("Bo", "start"))
