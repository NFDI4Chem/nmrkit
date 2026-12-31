"""The Angewandte Chemie source: other repositories' records in the form of Zenodo's, and zip files within zip files."""
import contextlib
import hashlib
import io
import json
import re
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

from app.modules.dataset.sources import angewandte, zenodo
from tests.test_dataset import enter_context


def packed(members: dict[str, bytes]) -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        for name, content in members.items():
            z.writestr(name, content)
    return out.getvalue()


def experiment(folder: str) -> dict[str, bytes]:
    return {f"{folder}/acqus": b"##TITLE= x\n##END=\n", f"{folder}/fid": folder.encode()}


class Angewandte(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.answers: dict[str, bytes] = {}
        enter_context(self, mock.patch.object(zenodo, "request", self.request))
        enter_context(self, mock.patch.object(zenodo.labels, "look_up_name", None))
        enter_context(self, mock.patch.object(zenodo.labels, "read_names", lambda names: {}))
        enter_context(self, contextlib.redirect_stdout(io.StringIO()))
        self.source = angewandte.Angewandte(Path(tmp.name))

    def request(self, url, start=0, end=None):
        answer = io.BytesIO(self.answers[url][start:end])
        answer.status = 206
        return answer

    def look_up(self, rid: str, options: dict, answers: dict[str, dict]) -> dict:
        self.source.records = {rid: {"paper": "10.1002/anie.1", **options}}
        self.answers |= {url: json.dumps(answer).encode() for url, answer in answers.items()}
        return self.source.look_up(rid)

    def test_every_deposit_can_be_looked_up(self):
        for rid, options in self.source.records.items():
            with self.subTest(rid):
                prefix, _, rest = rid.partition("_")
                self.assertTrue(rest and "/" not in rid)
                self.assertTrue(options["paper"].startswith("10.1002/an"))
                self.assertTrue(prefix == "10.5281" or "figshare" in options or prefix in {*angewandte.DATAVERSE, *angewandte.INVENIO})
                self.assertLessEqual(set(options), {"paper", "figshare", "archives", "nested", "include", "exclude", "sample"})
                for key in ("include", "exclude", "sample"):
                    re.compile(options.get(key) or "")

    def test_figshare(self):
        record = self.look_up("10.17035_d.1", {"figshare": 7, "archives": ["a.zip"]}, {angewandte.FIGSHARE + "7": {
            "modified_date": "2024", "authors": [{"full_name": "Doe, J."}], "license": {"name": "CC BY 4.0"},
            "files": [{"name": n, "size": 3, "computed_md5": "ab", "download_url": "http://x"} for n in ("a.zip", "b.zip")]}})
        self.assertEqual((record["id"], record["doi"]), ("10.17035_d.1", "10.17035/d.1"))
        self.assertEqual(record["metadata"]["license"]["id"], "cc-by-4.0")
        self.assertEqual(record["files"], [{"key": "a.zip", "size": 3, "checksum": "md5:ab", "links": {"self": "http://x"}}])
        self.assertEqual(record["metadata"]["related_identifiers"], [{"identifier": "10.1002/anie.1"}])

    def test_dataverse(self):
        home = angewandte.DATAVERSE["10.17877"]
        file = {"directoryLabel": "NMR", "dataFile": {"id": 5, "filename": "1a.zip", "filesize": 3, "md5": "ab"}}
        fields = [{"typeName": "author", "value": [{"authorName": {"value": "Doe, J."}}]}]
        record = self.look_up("10.17877_r-1", {}, {f"{home}/api/datasets/:persistentId/?persistentId=doi:10.17877/r-1": {"data": {"latestVersion": {
            "releaseTime": "2025", "license": {"name": "CC BY 4.0"}, "metadataBlocks": {"citation": {"fields": fields}}, "files": [file]}}}})
        self.assertEqual(record["files"][0]["key"], "NMR/1a.zip")
        self.assertEqual(record["files"][0]["links"]["self"], f"{home}/api/access/datafile/5")
        self.assertEqual(record["metadata"]["creators"], [{"name": "Doe, J."}])

    def test_invenio(self):
        api = angewandte.INVENIO["10.48436"] + "/api/records/ab-1"
        record = self.look_up("10.48436_ab-1", {}, {
            api: {"updated": "2024", "metadata": {"creators": [{"person_or_org": {"name": "Doe, J."}}], "rights": [{"id": "cc-by-4.0"}]}},
            f"{api}/files": {"entries": [{"key": "NMR.zip", "size": 3, "checksum": "md5:ab", "links": {"content": "http://x"}}]}})
        self.assertEqual(record["files"], [{"key": "NMR.zip", "size": 3, "checksum": "md5:ab", "links": {"self": "http://x"}}])

    def test_archives_within_an_archive(self):
        archive = packed({"all/7a.zip": packed(experiment("run/10")), "all/7b.zip": packed(experiment("run/10")), "all/broken.zip": b"x"})
        self.answers["http://x/a"] = archive
        self.look_up("10.17035_d.2", {"figshare": 8, "nested": True, "sample": r"all/(\w+)/"}, {angewandte.FIGSHARE + "8": {
            "modified_date": "2024", "authors": [], "license": {"name": "CC BY 4.0"},
            "files": [{"name": "a.zip", "size": len(archive), "computed_md5": hashlib.md5(archive).hexdigest(), "download_url": "http://x/a"}]}})
        samples = list(self.source.samples())
        self.assertEqual([s.path for s in samples], ["10.17035_d.2/7a", "10.17035_d.2/7b"])
        self.assertIn("paper: 10.1002/anie.1", samples[0].credit)
        for sample in samples:
            with tempfile.TemporaryDirectory() as folder:
                self.source.fetch(sample, Path(folder))
                [file] = Path(folder).iterdir()
                self.assertEqual(sorted(n.rpartition("/")[2] for n in zipfile.ZipFile(file).namelist()), ["acqus", "fid"])
        self.assertEqual(self.source.archives, {})

    def test_structure_from_the_right_archive(self):
        """The eighth archive is number 7 when counted from 0, and must not be taken for the folder of compound 7."""
        def molecule(symbol: str) -> bytes:
            atoms = "".join(f"{i:10.4f}{0:10.4f}{0:10.4f} {'C' if i < 6 else symbol:<3} 0  0\n" for i in range(7))
            bonds = "".join(f"{i:3d}{i + 1:3d}  1  0\n" for i in range(1, 7))
            return f"\n\n\n  7  6  0  0  0  0  0  0  0  0999 V2000\n{atoms}{bonds}M  END\n".encode()

        files = []
        for n in range(1, 10):
            symbol = {7: "O", 8: "N"}.get(n, "S")
            archive = packed({**experiment(f"compound_{n}/1"), f"compound_{n}/drawing.mol": molecule(symbol)})
            self.answers[f"http://x/{n}"] = archive
            files.append({"name": f"compound_{n}.zip", "size": len(archive), "computed_md5": hashlib.md5(archive).hexdigest(), "download_url": f"http://x/{n}"})
        self.look_up("10.17035_d.3", {"figshare": 9}, {angewandte.FIGSHARE + "9": {
            "modified_date": "2024", "authors": [], "license": {"name": "CC BY 4.0"}, "files": files}})
        temporary = tempfile.TemporaryDirectory
        with mock.patch.object(zenodo.tempfile, "TemporaryDirectory", lambda **where: temporary(suffix="_2", **where)):  # a random name can end so
            found = {s.path.rpartition("/")[2]: s.smiles for s in self.source.samples()}
        self.assertEqual((found["7"], found["8"]), ("CCCCCCO", "CCCCCCN"))


if __name__ == "__main__":
    unittest.main()
