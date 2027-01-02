"""The sources for deposits behind other journals and for Imperial College London."""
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

from app.modules.dataset.sources import imperial, journals, zenodo
from tests.test_dataset import enter_context
from tests.test_dataset_angewandte import experiment, packed

CARBONS = "".join(f"{i:10.4f}{0:10.4f}{0:10.4f} C   0  0\n" for i in range(6))
HEXANE = f"\n\n\n  6  5  0  0  0  0  0  0  0  0999 V2000\n{CARBONS}{''.join(f'{i:3d}{i + 1:3d}  1  0' + chr(10) for i in range(1, 6))}M  END\n".encode()


class Repositories(unittest.TestCase):
    source_class = journals.Journals

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.answers: dict[str, bytes] = {}
        enter_context(self, mock.patch.object(zenodo, "request", self.request))
        enter_context(self, mock.patch.object(zenodo.labels, "look_up_name", None))
        enter_context(self, mock.patch.object(zenodo.labels, "read_names", lambda names: {}))
        enter_context(self, mock.patch.object(imperial, "PAUSE", 0))
        enter_context(self, contextlib.redirect_stdout(io.StringIO()))
        self.source = self.source_class(Path(tmp.name))

    def request(self, url, start=0, end=None):
        answer = io.BytesIO(self.answers[url][start:end])
        answer.status = 206
        return answer

    def files_of(self, sample) -> list[str]:
        with tempfile.TemporaryDirectory() as folder:
            self.source.fetch(sample, Path(folder))
            [file] = Path(folder).iterdir()
            return sorted(zipfile.ZipFile(file).namelist())


class Journals(Repositories):
    def test_every_deposit_can_be_looked_up(self):
        listed = json.loads(journals.Journals.listed.read_text(encoding="utf-8"))
        self.assertFalse(set(listed["records"]) & set(listed["left_out"]))
        for rid, options in listed["records"].items():
            with self.subTest(rid):
                prefix, _, rest = rid.partition("_")
                self.assertTrue(rest and "/" not in rid)
                self.assertTrue(prefix in {"10.5281", "10.48436", *journals.DATAVERSE, *journals.EPRINTS} or "figshare" in options)
                self.assertLessEqual(set(options), {"paper", "figshare", "archives", "loose", "include", "exclude", "sample", "whole", "per_archive"})
                for key in ("include", "exclude", "sample"):
                    re.compile(options.get(key) or "")

    def dataverse(self, rid: str, options: dict, files: dict[str, bytes], **version) -> None:
        home, doi = journals.DATAVERSE[rid.partition("_")[0]], rid.replace("_", "/")
        self.source.records = {rid: options}
        listing = []
        for n, (name, data) in enumerate(files.items()):
            folder, _, name = name.rpartition("/")
            listing.append({"directoryLabel": folder, "dataFile": {"id": n, "filename": name, "filesize": len(data), "md5": hashlib.md5(data).hexdigest()}})
            self.answers[f"{home}/api/access/datafile/{n}"] = data
        fields = [{"typeName": "author", "value": [{"authorName": {"value": "Doe, J."}}]}]
        self.answers[f"{home}/api/datasets/:persistentId/?persistentId=doi:{doi}"] = json.dumps({"data": {"latestVersion": {
            "releaseTime": "2025", "metadataBlocks": {"citation": {"fields": fields}}, "files": listing, **version}}}).encode()

    def test_loose_files(self):
        self.dataverse("10.34810_data1", {"loose": True, "sample": r"/Compound ([^/]+)/", "paper": "10.1039/x"},
                       {**experiment("Compound 1a/NMR/1"), **experiment("Compound 1b/NMR/1"), "Compound 1a/IR.csv": b"no"},
                       license={"name": "CC0 1.0"})
        one, two = self.source.samples()
        self.assertEqual((one.path, two.path, one.licence, one.hold), ("10.34810_data1/1a", "10.34810_data1/1b", "cc0-1.0", ""))
        self.assertEqual(self.files_of(one), ["Compound 1a/NMR/1/acqus", "Compound 1a/NMR/1/fid"])
        self.files_of(two)
        self.assertEqual(self.source.archives, {})
        del self.answers[f"{journals.DATAVERSE['10.34810']}/api/access/datafile/0"]  # nothing is downloaded again
        self.assertEqual([s.path for s in self.source.samples({one.path, two.path})], [one.path, two.path])

    def test_changed_loose_file(self):
        self.dataverse("10.34810_data1", {"loose": True}, experiment("1a/1"), license={"name": "CC0 1.0"})
        self.answers[f"{journals.DATAVERSE['10.34810']}/api/access/datafile/1"] = b"other"
        self.assertEqual(list(self.source.samples()), [])

    def test_licence_in_a_sentence(self):
        self.dataverse("10.11588_data_ab", {}, {"NMR.zip": packed(experiment("7/1"))},
                       termsOfUse="Licensed under a <a href='http://creativecommons.org/licenses/by/4.0/'>Creative Commons licence")
        [sample] = self.source.samples()
        self.assertEqual((sample.path, sample.doi, sample.licence, sample.hold), ("10.11588_data_ab/7", "10.11588/data/ab", "cc-by-4.0", ""))

    def test_eprints(self):
        archive = packed(experiment("product/P2/H/10"))
        about = {"lastmod": "2026", "creators": [{"name": {"family": "Doe", "given": "J."}}], "documents": [
            {"license": None, "files": [{"filename": "README.rtf", "filesize": 1, "hash": "ab", "uri": "http://x/r"}]},
            {"license": "cc_by", "security": "public", "files": [
                {"filename": "a.zip", "filesize": len(archive), "hash": hashlib.md5(archive).hexdigest(), "uri": "http://x/a"}]}]}
        self.source.records = {"10.15125_bath-00012": {"sample": "product/([^/]+)/"}}
        self.answers |= {"https://researchdata.bath.ac.uk/cgi/export/eprint/12/JSON/12.js": json.dumps(about).encode(), "http://x/a": archive}
        [sample] = self.source.samples()
        self.assertEqual((sample.path, sample.licence, sample.credit), ("10.15125_bath-00012/P2", "cc-by-4.0", "Doe, J."))


class Imperial(Repositories):
    source_class = imperial.Imperial

    def entry(self, doi: str, title: str, files: dict[str, bytes]) -> None:
        links = []
        for name, data in files.items():
            url = f"https://helix.imperial.ac.uk/records/{doi[-1]}/files/{name.replace(' ', '%20')}"
            self.answers[url] = data
            links.append({"relationType": "HasPart", "relatedIdentifier": url})
        rights = [{"rights": "metadata"}, {"rightsIdentifier": "cc0-1.0"}]
        self.answers[imperial.DATACITE + doi] = json.dumps({"data": {"attributes": {
            "doi": doi, "updated": "2026", "titles": [{"title": title}], "creators": [{"name": "Doe"}], "rightsList": rights, "relatedIdentifiers": links}}}).encode()

    def test_every_entry_once(self):
        listed = json.loads(imperial.Imperial.listed.read_text(encoding="utf-8"))
        entries = [d for rid, o in listed["records"].items() for d in (rid, *o.get("also", []))] + list(listed["left_out"])
        self.assertEqual(len(entries), len(set(entries)))
        for options in listed["records"].values():
            self.assertLessEqual(set(options), {"paper", "also", "several"})

    def test_titles(self):
        for title, short, name in (
                ("NMR Data for ethyl 2-oxobutanoate (6), 1H, 13C, HMQC, CDCl3", "ethyl 2-oxobutanoate (6)", "ethyl 2-oxobutanoate"),
                ("NMR data for compound 7. N-benzylbenzamide. 13C.", "7. N-benzylbenzamide", "N-benzylbenzamide"),
                ("Compound 1. 1H NMR Data", "1", ""),
                ("1j: 5-(3,5-Dimethylphenoxy)quinoline", "1j: 5-(3,5-Dimethylphenoxy)quinoline", "5-(3,5-Dimethylphenoxy)quinoline"),
                ("4,4'-(ethane-1,2-diyl)diphenol, 4c, 1H NMR", "4,4'-(ethane-1,2-diyl)diphenol, 4c", "4,4'-(ethane-1,2-diyl)diphenol")):
            with self.subTest(title):
                self.assertEqual((imperial.title_in(title), imperial.name_in(short)), (short, name))

    def test_two_entries_of_one_compound(self):
        self.source.records = {"10.14469_hpc_1": {"also": ["10.14469_hpc_2"], "paper": "10.1039/x"}}
        self.entry("10.14469/hpc/1", "NMR data for hexane (3), 1H", {"3 H.zip": packed(experiment("run/10")), "3.mol": HEXANE, "3.pdf": b"no"})
        self.entry("10.14469/hpc/2", "NMR data for hexane (3), 13C", {"3 C.zip": packed(experiment("run/10"))})
        [sample] = self.source.samples()
        self.assertEqual((sample.path, sample.name, sample.smiles, sample.licence), ("10.14469_hpc_1/hexane (3)", "hexane", "CCCCCC", "cc0-1.0"))
        self.assertIn("paper: 10.1039/x", sample.credit)
        self.assertEqual([n for n in self.files_of(sample) if n.endswith("fid")], ["1/3 H/run/10/fid", "2/3 C/run/10/fid"])

    def test_name_and_drawing_disagree(self):
        self.source.records = {"10.14469_hpc_1": {}}
        self.entry("10.14469/hpc/1", "3: heptane", {"3.zip": packed(experiment("run/10")), "3.mol": HEXANE})
        other = {"heptane": {"smiles": "CCCCCCC", "inchi": "", "inchikey": "A-B", "formula": "C7H16"}}
        with mock.patch.object(zenodo.labels, "read_names", lambda names: other):
            [sample] = self.source.samples()
        self.assertEqual((sample.name, sample.smiles), ("3: heptane", ""))
        self.assertIn("different structures", sample.review)

    def test_only_files_of_the_repository(self):
        with self.assertRaises(Exception):
            imperial.in_turn("https://example.org/a.zip")


if __name__ == "__main__":
    unittest.main()
