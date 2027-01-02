"""Checking and submitting people's own spectra, without nmr-cli, Java and nmrXiv."""
import datetime as dt
import hashlib
import io
import json
import tempfile
import time
import unittest
import zipfile
from pathlib import Path, PurePosixPath
from unittest import mock

import pytest

pytest.importorskip("rdkit")

from fastapi.testclient import TestClient
from rdkit import Chem

from app.modules.dataset.common import UsageError
from app.modules.dataset_browser import FolderStore, create_app
from app.modules.hose.assignments import read_sdf
from app.modules.quickcheck.compare import FITS, MISMATCH, UNCLEAR
from app.modules.quickcheck.structure import read_structure
from app.modules.uploads import assigned, batches, checking, files, folders, lookup, nmrxiv, structures

ANISOLE = "COc1ccccc1"
ACQUS = "##TITLE= x\n##$NUC1= <{}>\n##$PULPROG= <zg30>\n##$SOLVENT= <CDCl3>\n##$SFO1= 100.1\n##$BF1= 100\n##END=\n"
HERE = {"origin": "http://localhost:8765"}
CARBONS = [159.7, 129.4, 120.6, 113.9, 55.1]


def bruker(place, nucleus="13C"):
    return {f"{place}/{name}": data for name, data in {"acqus": ACQUS.format(nucleus), "acqu": "x", "fid": f"signal of {place}", "pdata/1/procs": "x", "pdata/1/1r": "x"}.items()}


def bundled(content):
    data = {k: v if isinstance(v, bytes) else v.encode() for k, v in content.items()}
    head = json.dumps([[k, len(v)] for k, v in data.items()]).encode()
    return f"{len(head):016}".encode() + head + b"".join(data.values())


def zipped(content):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        for name, data in content.items():
            z.writestr(name, data)
    return out.getvalue()


def predict(smiles, solvent=""):
    """Anisole as the lookup table would have it: canonical SMILES COc1ccccc1."""
    if smiles != ANISOLE:
        raise UsageError("not known")

    def signal(shift, atoms):
        return {"shift": shift, "within": 1.0, "low": shift - 1, "high": shift + 1, "atoms": atoms, "spheres": 5, "hose": "C", "table_shift": shift, "csp5_shift": shift}

    return {"smiles": smiles, "signals": {"13C": [signal(55.1, [0]), signal(159.8, [2]), signal(114.0, [3, 7]), signal(129.5, [4, 6]), signal(120.7, [5])],
                                          "1H": [signal(3.8, [0]), signal(6.9, [3, 7]), signal(7.3, [4, 6]), signal(6.95, [5])]}}


TOLUENE = "Cc1ccccc1"
TOLUENES = [137.8, 129.0, 128.2, 125.3, 21.4]


def predict_both(smiles, solvent=""):
    if smiles != TOLUENE:
        return predict(smiles, solvent)
    atoms = [[1], [2, 6], [3, 5], [4], [0]]
    return {"smiles": smiles, "signals": {"13C": [{"shift": s, "within": 1.0, "low": s - 1, "high": s + 1, "atoms": a, "spheres": 5, "hose": "C"} for s, a in zip(TOLUENES, atoms)], "1H": []}}


def spectra(peaks):
    return {"spectra": [{"nucleus": "13C", "solvent": "CDCl3", "experiment": "1d", "pulse_sequence": "zgpg30", "frequency": 100.0, "name": "1", "peaks": peaks}], "problems": []}


class Sorting(unittest.TestCase):
    def test_a_sample_is_the_folder_around_its_experiments(self):
        found, others = files.sort([*bruker("all/A/1"), *bruker("all/A/2"), *bruker("all/B/10"), "all/list.csv", "all/B/b.mol", "all/__MACOSX/A/._x", "all/.DS_Store"])
        self.assertEqual({s.name: sorted(s.experiments) for s in found}, {"A": ["1", "2"], "B": ["10"]})
        self.assertEqual({p.as_posix() for p in others.values()}, {"all/list.csv", "all/B/b.mol"})

    def test_reads_varian_folders_and_single_files(self):
        found, _ = files.sort(["x/proton.fid/fid", "x/proton.fid/procpar", "y/a.jdf", "y/b.dx", *bruker("z/1"), "z/1/pdata/1/peaks.dx"])
        self.assertEqual({s.name: sorted(s.experiments) for s in found}, {"x": ["proton.fid"], "y": ["a.jdf", "b.dx"], "z": ["1"]})

    def test_single_files_in_folders_named_like_experiments_are_one_sample(self):
        found, others = files.sort(["b/N1/1_1h/x.jdf", "b/N1/2_13c/x.jdf", "b/N1/3_hsqc/z.jdx", "b/N1/KEY.sdf", "b/A/a.jdf", "b/B/a.jdf", "b/1_aspirin/a.jdf", "b/1H-indole/a.jdf"])
        self.assertEqual({s.folder.as_posix(): s.experiments for s in found if s.name == "N1"},
                         {"b/N1": {"x.jdf": {"b/N1/1_1h/x.jdf": "x.jdf"}, "2_13c_x.jdf": {"b/N1/2_13c/x.jdf": "2_13c_x.jdf"}, "z.jdx": {"b/N1/3_hsqc/z.jdx": "z.jdx"}}})
        self.assertEqual({s.name for s in found}, {"N1", "A", "B", "1_aspirin", "1H-indole"})
        self.assertEqual(list(others), ["b/N1/KEY.sdf"])
        self.assertEqual([len(s.experiments) for s in files.sort(["1_1h/x.jdf", "2_13c/y.jdf"])[0]], [2])  # without a folder around them
        self.assertEqual([n for n in ("1H", "10_1h_2", "3-HSQC NMR", "dept135", "13C_NMR_spectrum", "1H1", "2_nmr", "1H-indole", "1h!", "aspirin") if files.is_of_one(n)],
                         ["1H", "10_1h_2", "3-HSQC NMR", "dept135", "13C_NMR_spectrum", "1H1", "2_nmr"])

    def test_long_names_and_many_files_take_no_time(self):
        start = time.perf_counter()
        for name in ("1h" + "1" * 57 + "!", "dept" + "1" * 55 + "!", "1h" + "nmr1" * 14 + "!", "a" * 59 + "!", "1h" + "1" * 9_000 + "!"):
            self.assertFalse(files.is_of_one(name))
        self.assertEqual(len(files.sort([f"b/1h/{n}.jdx" for n in range(20_000)])[0]), 1)
        self.assertLess(time.perf_counter() - start, 5)
        self.assertEqual({s.name for s in files.sort(["b/1H/x.jdf", "b/1H/y.jdf", "b/13C/x.jdf", "b/13C/y.jdf"])[0]}, {"1H", "13C"})  # sorted by nucleus: nobody can tell

    def test_the_structure_beside_folders_with_single_files_is_found(self):
        jdx = "##TITLE= x\n##.OBSERVE NUCLEUS= ^1H\n"
        with tempfile.TemporaryDirectory() as work:
            file = Path(work) / "a.zip"
            file.write_bytes(zipped({"N1/1_1h/x.jdx": jdx, "N1/2_13c/x.jdx": jdx, "N1/KEY.sdf": structures.molfile(ANISOLE)}))
            (sample,), notes, _, _ = files.unpack(file, Path(work) / "out", files.MOST_BATCH, 50)
            self.assertEqual({p.name for p in (Path(work) / "out" / "1").iterdir()}, {"x.jdx", "2_13c_x.jdx"})
        sample.update(structures=[], structure=None, compound="")
        structures.assign([sample], notes)
        self.assertEqual(sample["structure"]["smiles"], ANISOLE)

    def test_an_experiment_alone(self):
        (sample,), _ = files.sort(list(bruker("10")))
        self.assertEqual((sample.name, list(sample.experiments)), ("10", ["10"]))

    def test_nothing_leads_out_of_the_folder(self):
        self.assertIsNone(files.path_of("a/../../b"))
        self.assertEqual(files.path_of("/etc/pass:wd").as_posix(), "etc/pass_wd")

    def test_unpacks_zips_and_bundles_alike(self):
        content = {**bruker("A/1"), "A/s.mol": "none", "one.jdx": "##TITLE= x\n##.OBSERVE NUCLEUS=\t^1H\n"}
        with tempfile.TemporaryDirectory() as work:
            for n, data in enumerate((zipped(content), bundled(content))):
                file, out = Path(work) / f"{n}.in", Path(work) / str(n)
                file.write_bytes(data)
                samples, notes, _, _ = files.unpack(file, out, files.MOST_BATCH, 50)
                self.assertEqual([(s["name"], [(e["name"], e["form"], e["nuclei"], e["kind"]) for e in s["experiments"]]) for s in samples],
                                 [("one", [("one.jdx", "jcamp", ["1H"], "1h")]), ("A", [("1", "bruker", ["13C"], "13c")])])
                self.assertEqual((out / "2/1/fid").read_text(), "signal of A/1")
                self.assertTrue((out / "1/one.jdx").is_file())
                self.assertEqual(notes, {"A/s.mol": b"none"})

    def test_does_not_read_a_list_of_any_length(self):
        with tempfile.TemporaryDirectory() as work:
            for length in ("-000000000000001", "9999999999999999"):
                file = Path(work) / "in"
                file.write_bytes(length.encode() + b"[]")
                with self.assertRaises(files.Refused):
                    files.unpack(file, Path(work) / "out", files.MOST_BATCH, 50)

    def test_refuses_what_it_cannot_use(self):
        with tempfile.TemporaryDirectory() as work:
            file = Path(work) / "in"
            for data, said in ((bundled(bruker("A/1"))[:-3], "completely"), (b"nonsense", "completely"), (zipped({"a.txt": "x"}), "No spectra"), (zipped(bruker("A/1"))[:60], "cannot be read")):
                file.write_bytes(data)
                with self.assertRaisesRegex(files.Refused, said):
                    files.unpack(file, Path(work) / "out", files.MOST_BATCH, 50)
            file.write_bytes(bundled({**bruker("A/1"), **bruker("B/1")}))
            with self.assertRaisesRegex(files.Refused, "2 samples"):
                files.unpack(file, Path(work) / "out", files.MOST_BATCH, 1)
            with self.assertRaisesRegex(files.Refused, "too large"):
                files.unpack(file, Path(work) / "small", 20, 50)


class Structures(unittest.TestCase):
    def samples(self, *names):
        return [{"name": n.split("/")[-1], "folder": n, "structures": [], "structure": None, "compound": ""} for n in names]

    def test_reads_tables_with_and_without_a_header(self):
        for text in ("Folder,Name,SMILES\nA,anisole,COc1ccccc1\n", "A\tCOc1ccccc1\tanisole", "A;COc1ccccc1;anisole", "Sample;InChI;Name\nA;InChI=1S/C7H8O/c1-8-7-5-3-2-4-6-7/h2-6H,1H3;anisole"):
            (row,), problems = structures.of_table(text)
            self.assertEqual((row["folder"], row["structure"]["smiles"], row["name"], problems), ("A", ANISOLE, "anisole", []))

    def test_says_which_rows_do_not_work(self):
        samples = self.samples("all/A")
        rows, problems = structures.of_table("A C1CC(\nB CCO")
        self.assertEqual(problems + structures.use(samples, rows), ["A: the structure cannot be read.", "B: no sample has this name."])

    def test_two_different_structures_wait_for_the_person(self):
        samples = self.samples("all/A", "all/B")
        mol = structures.molfile("CCO").encode()
        structures.assign(samples, {"all/list.csv": b"folder,smiles\nA,COc1ccccc1\nB,OCC\n", "all/A/x.mol": mol, "all/B/x.mol": mol})
        self.assertEqual((samples[0]["structure"], len(samples[0]["structures"])), (None, 2))
        self.assertEqual(samples[1]["structure"]["smiles"], "CCO")

    def test_a_file_beside_the_samples_goes_by_its_name(self):
        samples = self.samples("all/A", "all/B 2")
        self.assertEqual(structures.assign(samples, {"all/b_2.mol": structures.molfile("CCO").encode()}), [])
        self.assertEqual((samples[0]["structure"], samples[1]["structure"]["smiles"]), (None, "CCO"))

    def test_an_sdf_with_a_structure_for_each_sample(self):
        samples = self.samples("all/A", "all/B")
        sdf = "".join(name + structures.molfile(smiles) + "$$$$\n" for name, smiles in (("A", "CCO"), ("B", "CCN")))
        structures.assign(samples, {"all/both.sdf": sdf.encode()})
        self.assertEqual([s["structure"]["smiles"] for s in samples], ["CCO", "CCN"])


class Checking(unittest.TestCase):
    sample = {"id": "S001", "name": "A", "structure": structures.structure("c1ccccc1OC")}

    def test_right_wrong_and_unknown(self):
        for peaks, verdict in ((CARBONS, FITS), ([210.0, 41.0, 35.5, 27.0, 22.0], MISMATCH), ([], UNCLEAR)):
            report = checking.check(self.sample, spectra(peaks), predict)
            self.assertEqual(report["verdict"], verdict)
        self.assertTrue(report["molfile"])

    def test_atoms_are_those_of_the_drawing(self):
        structure = read_structure("c1ccccc1OC", "", "")
        found = checking.predictions(structure, predict(ANISOLE))
        self.assertEqual({structure.mol.GetAtomWithIdx(a).GetSymbol() for a in found["13C"]}, {"C"})
        methyl = next(a.GetIdx() for a in structure.mol.GetAtoms() if a.GetTotalNumHs() == 3)
        self.assertEqual(found["13C"][methyl]["shift"], 55.1)
        self.assertEqual({p["shift"] for h, p in found["1H"].items() if structure.parents[h] == methyl}, {3.8})

    def test_without_a_prediction_nothing_is_said(self):
        sample = {**self.sample, "structure": structures.structure("CCO")}
        report = checking.check(sample, spectra(CARBONS), predict)
        self.assertEqual(report["verdict"], UNCLEAR)
        self.assertIn("No shifts could be predicted: not known.", report["samples"][0]["notes"])

    def test_reads_only_the_compared_spectra(self):
        seen = {}
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work) / "S001"
            for name in ("1", "2"):
                (folder / name).mkdir(parents=True)
                (folder / name / "fid").write_text("x")

            def pick(place, command):
                seen["files"] = sorted(p.relative_to(place).as_posix() for p in place.rglob("*") if p.is_file())
                return spectra([])

            with mock.patch.object(checking, "pick_peaks", pick):
                checking.peaks_of(folder, [{"name": "1", "nuclei": ["13C"], "dimension": 1}, {"name": "2", "nuclei": ["1H", "13C"], "dimension": 2}], [])
            self.assertEqual((seen["files"], [p.name for p in Path(work).iterdir()]), (["1/fid"], ["S001"]))


class FakeNmrXiv:
    address, callback = "https://nmrxiv.example", "https://browser.example"

    def __init__(self):
        self.sent, self.status, self.lost, self.can, self.revoked = [], {"status": "RECEIVED"}, False, {"connect": True, "publications": True}, []

    def features(self):
        return self.can

    door, exchange = nmrxiv.NmrXiv.door, lambda self, code, verifier: {"good-code": "1|right-token"}.get(code, "wrong")

    def revoke(self, token):
        self.revoked.append(token)

    def who(self, token):
        if token != "1|right-token":
            raise nmrxiv.Problem("nmrXiv does not accept this token")
        return "Ada"

    def send(self, external, link, token, details):
        self.sent.append((external, link, token))
        self.details = details
        if self.lost:
            raise nmrxiv.Unclear("no answer")

    def state(self, external, token):
        return self.status


class FakeOutbox:
    def __init__(self):
        self.files, self.all = {}, []

    def put(self, name, file):
        self.files[name] = file.read_bytes()
        self.all.append(self.files[name])
        return f"https://storage.example/{name}"

    def remove(self, name):
        del self.files[name]


class Site(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        (self.root / "web").mkdir()
        self.store = self.root / "store"
        for key, text in {"original/compounds.csv": f"compound_id,inchikey\nC2345678A,{structures.structure(ANISOLE)['inchikey']}\n",
                          "original/compound-samples.csv": "compound_id,sample_id,source\nC2345678A,N2345678A,nmrxiv\nC2345678A,N2345678B,lab\n",
                          "original/N2345678A/source.json": json.dumps({"sha256": {"fid": "93"}})}.items():
            (self.store / key).parent.mkdir(parents=True, exist_ok=True)
            (self.store / key).write_text(text)
        self.nmrxiv, self.outbox = FakeNmrXiv(), FakeOutbox()
        self.peaks = CARBONS
        for change in (mock.patch.object(checking, "pick_peaks", lambda *_: spectra(self.peaks)), mock.patch("app.modules.shift_prediction.ShiftPrediction.expected", lambda _, *a: predict(*a))):
            change.start()
            self.addCleanup(change.stop)
        self.open()

    def open(self, **more):
        app = create_app(FolderStore(self.store), web=self.root / "web", user_header="x-user", uploads=self.root / "uploads", key=self.root / "cache/key", **{"to": self.nmrxiv, "outbox": self.outbox, **more})
        self.uploads = app.state.uploads
        self.site = TestClient(app, base_url="http://localhost:8765", headers={**HERE, "x-user": "ada"})

    def work(self):
        while self.uploads.work():
            pass

    def send(self, content, batch=None):
        batch = batch or self.site.post("/api/uploads").json()["id"]
        data = content if isinstance(content, bytes) else bundled(content)
        part = self.site.post(f"/api/uploads/{batch}/parts", json={"name": "folder", "size": len(data)}).json()["part"]
        for at in range(0, len(data), 500):
            self.assertEqual(self.site.put(f"/api/uploads/{batch}/parts/{part}?at={at}", content=data[at:at + 500]).status_code, 200)
        self.assertEqual(self.site.post(f"/api/uploads/{batch}/parts/{part}").status_code, 200)
        self.work()
        return batch

    def samples(self, batch):
        return self.site.get(f"/api/uploads/{batch}").json()["samples"]

    def checked(self):
        """One sample that fits."""
        return self.send({**bruker("all/A/1"), "all/list.csv": f"folder,smiles\nA,{ANISOLE}\n"})

    def submit(self, batch, *sids, **more):
        given = {"samples": sids or ["S001"], "licence": "CC-BY-4.0", "authors": [{"given": "Ada", "family": "Lovelace", "orcid": "0000-0002-1825-0097", "title": "Dr.", "role": "DataCurator", "affiliation": "University of Jena", "ror": "https://ror.org/05qpz1x62"}], "confirmed": True, "terms": True, **more}
        return self.site.post(f"/api/uploads/{batch}/submit", json={k: v for k, v in given.items() if v is not None})

    def test_checks_what_was_uploaded(self):
        batch = self.checked()
        (sample,) = self.samples(batch)
        self.assertEqual((sample["name"], sample["verdict"], sample["obstacle"], sample["scores"]["13C"]["found"]), ("A", FITS, "", 5))
        self.assertEqual([(d["sample"], d["collection"], d["same"]) for d in sample["in_dataset"]], [("N2345678B", "lab", None), ("N2345678A", "nmrxiv", False)])
        check = self.site.get(f"/api/uploads/{batch}/samples/S001/check").json()
        self.assertEqual((check["check"]["verdict"], check["check"]["samples"][0]["sample"], len(check["signals"])), (FITS, "S001", 5))
        paths = [f["path"] for f in self.site.get(f"/api/uploads/{batch}/samples/S001/files").json()]
        self.assertIn("1/fid", paths)
        got = self.site.post(f"/api/uploads/{batch}/samples/S001/files", json={"paths": ["1/fid", "1/acqu"]}).content
        self.assertEqual(got[32:], b"signal of all/A/1x")
        self.assertEqual(self.site.post(f"/api/uploads/{batch}/samples/S001/files", json={"paths": ["../../batch.json"]}).status_code, 404)

    def exchanged(self, **structures):
        """An upload of A with the spectrum of toluene and B with that of anisole."""
        def pick(place, command):
            return spectra(TOLUENES if "/A/" in (place / "1/fid").read_text() else CARBONS)
        for change in (mock.patch.object(checking, "pick_peaks", pick), mock.patch.object(self.uploads, "predict", predict_both)):
            change.start()
            self.addCleanup(change.stop)
        rows = "".join(f"{name},{smiles}\n" for name, smiles in structures.items())
        return self.send({**{k: v for name in structures for k, v in bruker(f"all/{name}/1").items()}, "all/list.csv": f"folder,smiles\n{rows}"})

    def test_a_hint_at_two_samples_of_an_upload_that_were_exchanged(self):
        batch = self.exchanged(A=ANISOLE, B=TOLUENE)
        before = self.samples(batch)
        self.assertEqual([s["exchanges"] for s in before], [None, None])  # not compared yet
        self.assertEqual([self.uploads.compare_samples(), self.uploads.compare_samples()], [True, False])
        after = self.samples(batch)
        self.assertEqual([[(e["with"], e["name"], e["ours"], e["sample"], e["label"]) for e in s["exchanges"]] for s in after],
                         [[("S002", "B", False, "", "Fits better exchanged with B")], [("S001", "A", False, "", "Fits better exchanged with A")]])
        self.assertEqual([{**s, "exchanges": None} for s in after], before)  # the verdict and what stops a sample stay
        self.site.put(f"/api/uploads/{batch}/samples/S001", json={"structure": TOLUENE})
        self.assertEqual([s["exchanges"] for s in self.samples(batch)], [None, None])
        self.assertFalse(self.uploads.compare_samples())  # the check comes first
        self.work()
        self.assertTrue(self.uploads.compare_samples())
        self.assertEqual([s["exchanges"] for s in self.samples(batch)], [[], []])

    def test_nothing_is_said_of_samples_in_their_place(self):
        batch = self.exchanged(A=TOLUENE, B=ANISOLE)
        self.uploads.compare_samples()
        self.assertEqual([s["exchanges"] for s in self.samples(batch)], [[], []])

    def test_a_hint_at_a_sample_of_the_same_paper_in_the_dataset(self):
        # The dataset has toluene with the spectrum of anisole, from one paper.
        def signals(shifts):
            return [{"predicted": s, "spheres": 5} for s in shifts]
        report = {"compound_id": "C2345678T", "inchikey": "YXFVVABEGXRONW-UHFFFAOYSA-N", "name": "toluene", "formula": "C7H8", "samples": [
            {"sample_id": "N2345678T", "verdict": MISMATCH, "13C": {"peaks": CARBONS, "impurities": [], "score": 1, "signals": signals(TOLUENES)}}]}
        for key, text in {"original/index.csv": "id,source,doi\nN2345678T,acs-joc,10.1021/ACS.joc.1\nN2345678A,nmrxiv,10.57992/nmrxiv.p1.s2\n",
                          "original/compound-samples.csv": "compound_id,sample_id,source\nC2345678T,N2345678T,acs-joc\nC2345678A,N2345678A,nmrxiv\n",
                          "quickcheck/reports/C2345678T.json": json.dumps(report)}.items():
            (self.store / key).parent.mkdir(parents=True, exist_ok=True)
            (self.store / key).write_text(text)
        batch = self.exchanged(A=ANISOLE)
        self.uploads.compare_samples()
        self.assertEqual(self.samples(batch)[0]["exchanges"], [])
        address = f"/api/uploads/{batch}/doi"
        self.assertEqual(self.site.put(address, json={"doi": "see paper"}).status_code, 422)
        given = self.site.put(address, json={"doi": " 10.1021/acs.joc.1 "}).json()
        self.assertEqual((given["doi"], given["ours"], given["samples"][0]["exchanges"]), ("10.1021/acs.joc.1", None, None))
        self.assertFalse(self.uploads.work())  # the check itself is not made again
        with mock.patch.object(self.uploads, "of_paper", side_effect=OSError), self.assertLogs("app.modules.uploads.batches"):
            self.assertFalse(self.uploads.compare_samples())
        self.assertIsNone(self.samples(batch)[0]["exchanges"])  # it does not claim that there is nothing
        self.assertTrue(self.site.get(f"/api/uploads/{batch}").json()["not_compared"])
        self.assertTrue(self.uploads.compare_samples())
        found = self.site.get(f"/api/uploads/{batch}").json()
        (hint,) = found["samples"][0]["exchanges"]
        self.assertFalse(found["not_compared"])
        self.assertEqual((found["ours"], hint["ours"], hint["sample"], hint["compound"], hint["name"]), (1, True, "N2345678T", "C2345678T", "toluene"))
        self.assertIn("only a hint", hint["text"])
        self.assertEqual(self.site.put(address, json={"doi": "10.57992/nmrxiv.p1.s9"}).status_code, 200)
        self.uploads.compare_samples()
        self.assertEqual(self.samples(batch)[0]["exchanges"], [])

    def test_finds_the_same_measurement_in_the_dataset(self):
        from app.modules.dataset.common import sha256
        (self.root / "f").write_text("signal of all/A/1")
        (self.store / "original/N2345678A/source.json").write_text(json.dumps({"sha256": {"1/fid": sha256(self.root / "f")}}))
        batch = self.checked()
        self.assertEqual([d["same"] for d in self.samples(batch)[0]["in_dataset"]], [True, None])
        self.site.put("/api/uploads/account", json={"token": "1|abcdefghijkl"})
        self.nmrxiv.address = "https://nmrxiv.org"  # which has it
        self.assertEqual(self.samples(batch)[0]["obstacle"], "This measurement is in nmrXiv already")
        self.assertEqual(self.submit(batch).status_code, 409)
        self.nmrxiv.address = "https://dev.nmrxiv.org"
        self.assertEqual(self.samples(batch)[0]["obstacle"], "")

    def test_announced_parts_count_until_they_are_abandoned(self):
        import os
        batch = self.site.post("/api/uploads").json()["id"]

        def announce(size):
            return self.site.post(f"/api/uploads/{batch}/parts", json={"name": "x", "size": size}).status_code

        self.assertEqual(announce(files.MOST_BATCH - 10), 200)
        self.assertEqual(announce(11), 422)
        (part,) = self.uploads.root.glob(f"*/{batch}/arriving/*")
        os.utime(part, (0, 0))
        self.assertEqual(announce(11), 200)
        self.assertEqual([p["size"] for p in self.site.get(f"/api/uploads/{batch}").json()["parts"]], [11])

    def test_newcomers_leave_room_for_others(self):
        def announce(who, size):
            head = {"x-user": who}
            batch = self.site.post("/api/uploads", headers=head).json()["id"]
            return self.site.post(f"/api/uploads/{batch}/parts", json={"name": "x", "size": size}, headers=head).status_code

        people = [f"0000-0000-0000-000{n}" for n in range(3)]
        with mock.patch.object(batches, "MOST_NEWCOMER", 100), mock.patch.object(batches, "MOST_NEWCOMERS", 150):
            self.assertEqual([announce(people[0], 80), announce(people[0], 30)], [200, 422])
            self.assertEqual([announce(people[1], 60), announce(people[2], 20)], [200, 422])
            self.assertEqual(announce("bob", 1000), 200)

    def test_leaves_out_the_fragments_of_the_spectrometer_software(self):
        mol = structures.molfile(ANISOLE)
        batch = self.send({**bruker("A/1"), "A/structure.mol": mol, "A/Fragments.sdf": structures.molfile("CCO") + "$$$$\n", "A/FragmentEditor.mol": structures.molfile("CC")})
        (sample,) = self.samples(batch)
        self.assertEqual(([m["from"] for m in sample["structures"]], sample["verdict"]), (["structure.mol"], FITS))

    def test_holds_back_a_sample_that_could_not_be_compared(self):
        known = self.uploads.known
        self.uploads.known = mock.Mock(side_effect=OSError("storage"))
        batch = self.checked()
        self.site.put("/api/uploads/account", json={"token": "1|abcdefghijkl"})
        self.assertIn("compared", self.samples(batch)[0]["obstacle"])
        self.assertEqual(self.submit(batch).status_code, 409)
        self.uploads.known = known
        self.uploads.compare_again()
        self.assertEqual((self.samples(batch)[0]["obstacle"], len(self.samples(batch)[0]["in_dataset"])), ("", 2))

    def test_finds_the_same_measurement_among_many_samples(self):
        from app.modules.dataset.common import sha256
        (self.root / "f").write_text("signal of all/A/1")
        ids = [f"N{n:08}" for n in range(60)]
        (self.store / "original/compound-samples.csv").write_text("compound_id,sample_id,source\n" + "".join(f"C2345678A,{i},nmrxiv\n" for i in ids))
        (self.store / f"original/{ids[-1]}").mkdir()
        (self.store / f"original/{ids[-1]}/source.json").write_text(json.dumps({"sha256": {"1/fid": sha256(self.root / "f")}}))
        found = self.samples(self.checked())[0]["in_dataset"]
        self.assertEqual((len(found), found[0]["sample"], found[0]["same"], found[1]["same"]), (50, ids[-1], True, None))

    def test_finds_the_same_measurement_in_a_sample_that_came_as_a_zip(self):
        self.site.put("/api/uploads/account", json={"token": "1|abcdefghijkl"})
        self.nmrxiv.address = "https://nmrxiv.org"
        (self.store / "original/N2345678A/source.json").write_text(json.dumps({"sha256": {"S584.zip": "93"}}))
        content = {**bruker("S584/1"), "S584/Classics_Estragole_NMReDATA.sdf": structures.molfile(ANISOLE), "S584/CMC/Classics_Estragole_cmcse.sdf": structures.molfile(ANISOLE), "S584/structure.mol": structures.molfile(ANISOLE), "S584/S584.nmredata.zip": "PK"}
        batch = self.send(zipped(content))
        (sample,) = self.samples(batch)
        self.assertEqual((sample["in_dataset"][0]["same"], sample["structure"]["from"]), (None, "structure.mol"))
        self.assertIn("not known whether", sample["obstacle"])
        self.assertEqual(self.submit(batch).status_code, 409)
        self.assertEqual(self.site.get(f"/api/uploads/{batch}").json()["problems"], ["S584.nmredata.zip: this zip file inside the upload was left out."])
        bag = self.store / "standardised/N2345678A/manifest-sha256.txt"
        bag.parent.mkdir(parents=True)
        for signal, same, obstacle in ((b"signal of S584/1", True, "This measurement is in nmrXiv already"), (b"another", False, "")):
            bag.write_text(f"{hashlib.sha256(signal).hexdigest()}  data/estra gole/1/fid\n{hashlib.sha256(b'x').hexdigest()} data/estra gole/1/acqu\n")
            (sample,) = self.samples(self.send(zipped(content)))
            self.assertEqual(({d["sample"]: d["same"] for d in sample["in_dataset"]}["N2345678A"], sample["obstacle"]), (same, obstacle))

    def test_others_see_nothing(self):
        batch = self.checked()
        for headers, status in (({"x-user": "bob"}, 404), ({"x-user": ""}, 403)):
            for path in ("", "/samples/S001/check", "/samples/S001/files"):
                self.assertEqual(self.site.get(f"/api/uploads/{batch}{path}", headers=headers).status_code, status)
        self.assertEqual(self.site.get("/api/uploads", headers={"x-user": "bob"}).json()["uploads"], [])
        self.assertEqual(self.site.get("/api/uploads", headers={"x-user": ".."}).json()["uploads"], [])

    def test_a_piece_can_be_sent_again(self):
        batch, data = self.site.post("/api/uploads").json()["id"], bundled(bruker("A/1"))
        at = f"/api/uploads/{batch}/parts/" + str(self.site.post(f"/api/uploads/{batch}/parts", json={"name": "x", "size": len(data)}).json()["part"])
        self.site.put(f"{at}?at=0", content=data[:150])
        self.assertEqual(self.site.put(f"{at}?at=200", content=b"x").json()["have"], 150)
        self.assertEqual(self.site.post(at).status_code, 422)  # not all there
        self.site.put(f"{at}?at=100", content=data[100:])
        self.assertEqual(self.site.put(f"{at}?at={len(data)}", content=b"more").status_code, 413)
        self.assertEqual(self.site.post(at).status_code, 200)

    def test_a_restart_goes_on(self):
        batch, data = self.site.post("/api/uploads").json()["id"], bundled(bruker("A/1"))
        at = f"/api/uploads/{batch}/parts/" + str(self.site.post(f"/api/uploads/{batch}/parts", json={"name": "x", "size": len(data)}).json()["part"])
        self.site.put(f"{at}?at=0", content=data)
        self.site.post(at)
        self.open()
        self.work()
        self.assertEqual(self.samples(batch)[0]["obstacle"], "Structure missing")

    def test_a_sample_that_stops_the_server_is_given_up(self):
        batch = self.send(bruker("A/1"))
        with mock.patch.object(checking, "check", side_effect=KeyboardInterrupt):
            self.site.put(f"/api/uploads/{batch}/samples/S001", json={"structure": ANISOLE})
            for _ in range(3):
                with self.assertRaises(KeyboardInterrupt):
                    self.uploads.work()
            self.work()
        self.assertEqual(self.samples(batch)[0]["obstacle"], "This sample could not be read")

    def post(self, batch, what, expected=200, method="post", **given):
        answer = self.site.request(method, f"/api/uploads/{batch}/{what}", json=given)
        self.assertEqual(answer.status_code, expected, answer.text)
        return answer.json()

    @staticmethod
    def tree(news):
        return {s["name"]: [e["name"] for e in s["experiments"]] for s in news["samples"]}

    def test_moves_experiments_into_a_new_folder_and_back(self):
        batch = self.send({**bruker("all/A/1"), **bruker("all/A/2", "1H"), **bruker("all/B/1"), "all/list.csv": f"folder,smiles\nA,{ANISOLE}\n"})
        made = self.post(batch, "folders", name="C")["made"]
        self.post(batch, "folders", 409, name="C")
        empty = self.samples(batch)[2]
        self.assertEqual((empty["obstacle"], empty["experiments"]), ("No spectra in this folder", []))
        self.assertFalse(self.uploads.work())
        news = self.post(batch, "move", items=[{"sample": "S001", "experiment": "1"}, {"sample": "S002", "experiment": "1"}], to=made)
        self.assertEqual(self.tree(news), {"A": ["2"], "B": [], "C": ["1", "1_2"]})
        self.assertEqual(news["samples"][0]["verdict"], "")
        self.assertEqual([(m["experiment"], m["from"], m["was"]) for m in news["moved"]], [("1", "S001", "1"), ("1_2", "S002", "1")])
        news = self.post(batch, "move", items=[{"sample": made, "experiment": "1"}], to="S001")
        self.assertEqual(self.tree(news), {"A": ["1", "2"], "B": [], "C": ["1_2"]})
        self.work()
        self.assertEqual(self.samples(batch)[0]["verdict"], FITS)
        self.post(batch, "move", 409, items=[{"sample": "S001", "experiment": "9"}], to=made)
        self.post(batch, "move", 409, items=[{"sample": "S001", "experiment": "1"}, {"sample": made, "experiment": "9"}], to="S002")
        self.assertEqual(self.tree(self.site.get(f"/api/uploads/{batch}").json())["A"], ["1", "2"])  # all or nothing
        self.post(batch, "move", 422, items=[{"sample": "S001"}], to=made)

    def test_renames_an_experiment(self):
        batch = self.send({**bruker("all/A/1"), **bruker("all/A/2"), "all/B/x.jdx": "##TITLE= x\n##.OBSERVE NUCLEUS= ^1H\n"})
        rename = "samples/S001/experiments"
        self.assertEqual(self.tree(self.post(batch, rename, method="put", experiment="1", name="carbon"))["A"], ["2", "carbon"])
        self.assertEqual((self.root / "uploads").glob("*/*/samples/S001/carbon/fid").__next__().read_text(), "signal of all/A/1")
        self.post(batch, rename, 409, "put", experiment="2", name="Carbon")
        for name in ("../x", "a/b", ".hidden", "a\\b", "a.", ""):
            self.post(batch, rename, 422, "put", experiment="2", name=name)
        self.post(batch, "samples/S002/experiments", 409, "put", experiment="x.jdx", name="y.jdf")
        self.assertEqual(self.tree(self.post(batch, "samples/S002/experiments", method="put", experiment="x.jdx", name="y.jdx"))["B"], ["y.jdx"])

    def test_what_is_removed_can_come_back(self):
        batch = self.send({**bruker("all/A/1"), **bruker("all/A/2"), **bruker("all/B/1"), "all/B/notes.pdf": "pdf", "all/list.csv": f"folder,smiles\nB,{ANISOLE}\n"})
        size = self.uploads.get("ada", batch)["bytes"]
        news = self.post(batch, "remove", items=[{"sample": "S001", "experiment": "1"}, {"sample": "S002"}])
        self.assertEqual((self.tree(news), [(r["in"], r["experiment"]) for r in news["removed"]]), ({"A": ["2"]}, [("A", "1"), ("B", "")]))
        self.assertNotIn("kept", news["removed"][0])
        news = self.post(batch, "restore", ids=news["put_away"])
        self.assertEqual((self.tree(news), news["removed"]), ({"A": ["1", "2"], "B": ["1"]}, []))
        self.assertEqual(news["samples"][1]["verdict"], FITS)  # nothing of it has changed
        self.assertEqual(self.uploads.get("ada", batch)["bytes"], size)
        ids = self.post(batch, "remove", items=[{"sample": "S001", "experiment": "1"}])["put_away"]
        whole = self.post(batch, "remove", items=[{"sample": "S001"}])["put_away"]
        self.post(batch, "restore", 409, ids=ids)  # its sample is away
        self.assertEqual(self.tree(self.post(batch, "restore", ids=ids + whole)), {"A": ["1", "2"], "B": ["1"]})
        self.post(batch, "remove", items=[{"sample": "S002"}])
        self.assertEqual(self.post(batch, "removed", method="delete")["removed"], [])
        self.assertLess(self.uploads.get("ada", batch)["bytes"], size)
        self.assertEqual([p.name for p in (self.root / "uploads").glob("*/*/samples/*")], ["S001"])
        self.assertEqual(list((self.root / "uploads").glob("*/*/extras/*")), [])

    def test_what_is_removed_follows_a_merged_sample(self):
        batch = self.send({**bruker("all/A/1"), **bruker("all/A/2"), **bruker("all/B/1"), **bruker("all/C/7")})
        ids = self.post(batch, "remove", items=[{"sample": "S001", "experiment": "1"}])["put_away"]
        for into, other in (("S002", "S001"), ("S003", "S002")):
            self.assertEqual(self.site.post(f"/api/uploads/{batch}/samples/{into}/merge", json={"samples": [other]}).status_code, 200)
        news = self.site.get(f"/api/uploads/{batch}").json()
        self.assertEqual((self.tree(news), news["removed"][0]["in"]), ({"C": ["1", "2", "7"]}, "C"))
        self.assertEqual(self.tree(self.post(batch, "restore", ids=ids)), {"C": ["1", "1_2", "2", "7"]})
        self.assertEqual(len(list((self.root / "uploads").glob("*/*/samples/S003/*/fid"))), 4)

    def test_what_came_back_before_a_problem_stays(self):
        batch = self.send({**bruker("all/A/1"), **bruker("all/A/2"), **bruker("all/A/3")})
        ids = self.post(batch, "remove", items=[{"sample": "S001", "experiment": "1"}, {"sample": "S001", "experiment": "2"}])["put_away"]
        with mock.patch("app.modules.uploads.folders.MOST_EXPERIMENTS", 2):
            self.post(batch, "restore", 409, ids=ids)
        news = self.site.get(f"/api/uploads/{batch}").json()
        self.assertEqual((self.tree(news), [r["experiment"] for r in news["removed"]]), ({"A": ["1", "3"]}, ["2"]))
        self.assertEqual(self.tree(self.post(batch, "restore", ids=ids[1:])), {"A": ["1", "2", "3"]})

    def test_folders_stay_apart_in_a_download(self):
        batch = self.send({**bruker("all/A/1"), **bruker("all/B/1"), **bruker("all/C/1")})
        for sid, name in (("S001", "x:y"), ("S002", "x_y"), ("S003", "X_Y.")):
            self.assertEqual(self.site.put(f"/api/uploads/{batch}/samples/{sid}", json={"name": name}).status_code, 200)
        got = self.site.get(f"/api/uploads/{batch}/zip", params={"item": ["S001", "S002", "S003"]})
        names = zipfile.ZipFile(io.BytesIO(got.content)).namelist()
        self.assertEqual((len(names), sorted({n.split("/")[0] for n in names})), (len(set(names)), ["X_Y (3)", "x_y", "x_y (2)"]))
        for name in (".", "..", ". ."):
            self.assertEqual(self.site.put(f"/api/uploads/{batch}/samples/S001", json={"name": name}).status_code, 422)
            self.post(batch, "folders", 422, name=name)
        self.assertEqual(folders.apart([{"id": "a", "name": ".."}, {"id": "b", "name": "."}]), {"a": "_", "b": "_ (2)"})

    def test_other_files_belong_to_the_closest_sample(self):
        found = [files.Found(PurePosixPath(p), "", {}) for p in ("all", "all/A")]
        others = {p: PurePosixPath(p) for p in ("all/x.pdf", "all/A/y.pdf", "all/A/deep/z.pdf", "all/B/w.pdf", "other/v.pdf")}
        self.assertEqual(list(files.by_folder(found, others).values()), [["all/x.pdf", "all/B/w.pdf"], ["all/A/y.pdf", "all/A/deep/z.pdf"]])

    def test_downloads_samples_and_experiments(self):
        batch = self.send({**bruker("all/A/1"), **bruker("all/A/2"), **bruker("all/B/1"), "all/A/notes.pdf": "pdf"})
        got = self.site.get(f"/api/uploads/{batch}/zip", params={"item": ["S001", "S002/1"]})
        with zipfile.ZipFile(io.BytesIO(got.content)) as z:
            self.assertIsNone(z.testzip())
            self.assertEqual({n.rsplit("/", 1)[0] for n in z.namelist() if n.endswith("fid")}, {"A/1", "A/2", "B/1"})
            self.assertEqual((z.read("A/notes.pdf"), z.read("B/1/fid")), (b"pdf", b"signal of all/B/1"))
        self.assertEqual(self.site.get(f"/api/uploads/{batch}/zip", params={"item": ["S001/../../x"]}).status_code, 409)
        self.assertEqual(self.site.get(f"/api/uploads/{batch}/zip", params={"item": ["S009"]}).status_code, 404)
        self.assertEqual(self.site.get(f"/api/uploads/{batch}/zip", params={"item": ["S001"]}, headers={"x-user": "bob"}).status_code, 404)

    def test_other_files_are_kept_and_published_only_on_request(self):
        content = {**bruker("all/A/1"), "all/list.csv": f"folder,smiles\nA,{ANISOLE}\n", "all/A/report/a.pdf": "pdf", "all/A/b.mol": "none", "all/readme.txt": "x"}
        with mock.patch.object(files, "MOST_EXTRA", 10):
            batch = self.send({**content, "all/A/big.mnova": "x" * 11})
        news = self.site.get(f"/api/uploads/{batch}").json()
        self.assertEqual(([x["name"] for x in news["samples"][0]["extras"]], sorted(news["not_kept"])), (["b.mol", "report/a.pdf"], ["all/A/big.mnova", "all/readme.txt"]))
        got = self.site.get(f"/api/uploads/{batch}/samples/S001/extras/report/a.pdf")
        self.assertEqual((got.content, got.headers["content-disposition"][:10]), (b"pdf", "attachment"))
        self.assertEqual(self.site.get(f"/api/uploads/{batch}/samples/S001/extras/%2e%2e/%2e%2e/batch.json").status_code, 404)
        sample, folder = self.uploads.get("ada", batch)["samples"][0], next((self.root / "uploads").glob("*/*/samples/S001"))
        for wanted in (False, True):
            there = nmrxiv.pack([(folder, sample, [], folder.parent.parent / "extras/S001")], {"licence": "CC-BY-4.0", "authors": [], "extras": wanted}, self.root / "out.zip")
            self.assertEqual(("sample/A/report/a.pdf" in there, "sample/A/b.mol" in there), (wanted, False))

    def assigned_file(self):
        """Anisole drawn from the ring, with assignments as MestReNova and others write them."""
        block = structures.molfile("c1ccccc1OC")
        return f"{block}>  <NMREDATA_ASSIGNMENT>\na, 159.7, 6\\\nb, 129.4, 2, 4\\\nc, 55.1, 8\\\nd, 3.8, H8\\\n\n$$$$\n"

    def test_reads_assignments_that_came_along(self):
        batch = self.send({**bruker("all/A/1"), **bruker("all/A/2", "1H"), "all/A/x.nmredata.sdf": self.assigned_file()})
        (sample,) = self.samples(batch)
        self.assertEqual(sample["assigned"], {"13C": [4, 7], "1H": [1, 6]})
        check = self.site.get(f"/api/uploads/{batch}/samples/S001/check").json()
        (user,) = check["users"]
        self.assertEqual((user["person"], user["from"], user["lost"]), ("you", "x.nmredata.sdf", 0))
        mol = Chem.MolFromMolBlock(check["molfile"])
        methyl = next(a.GetIdx() for a in mol.GetAtoms() if a.GetTotalNumHs() == 3)
        self.assertEqual({(a["spectrum"], a["shift"]): a["atoms"] for a in user["assignments"] if len(a["atoms"]) == 1 and a["shift"] < 100}, {("1", 55.1): [methyl], ("2", 3.8): [methyl]})

    def test_equivalent_atoms_share_a_shift_unless_they_have_their_own(self):
        def filled(smiles, given):
            return assigned.with_equivalent({("13C", float(n)): atoms for n, atoms in enumerate(given)}, structures.molfile(smiles)).values()

        prenyl = "CC(C)=CCOc1ccccc1"  # methyls 1 and 3, ortho 8 and 12, meta 9 and 11
        self.assertEqual([*filled(prenyl, [{1}, {3}, {8}, {11}])], [{1}, {3}, {8, 12}, {9, 11}])
        self.assertEqual([*filled(prenyl, [{1}, {8}, {12}])], [{1}, {8}, {12}])  # the other methyl has another shift
        self.assertEqual([*filled("CC(C)(C)OC(C)(C)C", [{1}])], [{1, 3, 4}])
        self.assertEqual([*filled("CC(C)C(O)c1ccccc1", [{1}])], [{1}])  # beside a stereocentre

    def test_reads_assignments_of_mestrenova(self):
        from test_dataset_mnova import FULL
        (given,) = assigned.in_file("x.mnova", FULL)
        self.assertEqual(set(given[1]), {(0, "13C", 18.1), (0, "1H", 1.22), (1, "13C", 58.2), (1, "1H", 3.7)})
        self.assertEqual(Chem.MolToSmiles(Chem.RemoveHs(given[0])), "CCO")

    def test_assigns_peaks_and_takes_them_along(self):
        batch = self.send({**bruker("all/A/1"), **bruker("all/A/2"), **bruker("all/B/1"), "all/list.csv": f"folder,smiles\nA,{ANISOLE}\nB,{ANISOLE}\n"})
        block = self.site.get(f"/api/uploads/{batch}/samples/S001/check").json()["molfile"]
        peak = {"spectrum": "1", "nucleus": "13C", "shift": 55.1, "atoms": [0]}
        saved = self.post(batch, "samples/S001/assignments", method="put", updated="", molfile=block, assignments=[peak])
        self.post(batch, "samples/S001/assignments", 409, "put", updated="", molfile=block, assignments=[])  # an old page
        for wrong in ({"spectrum": "7"}, {"atoms": [1]}, {"atoms": [99]}):  # 1 is the oxygen
            self.post(batch, "samples/S001/assignments", 409, "put", updated=saved["updated"], molfile=block, assignments=[{**peak, **wrong}])

        def counts(news):
            return [s["assigned"].get("13C", [0])[0] for s in news["samples"]]

        self.assertEqual(counts(self.site.get(f"/api/uploads/{batch}").json()), [1, 0])
        self.assertEqual(counts(self.post(batch, "samples/S001/experiments", method="put", experiment="1", name="x")), [1, 0])
        news = self.post(batch, "move", items=[{"sample": "S001", "experiment": "x"}], to="S002")
        self.assertEqual(counts(news), [0, 1])  # the same structure there
        ids = self.post(batch, "remove", items=[{"sample": "S002", "experiment": "x"}])["put_away"]
        self.assertEqual(counts(self.post(batch, "restore", ids=ids)), [0, 1])
        made = self.post(batch, "folders", name="C")["made"]
        news = self.post(batch, "move", items=[{"sample": "S002", "experiment": "x"}], to=made)
        self.assertEqual((counts(news), "peaks" in news["samples"][2]["experiments"][0]), ([0, 0, 0], False))
        self.assertEqual(counts(self.post(batch, "move", items=[{"sample": made, "experiment": "x"}], to="S001")), [1, 0, 0])
        self.post(batch, "samples/S001", method="put", structure="Cc1ccccc1")
        self.assertEqual(counts(self.site.get(f"/api/uploads/{batch}").json())[0], 0)

    def test_sends_assignments_to_nmrxiv(self):
        batch = self.send({**bruker("all/A/1"), **bruker("all/A/2", "1H"), "all/A/x.nmredata.sdf": self.assigned_file()})
        folder = next((self.root / "uploads").glob("*/*/samples/S001"))
        sample = self.uploads.get("ada", batch)["samples"][0]
        rows = assigned.current(folder.parent.parent, sample)
        nmrxiv.pack([(folder, sample, rows, None)], {"licence": "CC-BY-4.0", "authors": []}, self.root / "out.zip")
        with zipfile.ZipFile(self.root / "out.zip") as z:
            about = json.loads(z.read("sample/publication-metadata.json"))["hasPart"][0]["about"]
            drawn = Chem.MolFromMolBlock(z.read(f"sample/A/{sample['structure']['inchikey']}.mol").decode())
            (again,) = read_sdf(z.read("sample/A/assignments.nmredata.sdf").decode())
        peaks = {d["name"]: {p["peak"]: p["atom"] for p in d["assignments"]["atom_peaks"]} for d in about["hasPart"]}
        methyl = next(a.GetIdx() for a in drawn.GetAtoms() if a.GetTotalNumHs() == 3) + 1
        self.assertEqual((set(peaks), peaks["1_13c"][55.1], peaks["2_1h"]), ({"1_13c", "2_1h"}, f"C{methyl}", {3.8: f"H{methyl}"}))
        self.assertEqual(sorted((a + 1, n, p) for a, n, p in again.shifts), sorted((a, r["nucleus"], r["shift"]) for r in rows for a in r["atoms"]))

    def test_structures_merging_and_splitting(self):
        batch = self.send({**bruker("all/A/1"), **bruker("all/B/1"), "all/C/x.jdf": "x", "all/C/y.jdf": "y"})
        self.assertEqual([s["name"] for s in self.samples(batch)], ["A", "B", "C"])
        self.assertEqual(self.site.put(f"/api/uploads/{batch}/table", json={"text": f"A {ANISOLE}\nQ CCO"}).json()["unread"], ["Q: no sample has this name."])
        merged = self.site.post(f"/api/uploads/{batch}/samples/S001/merge", json={"samples": ["S002"]}).json()["samples"]
        self.assertEqual([[e["name"] for e in s["experiments"]] for s in merged], [["1", "1_2"], ["x.jdf", "y.jdf"]])
        apart = self.site.post(f"/api/uploads/{batch}/samples/S003/split").json()["samples"]
        self.assertEqual([(s["name"], [e["name"] for e in s["experiments"]]) for s in apart[1:]], [("x", ["x.jdf"]), ("y", ["y.jdf"])])
        self.work()
        self.assertEqual([s["verdict"] for s in self.samples(batch)], [FITS, "", ""])
        self.assertEqual(self.site.put(f"/api/uploads/{batch}/samples/S001", json={"name": "x"}).status_code, 409)
        self.assertEqual(self.site.put(f"/api/uploads/{batch}/samples/S001", json={"structure": "C1CC("}).status_code, 409)
        self.site.put(f"/api/uploads/{batch}/samples/S001", json={"structure": "CCO"})
        self.assertEqual(self.samples(batch)[0]["verdict"], "")

    def test_only_what_passed_can_be_submitted(self):
        batch = self.checked()
        self.assertEqual(self.submit(batch).json()["detail"], "Connect your nmrXiv account first")
        self.site.put("/api/uploads/account", json={"token": "1|right-token"})
        self.assertEqual(self.submit(batch, confirmed=False).status_code, 422)
        self.assertEqual(self.submit(batch, licence=None).status_code, 422)
        self.assertEqual(self.submit(batch, authors=[]).status_code, 422)
        self.peaks = [210.0, 41.0, 35.5, 27.0, 22.0]
        batch = self.checked()
        self.assertEqual(self.site.put(f"/api/uploads/{batch}/samples/S001", json={"reason": "I know"}).status_code, 409)
        self.assertEqual(self.submit(batch).json()["detail"], "A: Does not fit its structure")
        self.peaks = []
        batch = self.checked()
        self.assertIn("say why", self.submit(batch).json()["detail"])
        self.site.put(f"/api/uploads/{batch}/samples/S001", json={"reason": "Only a proton spectrum"})
        self.assertEqual(self.submit(batch).status_code, 200)

    def test_what_nmrxiv_cannot_read_is_not_submitted(self):
        content = bruker("all/A/1")
        del content["all/A/1/acqu"]
        batch = self.send({**content, "all/list.csv": f"folder,smiles\nA,{ANISOLE}\n"})
        self.assertEqual(self.samples(batch)[0]["obstacle"], "nmrXiv cannot read experiment 1: acqu missing")

    def test_submits_and_follows_a_sample(self):
        batch = self.checked()
        self.assertEqual(self.site.put("/api/uploads/account", json={"token": "wrong-token-1"}).status_code, 422)
        bad = self.site.put("/api/uploads/account", json={"token": "has spaces in it"})
        self.assertNotIn("spaces", bad.text)
        self.assertEqual(self.site.put("/api/uploads/account", json={"token": "1|right-token"}).json(), {"account": "Ada"})
        paper = {"title": "On anisole", "authors": "Lovelace A", "text": "J. Org. Chem., 2026", "doi": "10.1021/x"}
        self.assertEqual(self.submit(batch, citations=[{**paper, "doi": "10.1/x"}]).status_code, 422)
        self.assertEqual(self.submit(batch, terms=False).status_code, 422)
        self.assertEqual(self.submit(batch, release_date="2099-01-01").status_code, 422)  # nmrXiv has no embargo for single samples
        self.assertEqual(self.submit(batch, citations=[paper], description="From our paper.", keywords=["ethers"]).status_code, 200)
        self.assertEqual(self.submit(batch).json()["detail"], "A: Submitted already")
        self.assertEqual(self.site.put(f"/api/uploads/{batch}/samples/S001", json={"name": "B"}).status_code, 409)
        self.assertEqual(self.site.delete(f"/api/uploads/{batch}").status_code, 409)
        self.uploads.deliver()
        ((external, link, token),) = self.nmrxiv.sent
        self.assertEqual((external, token), (f"nmr-data-{batch}-s001", "1|right-token"))
        self.assertTrue(link.startswith("https://storage.example/"))
        with zipfile.ZipFile(io.BytesIO(self.outbox.all[0])) as z:
            names, told = z.namelist(), json.loads(z.read("sample/publication-metadata.json"))
        self.assertIn("sample/A/1_13c/acqus", names)
        self.assertEqual([n for n in names if n.endswith(".mol")], ["sample/A/RDOXTESZEPMUJZ-UHFFFAOYSA-N.mol"])
        study = told["hasPart"][0]
        self.assertEqual((study["name"], study["license"]["rightsIdentifier"], study["author"][0]["familyName"]), ("A", "CC-BY-4.0", "Lovelace"))
        self.assertEqual(study["author"][0]["identifier"], "0000-0002-1825-0097")  # nmrXiv takes no web address
        self.assertEqual((study["author"][0]["roleName"], study["author"][0]["affiliation"]["@id"]), ("DataCurator", "https://ror.org/05qpz1x62"))
        self.assertEqual((study["citation"][0]["title"], study["citation"][0]["url"], study["keywords"][0]["name"]), ("On anisole", "https://doi.org/10.1021/x", "ethers"))
        self.assertEqual(study["about"]["hasBioChemEntityPart"]["smiles"], ANISOLE)
        self.nmrxiv.status = {"status": "PUBLISHED", "project": None, "samples": [{"name": "A (A)", "identifier": "NMRXIV:S1", "doi": "10.57992/x", "url": "https://nmrxiv.org/S1"}]}
        self.uploads.deliver()
        sub = self.samples(batch)[0]["submission"]
        self.assertEqual((sub["state"], sub["doi"], self.outbox.files), ("published", "10.57992/x", {}))
        kept = json.loads((self.store / "submissions/ada.json").read_text())["submissions"][external]
        self.assertEqual((kept["state"], [s["state"] for s in kept["steps"]], kept["licence"]), ("published", ["sent", "published"], "CC-BY-4.0"))
        everything = b"".join(p.read_bytes() for p in self.root.rglob("*") if p.is_file())
        self.assertNotIn(b"right-token", everything + self.site.get(f"/api/uploads/{batch}").content)
        self.assertEqual(self.site.delete(f"/api/uploads/{batch}").status_code, 200)

    def test_a_lost_answer_does_not_send_twice(self):
        batch = self.checked()
        self.site.put("/api/uploads/account", json={"token": "1|right-token"})
        self.submit(batch)
        self.nmrxiv.lost, self.nmrxiv.status = True, {"status": "FAILED"}  # its queue may try again
        for _ in range(3):
            self.uploads.asked.clear()
            self.uploads.deliver()
        self.assertEqual((len(self.nmrxiv.sent), self.samples(batch)[0]["submission"]["state"], len(self.outbox.files)), (1, "sent", 1))
        with mock.patch.object(batches, "since", return_value=batches.PATIENCE + 1):
            self.uploads.asked.clear()
            self.uploads.deliver()
        self.assertEqual((self.samples(batch)[0]["submission"]["state"], self.outbox.files, self.samples(batch)[0]["obstacle"]), ("failed", {}, ""))
        self.submit(batch)
        self.uploads.deliver()
        self.assertEqual(self.nmrxiv.sent[0][0], self.nmrxiv.sent[1][0])  # the same id, so that nmrXiv knows it

    def test_an_account_is_connected_once(self):
        batch = self.checked()
        self.site.put("/api/uploads/account", json={"token": "1|right-token"})
        self.submit(batch)
        self.open()  # a restart
        self.assertEqual(self.site.get("/api/uploads").json()["account"], "Ada")
        self.uploads.deliver()
        self.assertEqual(len(self.nmrxiv.sent), 1)
        self.assertEqual([p.stat().st_mode & 0o777 for p in (self.root / "uploads/accounts", self.root / "cache/key")], [0o600, 0o600])
        self.nmrxiv.address = "https://nmrxiv.org"  # another nmrXiv has other accounts
        self.open()
        self.assertEqual(self.site.get("/api/uploads").json()["account"], "")
        self.nmrxiv.address = "https://nmrxiv.example"
        (self.root / "cache/key").unlink()  # without the key the file is worth nothing
        self.open()
        self.assertEqual(self.site.get("/api/uploads").json()["account"], "")
        self.site.put("/api/uploads/account", json={"token": "1|right-token"})
        self.open()
        self.assertEqual(self.site.delete("/api/uploads/account").json(), {"account": ""})
        self.assertEqual(self.nmrxiv.revoked, ["1|right-token"])
        self.open()
        self.assertEqual(self.site.get("/api/uploads").json()["account"], "")

    def test_connects_by_signing_in_to_nmrxiv(self):
        def leave(who="ada"):
            door = self.site.post("/api/uploads/account/connect", json={"back": f"{'a' * 16}/submit"}, headers={"x-user": who}).json()["url"]
            self.assertTrue(door.startswith("https://nmrxiv.example/connect/nmr-data?redirect_uri=https%3A%2F%2Fbrowser.example%2Fapi%2Fuploads%2Faccount%2Freturn&"))
            return dict(p.split("=") for p in door.split("?")[1].split("&"))

        def back(state, code="good-code", who="ada"):
            answer = self.site.get(f"/api/uploads/account/return?state={state}&code={code}", headers={"x-user": who}, follow_redirects=False)
            return answer.status_code, answer.headers["location"]

        sent = leave()
        self.assertNotIn("via", sent)
        self.assertEqual(back(sent["state"]), (303, f"/#upload/{'a' * 16}/submit"))
        self.assertEqual(self.site.get("/api/uploads").json()["account"], "Ada")
        self.site.delete("/api/uploads/account")
        for state, code in ((sent["state"], "good-code"), (leave()["state"] + "x", "good-code"), (leave()["state"], "bad-code"), (leave("0000-0002-1825-0097")["state"], "good-code")):
            back(state, code)
            found = self.site.get("/api/uploads").json()
            self.assertEqual((found["account"], bool(found["trouble"])), ("", True))
            self.assertEqual(self.site.get("/api/uploads").json()["trouble"], "")  # told once
        self.assertEqual(leave("0000-0002-1825-0097")["via"], "orcid")
        self.assertEqual(self.site.post("/api/uploads/account/connect", json={"back": "//evil.example"}).status_code, 422)
        late = leave()["state"]
        with mock.patch("app.modules.uploads.accounts.time.monotonic", return_value=1e12):
            back(late)
        self.assertEqual(self.site.get("/api/uploads").json()["account"], "")
        self.nmrxiv.can = {}
        self.assertEqual(self.site.post("/api/uploads/account/connect", json={}).status_code, 409)

    def test_several_samples_as_one_publication(self):
        batch = self.send({**bruker("all/A/1"), **bruker("all/B/1"), "all/list.csv": f"folder,smiles\nA,{ANISOLE}\nB,{ANISOLE}\n"})
        self.site.put("/api/uploads/account", json={"token": "1|right-token"})
        paper = {"title": "On anisole", "authors": "Lovelace A"}
        whole = {"publish_as": "project", "name": "Ethers", "description": "Two samples of anisole", "keywords": ["ethers"], "citations": [paper]}
        self.assertEqual(self.submit(batch, "S001", "S002", **whole).status_code, 422)  # the DOI is missing, and there is no embargo
        for lack in ("name", "description", "keywords", "citations"):
            self.assertEqual(self.submit(batch, "S001", "S002", **{**whole, lack: whole[lack][:0]}, release_date="2099-01-01").status_code, 422)
        self.assertEqual(self.submit(batch, "S001", "S002", **whole, release_date="2020-01-01").status_code, 422)
        self.nmrxiv.can = {"connect": True}
        self.assertEqual(self.submit(batch, "S001", "S002", **whole, release_date="2099-01-01").status_code, 409)
        self.nmrxiv.can = {"publications": True}
        self.assertEqual(self.submit(batch, "S001", "S002", **whole, release_date="2099-01-01").status_code, 200)
        self.uploads.deliver()
        ((external, _, _),) = self.nmrxiv.sent
        self.assertRegex(external, rf"^nmr-data-{batch}-p[0-9a-f]{{10}}$")
        self.assertEqual(self.nmrxiv.details["release_date"], "2099-01-01")
        with zipfile.ZipFile(io.BytesIO(self.outbox.all[0])) as z:
            told = json.loads(z.read("sample/publication-metadata.json"))
            self.assertLessEqual({"sample/A/1_13c/fid", "sample/B/1_13c/fid"}, set(z.namelist()))
        self.assertEqual((told["name"], told["description"], [s["name"] for s in told["hasPart"]], told["citation"][0]["title"]), ("Ethers", "Two samples of anisole", ["A", "B"], "On anisole"))
        self.nmrxiv.status = {"status": "EMBARGO", "project": {"name": "Ethers", "identifier": "P9", "doi": "10.57992/p9", "url": "https://nmrxiv.example/projects/9"},
                              "samples": [{"name": n, "identifier": f"S{n}", "doi": f"10.57992/{n}", "url": "https://nmrxiv.example/S"} for n in "BA"]}
        self.uploads.deliver()
        subs = [s["submission"] for s in self.samples(batch)]
        self.assertEqual([(s["state"], s["doi"], s["url"], s["project"]["doi"]) for s in subs], [("embargo", "10.57992/A", "", "10.57992/p9"), ("embargo", "10.57992/B", "", "10.57992/p9")])
        kept = json.loads((self.store / "submissions/ada.json").read_text())["submissions"]
        self.assertEqual({(k[-5:], v["state"], v["release_date"]) for k, v in kept.items()}, {("-s001", "embargo", "2099-01-01"), ("-s002", "embargo", "2099-01-01")})
        self.assertEqual((self.outbox.files, self.submit(batch).json()["detail"]), ({}, "A: Submitted already"))

    def test_looks_up_articles_people_and_places(self):
        crossref = {"message": {"title": ["On <i>anisole</i>"], "author": [{"given": "Ada Mary", "family": "Lovelace", "ORCID": "http://orcid.org/0000-0002-1825-0097", "affiliation": [{"name": "Jena"}]}, {"name": "A group"}],
                                "container-title": ["J. Org. Chem."], "issued": {"date-parts": [[2026, 1]]}, "volume": "91", "issue": "2", "page": "1-9"}}
        datacite = {"data": {"attributes": {"titles": [{"title": "Spectra"}], "creators": [{"givenName": "Ada", "familyName": "Lovelace", "nameIdentifiers": [], "affiliation": []}], "publisher": "nmrXiv", "publicationYear": 2025}}}
        record = {"person": {"name": {"given-names": {"value": "Ada"}, "family-name": {"value": "Lovelace"}}}, "activities-summary": {"employments": {"affiliation-group": [
            {"summaries": [{"employment-summary": {"end-date": {"year": {}}, "organization": {"name": "Before"}}}]},
            {"summaries": [{"employment-summary": {"end-date": None, "organization": {"name": "Jena", "disambiguated-organization": {"disambiguation-source": "ROR", "disambiguated-organization-identifier": "https://ror.org/05qpz1x62"}}}}]}]}}}
        ror = {"items": [{"id": "https://ror.org/05qpz1x62", "names": [{"value": "FSU", "types": ["acronym"]}, {"value": "University of Jena", "types": ["ror_display", "label"]}], "locations": [{"geonames_details": {"name": "Jena", "country_name": "Germany"}}]}]}
        answers = {"api.crossref.org/works/10.1021%2Fx": crossref, "api.datacite.org/dois/10.57992%2Fx": datacite, "pub.orcid.org": record, "api.ror.org": ror}
        with mock.patch("app.modules.uploads.lookup.ask", lambda address: next((v for k, v in answers.items() if k in address), None)):
            found = self.site.get("/api/uploads/lookup/article?doi=10.1021/x").json()["found"]
            self.assertEqual(found["citation"], {"title": "On anisole", "authors": "Lovelace AM, A group", "text": "J. Org. Chem., 2026, 91(2), 1-9", "doi": "10.1021/x"})
            self.assertEqual(found["authors"], [{"given": "Ada Mary", "family": "Lovelace", "orcid": "0000-0002-1825-0097", "affiliation": "Jena", "ror": ""}])
            self.assertEqual(self.site.get("/api/uploads/lookup/article?doi=10.57992/x").json()["found"]["citation"]["text"], "nmrXiv, 2025")
            self.assertIsNone(self.site.get("/api/uploads/lookup/article?doi=10.9999/x").json()["found"])
            self.assertEqual(self.site.get("/api/uploads/lookup/person?orcid=0000-0002-1825-0097").json()["found"], {"given": "Ada", "family": "Lovelace", "orcid": "0000-0002-1825-0097", "affiliation": "Jena", "ror": "https://ror.org/05qpz1x62"})
            self.assertEqual(self.site.get("/api/uploads/lookup/organisations?name=jena").json()["found"], [{"name": "University of Jena", "place": "Jena, Germany", "ror": "https://ror.org/05qpz1x62"}])
            self.assertIsNone(self.site.get("/api/uploads/lookup/article?doi=10.1021/x&crossref=false").json()["found"])
        self.assertEqual(self.site.post("/api/uploads/lookup/article", json={"doi": "10.1021/x", **crossref}).json()["found"], found)  # asked by the page
        self.assertEqual(self.site.post("/api/uploads/lookup/article", json={"doi": "10.1021/x", "message": {"author": 1}}).status_code, 503)
        self.assertEqual(self.site.get("/api/uploads/lookup/article?doi=../x").status_code, 422)
        with mock.patch("app.modules.uploads.lookup.ask", return_value={"message": {"issued": {"date-parts": [[]]}}}):
            self.assertEqual(self.site.get("/api/uploads/lookup/article?doi=10.1021/x").status_code, 503)
        with mock.patch("app.modules.uploads.lookup.ask", side_effect=lookup.Unreachable):
            self.assertEqual(self.site.get("/api/uploads/lookup/article?doi=10.1021/x").status_code, 503)

    def test_nothing_is_submitted_unless_switched_on(self):
        batch = self.checked()
        for off in ({"to": None}, {"outbox": None}):
            self.open(**off)
            self.assertEqual(self.site.get("/api/uploads").json()["nmrxiv"], "")
            self.assertEqual(self.site.put("/api/uploads/account", json={"token": "1|right-token"}).status_code, 409)
            self.assertEqual(self.submit(batch).status_code, 409)

    def test_old_uploads_disappear(self):
        batch = self.checked()
        file = next(self.root.glob("uploads/*/*/batch.json"))
        old = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=batches.DAYS + 1)).isoformat(timespec="seconds")
        file.write_text(json.dumps({**json.loads(file.read_text()), "created": old}))
        self.uploads.clean()
        self.assertEqual(self.site.get(f"/api/uploads/{batch}").status_code, 404)


if __name__ == "__main__":
    unittest.main()


def test_a_raw_signal_beside_its_spectrum_is_not_read_again(tmp_path, monkeypatch):
    for name in ("1h.dx", "1h.fid.dx", "13c.fid.dx"):
        (tmp_path / name).write_text("x")
    seen = []
    monkeypatch.setattr(checking, "pick_peaks", lambda folder, *_, **__: seen.extend(sorted(p.name for p in folder.rglob("*") if p.is_file())) or {})
    checking.peaks_of(tmp_path, [{"name": n, "nuclei": [k], "dimension": 1, "solvent": "", "form": "jcamp", "kind": k.lower(), "pulse": ""}
                                 for n, k in (("1h.dx", "1H"), ("1h.fid.dx", "1H"), ("13c.fid.dx", "13C"))], ["nmr-cli"])
    assert seen == ["13c.fid.dx", "1h.dx"]
