"""Calculations by Nutmeg in the dataset browser, with a made-up Nutmeg."""
import json
import os
import tempfile
import unittest
import unittest.mock
from pathlib import Path

from fastapi.testclient import TestClient
from rdkit import Chem
from rdkit.Chem import AllChem

from app.modules import calculations
from app.modules.calculations import Nutmeg, NutmegError
from app.modules.dataset.common import UsageError
from app.modules.dataset_browser import FolderStore, create_app

CID, SALT = "C2345678A", "C2345678B"
HERE = {"origin": "http://localhost:8765"}
URL = f"/api/compounds/{CID}/calculations"
CLUSTER = {"value": "usercluster_1", "label": "Draco (online)", "available": True}


def geometry_of(smiles):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(mol, randomSeed=7)
    return mol


class FakeNutmeg(Nutmeg):
    """Answers as Nutmeg does, from a dictionary of jobs."""

    def __init__(self, target=""):
        super().__init__("https://nutmeg.example.org", "secret", target)
        self.jobs, self.sent, self.down = {}, [], False
        self.targets = [{"value": "local", "label": "This server", "available": True}, CLUSTER]

    def ask(self, path, body=None):
        if self.down:
            raise NutmegError("Nutmeg does not answer")
        if path == "/targets":
            return json.dumps(self.targets).encode()
        if body is not None:
            self.sent.append(body)
            job_id = f"job{len(self.sent)}"
            self.jobs[job_id] = {"job_id": job_id, "status": "queued", "input_smiles": body["smiles"], "solvent": body["solvent"], "preset": body["preset"]}
            return json.dumps(self.jobs[job_id]).encode()
        job_id, _, rest = path.strip("/").partition("/")
        if job_id not in self.jobs:
            raise NutmegError("gone", 404)
        if rest:
            return (Chem.MolToMolBlock(geometry_of(self.jobs[job_id]["input_smiles"])) + "$$$$\n").encode()
        return json.dumps(self.jobs[job_id]).encode()

    def finish(self, job_id="job1", **changes):
        mol = geometry_of(self.jobs[job_id]["input_smiles"])

        def of(symbol, base):
            return [{"index": a.GetIdx() + 1, "atom": symbol, "shift": base + a.GetIdx()} for a in mol.GetAtoms() if a.GetSymbol() == symbol]

        self.jobs[job_id].update({"status": "complete", "completed_at": "2026-12-27T12:00:00Z", "nwchem_version": "7.2.2", "nmr_results": {
            "h1_shifts": of("H", 1.0), "c13_shifts": of("C", 10.0), "functional": "pbe0", "basis_set": "6-311+G(2d,p)",
            "h1_expected_mae": "+/- 0.08 ppm", "c13_expected_mae": "+/- 1.71 ppm"}} | changes)


class CalculationsTest(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        (self.root / "original").mkdir()
        self.compounds("CCO")
        self.nutmeg = FakeNutmeg()
        self.client = self.serve(self.nutmeg)

    def compounds(self, smiles):
        (self.root / "original" / "compounds.csv").write_text(f"compound_id,name,smiles\n{CID},spirit,{smiles}\n{SALT},salt,[Na+].[Cl-]\n")

    def serve(self, nutmeg, author="Ada"):
        return TestClient(create_app(FolderStore(self.root), author, self.root, calculator=nutmeg), base_url="http://localhost:8765", raise_server_exceptions=False)

    def submit(self, client=None, url=URL, headers=HERE, solvent="dmso", method="pbe0"):
        return (client or self.client).post(url, json={"solvent": solvent, "method": method}, headers=headers)

    def stored(self):
        return [p.relative_to(self.root).as_posix() for p in self.root.rglob("*.json")]

    def only(self):
        [found] = self.client.get(URL).json()["calculations"]
        return found

    def test_submits_to_the_cluster_without_the_name_and_imports_the_results(self):
        answer = self.submit()
        self.assertEqual(answer.status_code, 200, answer.text)
        self.assertEqual(self.nutmeg.sent, [{"smiles": "CCO", "solvent": "dmso", "preset": "pbe0", "name": CID, "execution_target": "usercluster_1"}])
        self.assertEqual((self.only()["status"], self.only()["state"]), ("submitted", "Waiting"))
        self.assertEqual(self.client.get(f"{URL}/dmso-pbe0.sdf").status_code, 404)
        self.nutmeg.finish()
        found = self.only()
        self.assertEqual((found["status"], found["person"], found["expected_error"]), ("complete", "Ada", {"1H": 0.08, "13C": 1.71}))
        self.assertEqual(self.stored(), [f"calculated/nutmeg/{CID}/dmso-pbe0.json"])
        self.assertEqual([s["atoms"] for s in found["signals"]["13C"]], [[1], [0]])
        # atoms 3 to 5 are the CH3, 6 and 7 the CH2, 8 the OH; equivalent hydrogens get their mean
        self.assertEqual([(s["shift"], s["members"], s["atoms"]) for s in found["signals"]["1H"]], [(9.0, [8], [2]), (7.5, [6, 7], [1]), (5.0, [3, 4, 5], [0])])
        self.nutmeg.down = True
        self.assertEqual(self.only(), found)  # stored, so Nutmeg is not asked again
        sdf = self.client.get(f"{URL}/dmso-pbe0.sdf").text
        self.assertEqual(Chem.MolFromMolBlock(sdf, removeHs=False).GetNumAtoms(), 9)
        self.assertIn("PBE0/6-31G* in DMSO-d6 (COSMO)", sdf)

    def test_submits_once_unless_it_failed_or_the_structure_changed(self):
        self.submit()
        self.assertEqual(self.submit().status_code, 409)
        self.nutmeg.jobs["job1"].update(status="failed", error_message="did not converge")
        self.assertEqual(self.only()["error"], "did not converge")
        self.assertEqual(self.submit().status_code, 200)
        self.assertFalse(self.only()["outdated"])
        self.compounds("CCCO")
        self.assertTrue(self.only()["outdated"])
        self.assertEqual(self.submit().status_code, 200)
        self.assertEqual(len(self.nutmeg.sent), 3)

    def test_counts_the_atoms_as_the_assigned_shifts_do(self):
        (self.root / "hose").mkdir()
        table = self.root / "hose" / "compounds.csv"
        table.write_text(f"compound_id,smiles\n{CID},OCC\n")
        self.submit()
        table.write_text(f"compound_id,smiles\n{CID},OCCC\n")  # of an older dataset
        self.submit(solvent="water")
        self.assertEqual([job["smiles"] for job in self.nutmeg.sent], ["OCC", "CCO"])

    def test_refuses_what_it_cannot_or_may_not_do(self):
        self.assertEqual(self.submit(headers={"origin": "https://elsewhere.example"}).status_code, 403)
        self.assertEqual(self.submit(solvent="../x").status_code, 422)
        self.assertEqual(self.submit(url=URL.replace(CID, SALT)).status_code, 422)
        self.assertEqual(self.submit(self.serve(None)).status_code, 503)
        self.assertEqual(self.submit(self.serve(self.nutmeg, author="")).status_code, 403)
        self.nutmeg.down = True
        self.assertEqual(self.submit().json()["detail"], "Nutmeg does not answer")
        self.assertEqual((self.nutmeg.sent, self.stored()), ([], []))

    def test_never_runs_on_nutmegs_own_server(self):
        self.nutmeg.targets = self.nutmeg.targets[:1]
        self.assertEqual(self.submit().status_code, 502)
        self.nutmeg.targets = [{**CLUSTER, "available": False}]
        self.assertIn("takes no jobs now", self.submit().json()["detail"])
        self.assertEqual(self.nutmeg.sent, [])
        self.nutmeg.targets = [CLUSTER, {"value": "usercluster_2", "label": "Ara (online)", "available": True}]
        self.nutmeg.target = "Ara"
        self.assertEqual(self.nutmeg.place()["value"], "usercluster_2")

    def test_keeps_waiting_while_nutmeg_is_away_and_says_when_a_job_is_gone(self):
        self.submit()
        self.nutmeg.down = True
        self.assertEqual((self.only()["status"], self.only()["state"]), ("submitted", "Nutmeg does not answer"))
        self.nutmeg.down = False
        self.nutmeg.jobs.clear()
        self.assertEqual(self.only()["status"], "failed")

    def test_does_not_import_results_for_something_else(self):
        for change in ({"solvent": "water"}, {"nmr_results": {"h1_shifts": [{"index": 1, "shift": 1.0}], "c13_shifts": [], "functional": "x", "basis_set": "x"}}):
            with self.subTest(change):
                self.submit()
                self.nutmeg.finish(list(self.nutmeg.jobs)[-1], **change)
                self.assertIn("cannot be used", self.only()["error"])

    def test_asks_again_if_nutmeg_offers_another_stereoisomer(self):
        with unittest.mock.patch.object(self.nutmeg, "json", side_effect=[[CLUSTER], {"existing": True, "input_smiles": "C[C@H](O)F"}, {"job_id": "new"}]) as asked:
            self.assertEqual(self.nutmeg.submit("C[C@@H](O)F", "chcl3", "pbe0", CID), {"job_id": "new"})
        self.assertTrue(asked.call_args.args[1]["force"])

    def test_structures(self):
        for smiles in ("", "[Na+].[Cl-]", "C[N+](C)(C)C", "C[CH2]", "Ic1ccccc1"):
            self.assertTrue(calculations.problem_with(smiles), smiles)
        for smiles in ("CCO", "C[N+](=O)[O-]", "Brc1ccccc1"):
            self.assertEqual(calculations.problem_with(smiles), "", smiles)
        self.assertEqual([calculations.open_stereo(Chem.MolFromSmiles(s)) for s in ("CC(O)F", "C[C@H](O)F", "CC=CC")], [1, 0, 1])
        # the hydrogens of a CH2 beside a stereocentre differ, those of ethanol do not
        groups = calculations.equivalent(Chem.MolToMolBlock(geometry_of("C[C@H](O)CCl")))
        self.assertEqual(sorted(len(g) for g in groups if g[0] >= 5), [1, 1, 1, 1, 3])

    def test_settings(self):
        def made(url, **variables):
            with unittest.mock.patch.dict(os.environ, variables, clear=True):
                return calculations.from_environment(url)
        self.assertIsNone(made("https://nutmeg.example.org"))
        self.assertIsNone(made("", NUTMEG_TOKEN="x"))
        self.assertEqual(made("https://nutmeg.example.org/", NUTMEG_TOKEN="x", NUTMEG_TARGET="Draco").target, "Draco")
        with self.assertRaises(UsageError):
            made("http://nutmeg.example.org", NUTMEG_TOKEN="x")

    def test_notes_who_submitted_in_the_history(self):
        self.submit()
        self.assertIn("calculation submitted", (self.root / "history" / f"{CID}.jsonl").read_text())
