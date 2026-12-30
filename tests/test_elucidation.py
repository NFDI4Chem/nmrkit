"""The elucidation tools, tested on made-up spectra and results, without LSD, AILSA or Java."""
import io
import os
import tempfile
import time
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

pytest.importorskip("rdkit")
pytest.importorskip("numpy")
pytest.importorskip("scipy")

import numpy as np
from rdkit import Chem

from app.modules.elucidation import solver, spectra, upload
from app.modules.elucidation.solver import Problem


def carbon(ppm, h, hyb):
    return {"ppm": ppm, "h": h, "hyb": hyb}


ETHYL_ACETATE = {
    "formula": "C4H8O2",
    "carbons": [carbon(171.0, 0, 2), carbon(60.4, 2, 3), carbon(21.0, 3, 3), carbon(14.2, 3, 3)],
    "others": [{"element": "O", "hyb": 2}, {"element": "O"}],
}
# as LSD writes it: element, valence, H, ..., charge, then neighbour and bond order
RESULT = """# From file: x.lsd.
#
OUTLSD
6 1
 1  C 4 0 3 3  0   5 2   6 1   3 1   0 0
 1  C 4 2 2 2  0   6 1   4 1   0 0   0 0
 1  C 4 3 1 1  0   1 1   0 0   0 0   0 0
 1  C 4 3 1 1  0   2 1   0 0   0 0   0 0
 1  O 2 0 1 1  0   1 2   0 0   0 0   0 0
 1  O 2 0 2 2  0   1 1   2 1   0 0   0 0
6 2
 1  C 4 0 3 3  0   5 2   6 1   2 1   0 0
 1  C 4 2 2 2  0   1 1   4 1   0 0   0 0
 1  C 4 3 1 1  0   6 1   0 0   0 0   0 0
 1  C 4 3 1 1  0   2 1   0 0   0 0   0 0
 1  O 2 0 1 1  0   1 2   0 0   0 0   0 0
 1  O 2 0 2 2  0   1 1   3 1   0 0   0 0
0
"""


class Predictor:
    """Shifts by the neighbours of a carbon."""

    def shifts(self, mol):
        def of(a):
            oxygens = sum(n.GetSymbol() == "O" for n in a.GetNeighbors())
            return {2: 171.0, 1: 60.0}.get(oxygens, 18.0)

        return {a.GetIdx(): {"shift": of(a), "usual": 2.0, "spheres": 4, "compounds": 9} for a in mol.GetAtoms() if a.GetSymbol() == "C"}


class ProblemTest(unittest.TestCase):
    def test_a_correct_problem_has_no_faults(self):
        self.assertEqual(solver.problems_of(Problem(**ETHYL_ACETATE)), [])

    def test_faults_are_named(self):
        wrong = Problem(formula="C2H6O", carbons=[carbon(58, 2, 3), carbon(18, 3, 2)], others=[{"element": "O"}],
                        hmbc=[{"carbons": [1], "proton_on": 3}, {"carbons": [9], "proton_on": 1}, {"carbons": [1], "proton_on": 1}])
        said = " ".join(solver.problems_of(wrong))
        for part in ("6 H, the atoms have 5", "do not come in pairs", "atom 2 (C, h 3, hyb 2)", "atom 3 has no hydrogen", "no such atom", "its own carbon"):
            self.assertIn(part, said)

    def test_nitro_group(self):
        nitromethane = {"formula": "CH3NO2", "carbons": [carbon(62.5, 3, 3)],
                        "others": [{"element": "N", "hyb": 2, "charge": 1}, {"element": "O", "hyb": 2}, {"element": "O", "charge": -1}]}
        self.assertEqual(solver.problems_of(Problem(**nitromethane)), [])
        self.assertIn("MULT 2 N 2 0 1\n", solver.lsd_file(Problem(**nitromethane)))
        nitromethane["others"][2]["charge"] = 0
        self.assertIn("the charges do not add up to zero", solver.problems_of(Problem(**nitromethane)))

    def test_sulfone_takes_its_valence(self):
        dmso2 = Problem(formula="C2H6O2S", carbons=[carbon(43, 3, 3)] * 2,
                        others=[{"element": "S", "hyb": 1, "valence": 6}, {"element": "O", "hyb": 2}, {"element": "O", "hyb": 2}])
        self.assertEqual(solver.problems_of(dmso2), [])
        self.assertIn("MULT 3 S6 1 0", solver.lsd_file(dmso2))

    def test_file_for_the_solver(self):
        text = solver.lsd_file(Problem(**ETHYL_ACETATE, hmbc=[{"carbons": [1], "proton_on": 2}, {"carbons": [4, 1], "proton_on": 3}], cosy=[(4, 2)], long_range_allowed=1))
        for line in ("MULT 2 C 3 2 ; 60.40", "MULT 5 O 2 0", "HSQC 2 2", "HMBC 1 2", "HMBC (1 4) 3", "COSY 2 4", "ELIM 1 0", 'DEFF F1 "ring3"'):
            self.assertIn(line + "\n", text)
        self.assertLess(text.index("HSQC"), text.index("HMBC"))

    def test_text_cannot_reach_the_solver(self):
        for bad in ({"element": "O 2 0\nEXIT"}, {"element": "O", "comment": "x"}):
            with self.assertRaises(ValueError):
                Problem(**{**ETHYL_ACETATE, "others": [bad]})

    def test_copies_in_a_ring_are_neighbours(self):
        ring = [carbon(130.7, 1, 2)] * 2 + [carbon(113.7, 1, 2)] * 2
        problem = {"formula": "C4H4", "carbons": ring}
        self.assertEqual(solver.ring_pairs(Problem(**problem)), [(1, 4), (2, 3)])
        self.assertEqual(solver.ring_pairs(Problem(**problem, ring_neighbours=False)), [])

    def test_rings_are_written_as_bonds(self):
        benzene = {"formula": "C6H6", "carbons": [carbon(128.4, 1, 2)] * 6}
        text = solver.lsd_file(Problem(**benzene, aromatic_rings=[[1, 2, 3, 4, 5, 6]]))
        self.assertEqual(text.count("BOND"), 6)
        self.assertIn("BOND 1 6\n", text)
        self.assertIn("named twice", " ".join(solver.problems_of(Problem(**benzene, aromatic_rings=[[1, 1, 3, 4, 5, 6]]))))

    def test_phenyl_rings_are_guessed(self):
        # benzophenone: ipso, ortho, meta, para, and the ketone
        shifts = [carbon(196.7, 0, 2), *[carbon(137.6, 0, 2)] * 2, *[carbon(132.4, 1, 2)] * 2, *[carbon(130.0, 1, 2)] * 4, *[carbon(128.3, 1, 2)] * 4]
        problem = Problem(formula="C13H10O", carbons=shifts, others=[{"element": "O", "hyb": 2}],
                          hmbc=[{"carbons": [1], "proton_on": 6}, {"carbons": [4], "proton_on": 6}, {"carbons": [7, 10], "proton_on": 4}])
        guesses = solver.phenyl_guesses(problem)
        self.assertEqual([g.aromatic_rings[0] for g in guesses], [[2, 6, 10, 4, 11, 7], [2, 10, 6, 4, 7, 11]])
        self.assertEqual([c.carbons for c in guesses[0].hmbc], [[1], [4, 5]])  # the last would name eight carbons
        self.assertEqual(solver.problems_of(guesses[0]), [])
        self.assertEqual(solver.phenyl_guesses(Problem(**ETHYL_ACETATE)), [])


class RankingTest(unittest.TestCase):
    def molecules(self, text=RESULT, problem=ETHYL_ACETATE):
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "x.sol"
            file.write_text(text)
            return list(solver.solutions(file, Problem(**problem)))

    def test_result_file(self):
        self.assertEqual([Chem.MolToSmiles(m) for m in self.molecules()], ["CCOC(C)=O", "CCC(=O)OC"])

    def test_charges_are_kept(self):
        text = "4 1\n 1  C 4 3 1 1  0   2 1   0 0   0 0   0 0\n 1  N 4 0 3 3  1   3 2   4 1   1 1   0 0\n 1  O 2 0 1 1  0   2 2   0 0   0 0   0 0\n 1  O 1 0 1 1 -1   2 1   0 0   0 0   0 0\n"
        problem = {"formula": "CH3NO2", "carbons": [carbon(62.5, 3, 3)],
                   "others": [{"element": "N", "hyb": 2, "charge": 1}, {"element": "O", "hyb": 2}, {"element": "O", "charge": -1}]}
        self.assertEqual([Chem.MolToSmiles(m) for m in self.molecules(text, problem)], ["C[N+](=O)[O-]"])

    def test_the_fitting_structure_comes_first(self):
        found = solver.ranked(self.molecules(), Problem(**ETHYL_ACETATE), Predictor())
        self.assertEqual([f["smiles"] for f in found], ["CCOC(C)=O", "CCC(=O)OC"])
        self.assertEqual({o["atom"] for o in solver.compared(found[1]["rows"])["off"]}, {2, 3})

    def test_vague_predictions_do_not_win(self):
        self.assertLess(solver.misfit([(2.0, 1.0)]), solver.misfit([(2.0, 20.0)]))

    def test_check_of_a_structure(self):
        found = solver.check("CCOC(C)=O", [171, 60.4, 21, 14.2], Predictor())
        self.assertEqual((found["formula"], found["different_carbons"], len(found["carbons"])), ("C4H8O2", 4, 4))
        self.assertIn("note", solver.check("CCOC(C)=O", [171, 60], Predictor()))
        self.assertIn("problem", solver.check("C1CC", [], Predictor()))


class SpectraTest(unittest.TestCase):
    def test_formula(self):
        self.assertEqual(spectra.formula_of("C8H10O2"), {"C": 8, "H": 10, "O": 2})
        self.assertEqual(spectra.unsaturation({"C": 8, "H": 10, "O": 2}), 4)

    def test_every_maximum_is_a_peak(self):
        # two peaks on a ridge of noise, which are one connected region
        data = np.random.default_rng(1).normal(0, 1, (64, 128))
        data[:, 40] += 30
        data[20, 40], data[50, 40] = 900, 400
        spectrum = SimpleNamespace(data=data, f1_ppm_scale=np.arange(64.0), f2_ppm_scale=np.arange(128.0))
        found = {(p.f1_position, p.f2_position) for p in spectra.peaks_2d(spectrum, 100)}
        self.assertEqual(found, {(20.0, 40.0), (50.0, 40.0)})

    def test_half_of_a_one_bond_doublet(self):
        # at 600 MHz the halves of a methyl at 2.25 ppm lie at 2.36 and 2.14, just where another methyl is
        methyl = spectra.Carbon(1, 13.2, 100, 900)
        methyl.protons = [2.25]

        def peak(f2, snr):
            return spectra.Peak(13.2, f2, snr, snr)

        doublet, lone = [peak(2.357, 500), peak(2.143, 450)], peak(3.9, 300)
        self.assertEqual(spectra.one_bond_halves([methyl], [*doublet, lone], 600), {id(p) for p in doublet})
        self.assertEqual(spectra.one_bond_halves([methyl], [doublet[0], lone], 600), set())


def experiment(folder, program="zgpg30", nucleus="13C"):
    return {f"{folder}/acqus": f"##OWNER= secret\n$$ /data/secret/acqus\n##$PULPROG= <{program}>\n##$NUC1= <{nucleus}>\n", f"{folder}/fid": "x", f"{folder}/pdata/1/1r": "x",
            f"{folder}/pdata/1/procs": "x", f"{folder}/pdata/1/title": "secret name", f"{folder}/pdata/2/1r": "y"}


class UploadTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name) / "samples"
        self.root.mkdir()
        self.samples = upload.Samples(self.root)

    def zip(self, files):
        file = self.root.parent / "x.zip"
        with zipfile.ZipFile(file, "w", zipfile.ZIP_DEFLATED) as archive:
            for name, text in files.items():
                archive.writestr(name, text)
        return file

    def test_only_the_spectra_are_kept_under_new_names(self):
        answer = self.samples.add(self.zip({**experiment("Dr. X/secret/10"), **experiment("Dr. X/secret/2", "zg30", "1H"), "Dr. X/notes.txt": "secret"}))
        self.assertRegex(answer["code"], f"^{upload.CODE}$")
        self.assertEqual((answer["spectra"], answer["missing"]), (["1H", "13C"], ["HSQC", "HMBC"]))
        folder = self.samples.folder(answer["code"])
        self.assertEqual({str(f.relative_to(folder)) for f in folder.rglob("*") if f.is_file()},
                         {"uploaded"} | {f"{n}/{f}" for n in (1, 2) for f in ("acqus", "fid", "pdata/1/1r", "pdata/1/procs")})
        self.assertIn("1H", (folder / "1/acqus").read_text())  # 2 before 10
        self.assertNotIn("secret", (folder / "1/acqus").read_text())

    def test_names_cannot_lead_out_of_the_folder(self):
        self.samples.add(self.zip({**experiment("../../out"), **experiment("/etc/x")}))
        self.assertEqual({f.name for f in self.root.parent.iterdir()}, {"samples", "x.zip"})

    def test_refusals(self):
        bad = self.root.parent / "bad.zip"
        bad.write_bytes(b"no zip")
        with self.assertRaisesRegex(upload.Refused, "cannot be read"):
            self.samples.add(bad)
        with self.assertRaisesRegex(upload.Refused, "No processed Bruker spectra"):
            self.samples.add(self.zip({"a.txt": "x"}))
        with mock.patch.object(upload, "MOST_KEPT", 50), self.assertRaisesRegex(upload.Refused, "too large"):
            self.samples.add(self.zip({**experiment("1"), "1/fid": "0" * 5000}))
        with mock.patch.object(upload, "MOST_EXPERIMENTS", 1), self.assertRaisesRegex(upload.Refused, "one sample at a time"):
            self.samples.add(self.zip({**experiment("1"), **experiment("2")}))
        self.assertEqual(list(self.root.iterdir()), [])

    def test_old_uploads_are_deleted_and_other_samples_stay(self):
        (self.root / "ABC123").mkdir()
        code = self.samples.add(self.zip(experiment("1")))["code"]
        self.samples.clean()
        self.assertTrue(self.samples.folder(code))
        old = time.time() - (upload.DAYS + 1) * 86400
        os.utime(self.root / code / "uploaded", (old, old))
        self.samples.clean()
        self.assertIsNone(self.samples.folder(code))
        self.assertTrue(self.samples.folder("ABC123"))
        self.assertFalse(self.samples.remove("ABC123"))

    def test_page_and_routes(self):
        pytest.importorskip("mcp.server.mcpserver")
        pytest.importorskip("httpx")
        from starlette.testclient import TestClient

        from app.modules.elucidation import server

        client = TestClient(server.build(self.root, Predictor()).streamable_http_app())
        page = client.get("/")
        self.assertEqual(page.status_code, 200)
        self.assertNotIn("{{", page.text)
        body = io.BytesIO(self.zip(experiment("1")).read_bytes())
        self.assertEqual(client.post("/samples", content=body.getvalue()).status_code, 415)
        answer = client.post("/samples", content=body.getvalue(), headers={"content-type": "application/zip"})
        self.assertEqual(answer.status_code, 201)
        with mock.patch.object(upload, "MOST_ZIP", 10):
            self.assertEqual(client.post("/samples", content=body.getvalue(), headers={"content-type": "application/zip"}).status_code, 422)
        self.assertEqual([client.delete(f"/samples/{answer.json()['code']}").status_code for _ in range(2)], [200, 404])


class ServerTest(unittest.TestCase):
    def test_tools(self):
        pytest.importorskip("mcp.server.mcpserver")
        import asyncio

        from app.modules.elucidation import server

        with tempfile.TemporaryDirectory() as folder:
            tools = asyncio.run(server.build(Path(folder), Predictor()).list_tools())
        self.assertEqual({t.name for t in tools}, {"guide", "read_spectra", "solve_structure", "check_structure"})
        for t in tools:  # both directories ask for all three
            self.assertEqual((t.annotations.read_only_hint, t.annotations.destructive_hint, t.annotations.open_world_hint), (True, False, False))


if __name__ == "__main__":
    unittest.main()
