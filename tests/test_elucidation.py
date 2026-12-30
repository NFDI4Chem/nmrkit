"""The elucidation tools, tested on made-up spectra and results, without LSD, AILSA or Java."""
import io
import json
import os
import re
import shutil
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

from app.modules.elucidation import limits, raw, result, solver, spectra, upload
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

    def test_the_cosy_of_a_ring_does_not_bond_other_copies(self):
        ring = [carbon(130.7, 1, 2)] * 2 + [carbon(113.7, 1, 2)] * 2 + [carbon(30.0, 2, 3)] * 2
        text = solver.lsd_file(Problem(formula="C6H8", carbons=ring, cosy=[(1, 3), (5, 6)]))
        self.assertEqual([x for x in text.splitlines() if x.startswith("COSY")], ["COSY 1 4 3 3", "COSY 2 3 3 3", "COSY 5 6"])

    def test_cosy_pairs_that_cannot_be_bonds(self):
        from app.modules.elucidation.spectra import without_far_pairs

        self.assertEqual(without_far_pairs({(2, 5): 1, (2, 6): 9, (5, 6): 8}, set()), ([(2, 6), (5, 6)], [(2, 5)]))
        self.assertEqual(without_far_pairs({(8, 11): 5, (7, 11): 3}, {8, 11}), ([(7, 11)], [(8, 11)]))
        self.assertEqual(without_far_pairs({(1, 2): 1, (2, 3): 1, (3, 4): 1, (1, 4): 1}, set())[1], [])

    def test_carbons_that_all_couple_are_named(self):
        from app.modules.elucidation.spectra import triangles, without_far_pairs

        for strength, methyls, named in (
                ({(1, 2): 5, (1, 3): 5, (2, 3): 1}, {2, 3}, []),  # isopropyl: the pair of the methyl groups must not come back
                ({(1, 2): 3, (2, 3): 5, (1, 3): 4, (2, 4): 6, (3, 4): 7}, set(), [[1, 2, 3], [2, 3, 4]])):  # two that share a side
            kept, far = without_far_pairs(strength, methyls)
            self.assertEqual(triangles([*kept, *far], methyls), named)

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


SPECTRUM = "x" * 4 * spectra.LEAST_POINTS


def experiment(folder, program="zgpg30", nucleus="13C"):
    return {f"{folder}/acqus": f"##OWNER= secret\n$$ /data/secret/acqus\n##$PULPROG= <{program}>\n##$NUC1= <{nucleus}>\n", f"{folder}/fid": "x", f"{folder}/pdata/1/1r": SPECTRUM,
            f"{folder}/pdata/1/procs": "x", f"{folder}/pdata/1/title": "secret name", f"{folder}/pdata/2/1r": SPECTRUM}


class CosyTest(unittest.TestCase):
    def test_a_singlet_has_no_coupled_neighbour(self):
        ppm = np.linspace(10, 0, 2**17)
        signals = {2.26: (0,), 1.25: (-7, 0, 7), 1.10: (-3.5, 3.5), 6.2: (-1, 0, 1), 4.0: (0, 3, 6, 9)}  # Hz from the centre
        data = sum(1 / (1 + ((ppm - at) * 500 - away) ** 2 / 0.3) for at, lines in signals.items() for away in lines)
        self.assertEqual(spectra.singlets([*signals, 8.0], ppm, data, 500.0), {2.26, 6.2})


class DeptTest(unittest.TestCase):
    def test_what_is_left_of_ch3_in_a_dept90_is_no_ch(self):
        def peak(ppm, height):
            return SimpleNamespace(position=ppm, intensity=height, snr=100)

        carbons = [spectra.Carbon(n, ppm, 100, 100, dept135="+") for n, ppm in enumerate((124.6, 29.5, 21.0, 19.4), 1)]
        with mock.patch.object(spectra, "lines_of", return_value=[peak(124.6, 280), peak(29.5, 300), peak(21.0, -39), peak(19.4, 45)]):
            spectra.add_dept(carbons, Path(), "dept90", [])
        self.assertEqual([c.hydrogens({"dept135", "dept90"}) for c in carbons], ["CH", "CH", "CH3", "CH3"])


class RawTest(unittest.TestCase):
    ENDS = (-10.0, 210.0)
    MHZ = 100.0

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def spectrum(self, lines, points=2**15, turn=0.0, slope=0.0):
        """Lines at (ppm, height) with a phase error in degrees, as nmr-cli gives them: upwards in ppm."""
        ppm = np.linspace(*self.ENDS, points)
        signal = sum(h / (1 + 1j * (ppm - at) / 0.01) for at, h in lines)
        return signal * np.exp(1j * np.radians(turn + slope * np.linspace(0, 1, points))) + np.random.default_rng(1).normal(0, 1e-3, points)

    def measured(self, number, program, signal, solvent="CDCl3", phase=None):
        """An experiment with raw data only, and what nmr-cli makes of it."""
        folder = self.root / str(number)
        folder.mkdir()
        width = self.ENDS[1] - self.ENDS[0]
        (folder / "acqus").write_text(f"##$PULPROG= <{program}>\n##$NUC1= <13C>\n##$SOLVENT= <{solvent}>\n##$SFO1= {self.MHZ * (1 + 100e-6)}\n##$SW_h= {width * self.MHZ}\n")

        def made(work):
            work.mkdir()
            signal.real.astype("<f8").tofile(work / "1.re")
            signal.imag.astype("<f8").tofile(work / "1.im")
            (work / "1.json").write_text(json.dumps({"shape": [len(signal)], "x": self.ENDS, "parts": ["re", "im"], "nucleus": "13C", "phase": phase or {"ph0": 0, "ph1": 0}}))
        return folder, made

    def process(self, *measured):
        made = {folder.name: made for folder, made in measured}

        def transform(cli, folders, work):
            for n, folder in enumerate(folders):
                made[folder.name](work / str(n))
        with mock.patch.object(raw, "program", return_value="nmr-cli"), mock.patch.object(raw, "transform", transform):
            raw.process(self.root)

    def heights(self, folder, *ppm):
        """Reads what was written as TopSpin's files are read."""
        text = (folder / "pdata/1/procs").read_text()
        states = {name: float(value) for name, value in re.findall(r"##\$(\w+)= (\S+)", text)}
        data = np.fromfile(folder / "pdata/1/1r", "<i4") * 2.0**states["NC_proc"]
        scale = states["OFFSET"] - np.arange(len(data)) * states["SW_p"] / states["SF"] / len(data)
        return [data[(near := np.abs(scale - p) < 0.1)][np.abs(data[near]).argmax()] for p in ppm]

    def test_ch2_points_down_in_a_dept(self):
        lines = [(128.0, 1.0), (60.0, -0.8), (30.0, -1.0), (14.0, 0.7)]
        dept = self.measured(1, "dept135", self.spectrum(lines, turn=200, slope=70))
        self.process(dept)
        for height, (_, right) in zip(self.heights(dept[0], *(p for p, _ in lines)), lines):
            self.assertGreater(height / right, 0.5)

    def test_the_carbon_spectrum_says_which_way_is_up(self):
        lines = [(60.0, -0.8), (45.0, -1.0), (30.0, -1.0), (14.0, 0.7)]
        carbon = self.measured(1, "zgpg30", self.spectrum([(p, abs(h)) for p, h in lines]), phase={"ph0": 40, "ph1": 100})
        dept = self.measured(2, "dept135", self.spectrum(lines), phase={"ph0": 40, "ph1": 100})
        self.process(carbon, dept)
        for height, (_, right) in zip(self.heights(dept[0], *(p for p, _ in lines)), lines):
            self.assertGreater(height / right, 0.5)

    def test_the_solvent_sets_the_scale(self):
        off = 0.4
        lines = [(77.16 + off + k * 0.32, 0.5) for k in (-1, 0, 1)] + [(40.0 + off, 1.0)]
        carbon = self.measured(1, "zgpg30", self.spectrum(lines))
        dept = self.measured(2, "dept135", self.spectrum([(40.0 + off, 1.0)]))
        self.process(carbon, dept)
        zero = [float(re.search(r"\$SF= (\S+)", (f / "pdata/1/procs").read_text())[1]) for f, _ in (carbon, dept)]
        self.assertAlmostEqual((zero[0] / self.MHZ - 1) * 1e6, off, delta=0.06)
        self.assertEqual(*zero)

    def test_what_fails_stays_raw_and_is_tried_once(self):
        folder, made = self.measured(1, "zgpg30", self.spectrum([(40.0, 1.0)]) * np.nan)
        self.process((folder, made))
        self.assertEqual(spectra.experiments(self.root), {})
        with mock.patch.object(raw, "transform", side_effect=AssertionError):
            raw.process(self.root)

    def test_a_sample_can_be_deleted_while_it_is_processed(self):
        (self.root / "samples").mkdir()
        samples = upload.Samples(self.root / "samples")
        sample = self.root / "samples/abcdefghjkmn"
        sample.mkdir()
        (sample / "uploaded").touch()
        folder, made = self.measured("samples/abcdefghjkmn/1", "zgpg30", self.spectrum([(40.0, 1.0)]))

        def transform(cli, folders, work):
            made(work / "0")
            self.assertTrue(samples.remove(sample.name))
        with mock.patch.object(raw, "program", return_value="nmr-cli"), mock.patch.object(raw, "transform", transform), self.assertNoLogs(raw.__name__):
            raw.process(sample)
        self.assertEqual(list(samples.root.iterdir()), [])

    def test_a_failure_does_not_stop_the_reading(self):
        self.measured(1, "zgpg30", self.spectrum([(40.0, 1.0)]))
        with mock.patch.object(raw, "program", return_value="nmr-cli"), mock.patch.object(raw, "transform", side_effect=OSError), self.assertLogs(raw.__name__):
            raw.process(self.root)

    def test_an_apt_stays_raw(self):
        self.process(self.measured(1, "jmod", self.spectrum([(40.0, 1.0)])))
        self.assertEqual(spectra.experiments(self.root), {})

    def test_without_nmr_cli_nothing_happens(self):
        self.measured(1, "zgpg30", self.spectrum([(40.0, 1.0)]))
        with mock.patch.object(raw, "program", return_value=None):
            raw.process(self.root)
        self.assertEqual([f.name for f in self.root.iterdir()], ["1"])

    def test_the_answer_without_a_carbon_spectrum(self):
        self.measured(1, "zgpg30", self.spectrum([(40.0, 1.0)]))
        with mock.patch.dict("sys.modules", {"ailsa": None}):
            answer = spectra.read(self.root, "C8H10O2")
        self.assertIn("13C", answer["problem"])
        self.assertEqual((answer["processed"], answer["not_processed"]), ([], ["13c"]))


class UploadTest(unittest.TestCase):
    def setUp(self):
        absent = mock.patch.object(raw, "program", return_value=None)  # the made-up files are no spectra
        absent.start()
        self.addCleanup(absent.stop)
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

    def test_processed_spectra_are_read_without_raw_data(self):
        pytest.importorskip("ailsa")
        from app.modules.elucidation.reader import BrukerReader

        folder = self.root / "1"
        (folder / "pdata" / "1").mkdir(parents=True)
        (folder / "acqus").write_text("##$BF1= 100.0\n##$NUC1= <13C>\n##$O1= 10000\n##$SFO1= 100.01\n##$SW_h= 24000\n##$TD= 65536\n##END=\n")
        (folder / "pdata" / "1" / "procs").write_text("##$BYTORDP= 0\n##$DTYPP= 0\n##$NC_proc= 0\n##$OFFSET= 220\n##$SF= 100.0\n##$SI= 8192\n##$SW_p= 24000\n##END=\n")
        np.arange(8192, dtype="<i4").tofile(folder / "pdata" / "1" / "1r")
        spectrum = BrukerReader.read_1d(folder)
        self.assertEqual((spectrum.nucleus, len(spectrum.data), round(spectrum.ppm_scale[0])), ("13C", 8192, 220))

    def test_says_what_is_not_processed(self):
        def raw(folder, program):  # as TopSpin leaves it: a profile in 700, in 2D experiments maybe a projection
            files = {**experiment(folder, program, "1H"), f"{folder}/acqu2s": "x", f"{folder}/pdata/700/1r": "x" * 2048}
            return files

        answer = self.samples.add(self.zip({**experiment("1"), **raw("2", "hsqcedetgp"), **raw("3", "hmbcgp"), "3/pdata/2/2rr": "x"}))
        self.assertEqual((answer["spectra"], answer["unprocessed"], answer["missing"]), (["13C", "HMBC"], ["HSQC"], ["1H"]))
        folder = self.samples.folder(answer["code"])
        self.assertTrue((folder / "3/pdata/1/2rr").exists())
        profile = {**experiment("1"), "1/pdata/1/1r": "x" * 2048}
        del profile["1/pdata/2/1r"]
        with self.assertRaisesRegex(upload.Refused, "could not be processed: 13C"):
            self.samples.add(self.zip(profile))

    def test_a_list_of_sampled_points_is_kept(self):
        kept = upload.wanted({"1/acqus": 1, "1/acqu2s": 1, "1/ser": 1, "1/nuslist": 1, "1/pdata/3/proc2s": 1, "1/pdata/3/1r": 9, "1/pdata/5/procs": 1})
        self.assertEqual(set(kept.values()), {"1/acqus", "1/acqu2s", "1/ser", "1/nuslist", "1/pdata/1/proc2s"})

    def test_a_stopped_upload_leaves_nothing(self):
        (self.root / ".upload-x").mkdir()
        (self.root / ".upload-x/sample.zip").write_text("titles")
        upload.Samples(self.root)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_names_cannot_lead_out_of_the_folder(self):
        self.samples.add(self.zip({**experiment("../../out"), **experiment("/etc/x")}))
        self.assertEqual({f.name for f in self.root.parent.iterdir()}, {"samples", "x.zip"})

    def test_refusals(self):
        bad = self.root.parent / "bad.zip"
        bad.write_bytes(b"no zip")
        with self.assertRaisesRegex(upload.Refused, "cannot be read"):
            self.samples.add(bad)
        with self.assertRaisesRegex(upload.Refused, "No Bruker spectra"):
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
        self.assertIn("Privacy Notice", client.get("/privacy").text)
        with mock.patch.object(upload, "MOST_ZIP", 10):
            self.assertEqual(client.post("/samples", content=body.getvalue(), headers={"content-type": "application/zip"}).status_code, 422)
        self.assertEqual([client.delete(f"/samples/{answer.json()['code']}").status_code for _ in range(2)], [200, 404])
        with mock.patch.dict(limits.MOST, {"upload": limits.Most(2, 2, 9)}):
            full = client.post("/samples", content=body.getvalue(), headers={"content-type": "application/zip"})
        self.assertEqual((full.status_code, "retry-after" in full.headers), (429, True))
        for path in ("/samples", f"/samples/{answer.json()['code']}"):  # the box in the chat asks first, from an address we can't know
            asked = client.options(path, headers={"origin": "https://a.claudemcpcontent.com", "access-control-request-method": "POST"})
            self.assertEqual((asked.status_code, asked.headers["access-control-allow-origin"]), (204, "*"))
        for given in (answer, full):  # the box also has to read what went wrong
            self.assertEqual(given.headers["access-control-allow-origin"], "*")
        self.assertNotIn("access-control-allow-origin", page.headers)


class LimitsTest(unittest.TestCase):
    def setUp(self):
        self.time = 86400.0 * 100 + 3600 * 20
        self.limits = limits.Limits(now=lambda: self.time)
        patch = mock.patch.dict(limits.MOST, {"solve": limits.Most(2, 1, 4)})
        patch.start()
        self.addCleanup(patch.stop)

    def test_each_sample_has_its_own_share_until_midnight(self):
        self.limits.take("solve", "a")
        self.limits.take("solve", "a")
        with self.assertRaisesRegex(limits.Reached, "for this sample. Try again in about 4 hours"):
            self.limits.take("solve", "a")
        self.limits.take("solve")
        with self.assertRaisesRegex(limits.Reached, "without a sample code"):
            self.limits.take("solve")
        self.limits.take("solve", "b")
        with self.assertRaisesRegex(limits.Reached, "The server"):
            self.limits.take("solve", "c")
        self.time += 4 * 3600
        self.limits.take("solve", "a")

    def test_calls_that_did_not_run_do_not_count(self):
        for _ in range(5):
            self.limits.take("solve", "a")
            self.limits.give_back("solve", "a")
        self.limits.give_back("solve", "a")
        self.assertFalse(any(self.limits.counts.values()))

    def test_one_calculation_at_a_time_for_a_sample(self):
        with self.limits.alone("a") as first, self.limits.alone("a") as second, self.limits.alone("b") as other:
            self.assertEqual((first, second, other), (True, False, True))
            with self.limits.alone("a") as third:
                self.assertFalse(third)
        with self.limits.alone("a") as later:
            self.assertTrue(later)

    def test_many_people_can_use_an_example(self):
        with self.limits.alone(limits.EXAMPLE) as first, self.limits.alone(limits.EXAMPLE) as second:
            self.assertTrue(first and second)
        with mock.patch.dict(limits.MOST, {"solve": limits.Most(1, 1, 6)}):
            for _ in range(3):
                self.limits.take("solve", limits.EXAMPLE)
            with self.assertRaisesRegex(limits.Reached, "limit of 3 calculations"):
                self.limits.take("solve", limits.EXAMPLE)
            self.limits.take("solve", "a")

    def test_addresses_are_not_kept(self):
        name = self.limits.visitor("192.0.2.7")
        self.assertNotIn("192.0.2.7", str(vars(self.limits)) + name)
        self.assertEqual(name, self.limits.visitor("::ffff:192.0.2.7"))
        self.assertNotEqual(name, self.limits.visitor("192.0.2.8"))
        self.assertEqual(self.limits.visitor("2001:db8::1"), self.limits.visitor("2001:db8::ffff"))
        self.assertNotEqual(self.limits.visitor("2001:db8::1"), self.limits.visitor("2001:db8:0:1::1"))
        self.time += 86400
        self.assertNotEqual(name, self.limits.visitor("192.0.2.7"))

    def test_only_our_proxy_says_who_the_visitor_is(self):
        request = mock.Mock(headers={"x-forwarded-for": "1.1.1.1, 192.0.2.7"})
        request.client.host = "10.0.0.1"
        self.assertEqual(limits.address(request, "10.0.0.1"), "192.0.2.7")
        self.assertEqual(limits.address(request, ""), "10.0.0.1")
        self.assertEqual(limits.address(request, "10.0.0.2"), "10.0.0.1")


class ProxyTest(unittest.TestCase):
    def test_answers_only_the_proxy_and_this_computer(self):
        import asyncio

        pytest.importorskip("mcp.server.mcpserver")
        from app.modules.elucidation import server

        async def inner(scope, receive, send):
            seen.append(scope["client"][0])

        async def send(message):
            pass

        seen = []
        for host in ("10.0.0.1", "127.0.0.1", "192.0.2.7"):
            asyncio.run(server.only_from("10.0.0.1", inner)({"type": "http", "client": (host, 1)}, None, send))
        self.assertEqual(seen, ["10.0.0.1", "127.0.0.1"])


class NoticeTest(unittest.TestCase):
    def test_shows_what_the_operator_states(self):
        self.assertIn("[to be stated", upload.notice({"operator": "A"}))
        self.assertNotRegex(upload.notice({k: "<A & B>" for k in upload.TO_STATE}), r"to be stated|{{|<A")
        with self.assertRaises(ValueError):
            upload.notice({"opperator": "A"})


class ServerTest(unittest.TestCase):
    def test_a_sample_has_a_daily_limit(self):
        pytest.importorskip("mcp.server.mcpserver")
        import asyncio

        from app.modules.elucidation import server

        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(limits.MOST, {"check": limits.Most(1, 1, 9)}):
            for code in ("ABC123", "EXAMPLE1"):
                (Path(folder) / code).mkdir()
            (Path(folder) / "ABC123" / "uploaded").touch()
            built = server.build(Path(folder), Predictor())

            def limited(**given):
                return "limit reached" in str(asyncio.run(built.call_tool("check_structure", {"smiles": "CCO", **given})))

            self.assertEqual([limited(), limited(), limited(sample="NOTTHERE"), limited(sample="ABC123"), limited(sample="ABC123")], [False, True, True, False, True])
            self.assertEqual([limited(sample="EXAMPLE1") for _ in range(3)], [False] * 3)

    def test_tools(self):
        pytest.importorskip("mcp.server.mcpserver")
        import asyncio

        from app.modules.elucidation import server

        with tempfile.TemporaryDirectory() as folder:
            tools = asyncio.run(server.build(Path(folder), Predictor()).list_tools())
        self.assertEqual({t.name for t in tools}, {"guide", "read_spectra", "solve_structure", "check_structure"})
        for t in tools:  # both directories ask for all three
            for name, given in t.input_schema["properties"].items():  # Claude's directory refuses parameters without a type or description
                self.assertTrue(given.get("type") and given.get("description"), (t.name, name))
            self.assertEqual((t.annotations.read_only_hint, t.annotations.destructive_hint, t.annotations.open_world_hint), (True, False, False))

    def test_icon(self):
        pytest.importorskip("mcp.server.mcpserver")
        pytest.importorskip("httpx")
        from starlette.testclient import TestClient

        from app.modules.elucidation import server

        with tempfile.TemporaryDirectory() as folder:
            built = server.build(Path(folder), Predictor())
            self.assertTrue(built.icons[0].src.startswith("data:image/png;base64,"))
            client = TestClient(built.streamable_http_app())
            for address in ("/icon.png", "/favicon.ico"):
                self.assertEqual(client.get(address).content[:4], b"\x89PNG")

    def test_a_zip_file_attached_to_the_chat(self):
        pytest.importorskip("mcp.server.extension")
        pytest.importorskip("httpx")
        from mcp.server.transport_security import TransportSecuritySettings
        from starlette.testclient import TestClient

        from app.modules.elucidation import attached, server

        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root)
        packed = io.BytesIO()
        with zipfile.ZipFile(packed, "w") as archive:
            for name, content in experiment("1").items():
                archive.writestr(name, content)
        body = packed.getvalue()
        file = {"id": "file-1", "name": "a.zip", "mimeType": "application/zip", "size": len(body)}
        app = server.build(root, Predictor(), address="http://127.0.0.1/", files=True).streamable_http_app(
            stateless_http=True, json_response=True, transport_security=TransportSecuritySettings(allowed_hosts=["127.0.0.1"]))

        def ask(method, can_send=True, **params):
            able = {"extensions": {attached.NAME: {"upload": {}}}} if can_send else {}
            meta = {"io.modelcontextprotocol/protocolVersion": "2026-07-28", "io.modelcontextprotocol/clientInfo": {"name": "t", "version": "1"},
                    "io.modelcontextprotocol/clientCapabilities": able}
            headers = {"accept": "application/json, text/event-stream", "mcp-protocol-version": "2026-07-28", "mcp-method": method}
            if "name" in params:
                headers["mcp-name"] = params["name"]
            return client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": method, "params": {**params, "_meta": meta}}, headers=headers).json()

        def add(**more):
            return ask("tools/call", name="add_sample", arguments={"file": {**file, **more.pop("file", {})}}, **more)

        def first(**more):
            result = add(**more)["result"]
            target = result["_meta"][attached.NAME]["uploads"][0]
            return result["requestState"], target["url"].removeprefix("http://127.0.0.1"), target

        with TestClient(app, base_url="http://127.0.0.1") as client:
            self.assertEqual(ask("server/discover")["result"]["capabilities"]["extensions"][attached.NAME], {"upload": {}})
            tool = {t["name"]: t for t in ask("tools/list")["result"]["tools"]}["add_sample"]
            self.assertIn("x-mcp-file", tool["inputSchema"]["properties"]["file"])
            self.assertEqual((tool["annotations"]["readOnlyHint"], tool["annotations"]["destructiveHint"]), (False, True))
            self.assertEqual(add(can_send=False)["error"]["code"], -32021)
            self.assertTrue(add(file={"size": upload.MOST_ZIP + 1})["result"]["isError"])

            state, path, target = first()
            self.assertEqual(target["credentials"], "omit")
            self.assertEqual([client.put(path, content=body).status_code for _ in range(2)], [200, 404])  # one file, once
            self.assertEqual(add(requestState=state, file={"name": "b.zip"})["error"]["code"], -32602)
            stored = json.loads(add(requestState=state)["result"]["content"][0]["text"])
            self.assertTrue((root / stored["code"] / "uploaded").exists())
            self.assertEqual(add(requestState=state)["error"]["code"], -32602)  # used
            self.assertEqual(add(requestState="made up")["error"]["code"], -32602)

            state, path, _ = first()
            self.assertTrue(add(requestState=state)["result"]["isError"])  # nothing arrived
            state, path, _ = first()
            self.assertEqual(client.put(path, content=body + b"x").status_code, 400)
            self.assertTrue(add(requestState=state)["result"]["isError"])
            wrong = {"digest": {"algorithm": "sha-256", "value": "x"}}
            state, path, _ = first(file=wrong)
            client.put(path, content=body)
            self.assertTrue(add(requestState=state, file=wrong)["result"]["isError"])
            self.assertEqual(client.put("/attached/unknown", content=body).status_code, 404)
        self.assertEqual([f.name for f in root.iterdir()], [stored["code"]])  # nothing else is left

    def test_box_in_the_chat(self):
        pytest.importorskip("mcp.server.apps")
        import asyncio

        from app.modules.elucidation import server

        with tempfile.TemporaryDirectory() as folder:
            built = server.build(Path(folder), Predictor(), address="https://example.org/")
            tool = {t.name: t for t in asyncio.run(built.list_tools())}["upload_spectra"]
            box = list(asyncio.run(built.read_resource(tool.meta["ui"]["resourceUri"])))[0]
            answer = asyncio.run(built.call_tool("upload_spectra", {}))
        for meta in (tool.meta, answer.meta):
            self.assertEqual(meta["ui"]["resourceUri"], meta["ui/resourceUri"])
        self.assertTrue(tool.annotations.read_only_hint)
        self.assertEqual(server.Boxes().settings(), {"mimeTypes": ["text/html;profile=mcp-app"]})
        self.assertEqual(box.mime_type, "text/html;profile=mcp-app")
        self.assertEqual(box.meta["ui"]["csp"], {"connectDomains": ["https://example.org"]})
        self.assertIn('"https://example.org/samples"', box.content)
        self.assertNotIn("{{", box.content)
        self.assertNotIn("<form", box.content)  # frames of apps may not send forms

    def test_the_view_of_a_result_in_the_chat(self):
        pytest.importorskip("mcp.server.apps")
        import asyncio

        from app.modules.elucidation import server

        with tempfile.TemporaryDirectory() as folder:
            sample = Path(folder) / "abcdefghjkmn"
            sample.mkdir()
            (sample / "uploaded").touch()
            for frames in (False, True):
                built = server.build(Path(folder), Predictor(), address="https://example.org/", frames=frames)
                tool = {t.name: t for t in asyncio.run(built.list_tools())}["show_result"]
                box = list(asyncio.run(built.read_resource(tool.meta["ui"]["resourceUri"])))[0]
                csp = {"connectDomains": ["https://example.org"], "resourceDomains": [upload.DRAWINGS]} | ({"frameDomains": [upload.NMRIUM]} if frames else {})
                self.assertEqual(box.meta["ui"]["csp"], csp)
            self.assertNotIn("{{", box.content)
            empty = asyncio.run(built.call_tool("show_result", {"sample": sample.name}))
            self.assertTrue(empty.is_error)
            with mock.patch.object(solver, "generated", return_value=("solved", 2, two_structures())):
                asyncio.run(built.call_tool("solve_structure", {"sample": sample.name, "problem": ETHYL_ACETATE | {"hmbc": [{"carbons": [1], "proton_on": 2}]}}))
            shown = asyncio.run(built.call_tool("show_result", {"sample": sample.name, "remarks": ["fits"]}))
            other = asyncio.run(built.call_tool("show_result", {"sample": sample.name, "smiles": "CCC(=O)OC"}))
            with mock.patch.object(result, "view", side_effect=FileNotFoundError):
                self.assertTrue(asyncio.run(built.call_tool("show_result", {"sample": sample.name})).is_error)
            wrong = asyncio.run(built.call_tool("show_result", {"sample": sample.name, "smiles": "C(("}))
        self.assertIn("https://example.org/view#abcdefghjkmn", shown.content[0].text)
        self.assertEqual((shown.meta["result"]["structures"][0]["smiles"], shown.meta["result"]["remarks"]), ("CCOC(C)=O", ["fits"]))
        self.assertEqual([s["smiles"] for s in other.meta["result"]["structures"] if s.get("proposed")], ["CCC(=O)OC"])
        self.assertTrue(wrong.is_error)


def two_structures():
    with tempfile.TemporaryDirectory() as folder:
        file = Path(folder) / "x.sol"
        file.write_text(RESULT)
        return list(solver.solutions(file, Problem.model_validate(ETHYL_ACETATE)))


class ResultTest(unittest.TestCase):
    def setUp(self):
        self.folder = Path(tempfile.mkdtemp()) / "abcdefghjkmn"
        self.folder.mkdir()
        self.addCleanup(shutil.rmtree, self.folder.parent)

    def solve(self, hmbc):
        problem, details = Problem.model_validate(ETHYL_ACETATE | {"hmbc": hmbc}), []
        with mock.patch.object(solver, "generated", return_value=("solved", 2, two_structures())):
            answer = solver.solve(problem, Predictor(), details=details)
        result.note(self.folder, "solve", time.time(), **result.solved(problem, answer, details))

    def test_only_uploads_keep_their_calls(self):
        self.solve([])
        self.assertEqual(result.steps_of(self.folder), [])
        (self.folder / "uploaded").touch()
        with mock.patch.object(result, "MOST_STEPS", 2):
            for _ in range(3):
                self.solve([])
        self.assertEqual(len(result.steps_of(self.folder)), 2)
        shutil.rmtree(self.folder)  # deleted during a calculation
        self.solve([])
        self.assertFalse(self.folder.exists())

    def test_atoms_shifts_and_bonds_belong_together(self):
        (self.folder / "uploaded").touch()
        read = {"formula": "C4H8O2", "carbons": [{"n": 1, "ppm": 171.0, "type": "C"}, {"n": 2, "ppm": 60.4, "type": "CH2", "protons": [4.1]},
                                                 {"n": 3, "ppm": 21.0, "type": "CH3", "protons": [2.0]}, {"n": 4, "ppm": 14.2, "type": "CH3", "protons": [1.3]}],
                "hmbc": [{"proton_on": 2, "peaks": [{"to": [1], "height": 100}]}, {"proton_on": 3, "peaks": [{"to": [1], "height": 80}, {"to": [2], "height": 4}]}], "cosy": [[2, 4]]}
        result.note(self.folder, "read", time.time(), **read)
        self.solve([{"carbons": [1], "proton_on": 2}])
        shown = result.view(self.folder, 7)
        first = shown["structures"][0]
        self.assertTrue(first["proposed"])
        self.assertEqual(first["smiles"], "CCOC(C)=O")
        self.assertEqual(first["numbers"], [4, 2, 6, 1, 3, 5])
        links = [(c["type"], c["from"], c["to"], c["used"], c.get("height"), bonds) for c, bonds in zip(shown["correlations"], first["bonds"])]
        self.assertEqual(links, [("HMBC", [2], [1], True, 100, 3), ("HMBC", [3], [1], False, 80, 2), ("HMBC", [3], [2], False, 4, 4), ("COSY", [2], [4], False, None, 3)])
        self.assertEqual((shown["weight"], shown["steps"][1]["hmbc"], shown["steps"][1]["last"]), (88.11, 1, True))

    def test_equal_carbons_of_a_structure_that_was_not_generated(self):
        carbons = [{"n": 1, "ppm": 171.0}, {"n": 2, "ppm": 18.5}, {"n": 3, "ppm": 18.5}, {"n": 4, "ppm": 18.5}, {"n": 5, "ppm": 60.0}]
        placed = result.placed("CC(C)(C)OC=O", carbons, Predictor())
        self.assertEqual(sorted(placed["numbers"][:1] + placed["numbers"][2:4]), [2, 3, 4])
        self.assertIsNone(result.placed("no", carbons, Predictor()))
        apart = {"smiles": "C.CO", "numbers": [1, 2, 3]}
        self.assertEqual(result._bonds(apart, [{"type": "HMBC", "from": [1], "to": [2]}, {"type": "HMBC", "from": [3], "to": [2]}]), [None, 2])

    def test_routes(self):
        pytest.importorskip("mcp.server.mcpserver")
        pytest.importorskip("httpx")
        from starlette.testclient import TestClient

        from app.modules.elucidation import server

        (self.folder / "uploaded").touch()
        self.solve([])
        inside = self.folder / "1" / "pdata" / "1"
        inside.mkdir(parents=True)
        (self.folder / "1" / "acqus").write_text(experiment("1")["1/acqus"])
        (self.folder / "1" / "fid").write_bytes(b"x")
        (inside / "1r").write_bytes(bytes(4 * spectra.LEAST_POINTS))
        client = TestClient(server.build(self.folder.parent, Predictor()).streamable_http_app())
        page = client.get("/view")
        self.assertNotIn("{{", page.text)
        self.assertIn(f"frame-src {upload.NMRIUM}", page.headers["content-security-policy"])
        shown = client.get("/samples/abcdefghjkmn/result")
        self.assertEqual((shown.json()["spectra"], shown.headers["access-control-allow-origin"]), (["13c"], "*"))
        with zipfile.ZipFile(io.BytesIO(client.get("/samples/abcdefghjkmn/13c.zip").content)) as archive:
            self.assertEqual(sorted(archive.namelist()), ["abcdefghjkmn/1_13c/acqus", "abcdefghjkmn/1_13c/pdata/1/1r"])
        with mock.patch.object(upload, "MOST_LEAVING", 0):
            self.assertEqual(client.get("/samples/abcdefghjkmn/spectra.zip").status_code, 503)
        self.assertEqual(client.get("/samples/abcdefghjkmn/hsqc.zip").status_code, 200)  # nothing is left counted
        for wrong in ("/samples/abcdefghjkmn/steps.jsonl", "/samples/abcdefghjkmn/hsqc", "/samples/unknown/result", "/samples/..%2Fabcdefghjkmn/result"):
            self.assertEqual(client.get(wrong).status_code, 404, wrong)


if __name__ == "__main__":
    unittest.main()
