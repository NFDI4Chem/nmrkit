"""Which HMBC peaks are real: labels from made-up spectra of 2-butanone, and descriptions that know no structure."""
import unittest

import pytest

pytest.importorskip("rdkit")
pytest.importorskip("numpy")
pytest.importorskip("scipy")

import numpy as np
from rdkit import Chem

from app.modules.hmbc import collect, labels, learn, peaks, pick
from app.modules.hose.csp5 import Expected
from app.modules.hose.structures import number

SHIFTS = [(0, "13C", 7.9), (1, "13C", 36.9), (2, "13C", 209.0), (3, "13C", 29.4)]  # CCC(C)=O


def spectrum(nucleus, *shifts, marked=()):
    return {"nucleus": nucleus, "solvent": "CDCl3", "experiment": "1d", "pulse_sequence": "zg", "frequency": 400.0 if nucleus == "1H" else 100.0,
            "name": "1", "peaks": list(shifts), "intensities": [1.0] * len(shifts), "marked": list(marked), "added": 0.0}


def correlation(experiment, *points, program=""):
    return {"name": experiment, "experiment": experiment, "pulse_sequence": program or experiment, "doubtful_axis": False, "peaks": [list(p) for p in points]}


HSQC = correlation("hsqc", (1.05, 7.9, 5.0), (2.45, 36.9, 5.0), (2.14, 29.4, 5.0))
SPECTRA = [spectrum("1H", 2.45, 2.14, 1.05), spectrum("13C", 209.0, 77.1, 36.9, 29.4, 7.9, marked=[77.1])]
HMBC = [(1.05, 36.9, 9.0), (1.05, 209.0, 8.0), (2.14, 209.0, 9.0), (2.14, 7.9, 1.0), (2.14, 120.0, 1.0), (1.225, 7.9, 2.0), (0.875, 7.9, 2.0)]


class Labels(unittest.TestCase):
    def setUp(self):
        self.structure, _ = number(Chem.MolFromSmiles("CCC(C)=O"))
        self.assertEqual(self.structure.smiles, "CCC(C)=O")

    def label(self, shifts, expected=None, spectra=SPECTRA, points=HMBC):
        atoms = labels.place(self.structure, shifts, expected or {"1H": {}, "13C": {}}, spectra, [HSQC])
        return labels.label(np.array(points), self.structure, atoms)

    def test_bonds_decide(self):
        found, kinds, single = self.label(SHIFTS)
        self.assertEqual(found.tolist(), [1, 1, 1, 0, 0, 0, 0])
        self.assertEqual(kinds.tolist(), ["", "", "", labels.FOUR, labels.NOTHING, labels.NOTHING, labels.NOTHING])
        self.assertEqual(single.tolist(), [True] * 4 + [False] * 3)

    def test_an_atom_without_a_shift_leaves_it_open(self):
        found, *_ = self.label(SHIFTS[:1] + SHIFTS[2:], {"1H": {1: Expected(2.4, 0.05)}, "13C": {1: Expected(8.5, 1.0)}})
        self.assertEqual(found[3], labels.UNKNOWN)  # the CH2 is 3 bonds from the hydrogens at 2.14, and may be at 7.9 as well

    def test_a_signal_of_no_atom_leaves_it_open(self):
        impurity = [SPECTRA[0], spectrum("13C", 209.0, 120.0, 77.1, 36.9, 29.4, 7.9, marked=[77.1])]
        self.assertEqual(self.label(SHIFTS, spectra=impurity)[0][4], labels.UNKNOWN)
        self.assertEqual(self.label(SHIFTS, points=[(2.14, 77.1, 1.0)])[0][0], labels.FALSE)  # the solvent is no such signal

    def test_equivalent_atoms_count_with_all_distances(self):
        ring, _ = number(Chem.MolFromSmiles("Cc1ccccc1"))
        bits = labels.distances(ring) << 1
        ortho = next(a.GetIdx() for a in ring.mol.GetAtoms() if ring.groups.count(ring.groups[a.GetIdx()]) == 2)
        self.assertTrue(bits[ortho, ortho] & 2 and bits[ortho, ortho] & 8)  # its own hydrogen, and that of its twin 3 bonds away

    def test_which_expected_pairs_show(self):
        atoms = labels.place(self.structure, SHIFTS, {"1H": {}, "13C": {}}, SPECTRA, [HSQC])
        pairs = {(h, c): seen for h, c, seen in labels.shown(np.array(HMBC), self.structure, atoms)}
        self.assertTrue(pairs[0, 1] and pairs[0, 2] and pairs[3, 2])
        self.assertFalse(pairs[1, 0])
        self.assertNotIn((3, 0), pairs)


class Descriptions(unittest.TestCase):
    def setUp(self):
        cosy = correlation("cosy", (1.05, 2.45, 1.0), (2.45, 1.05, 1.0), (2.14, 2.14, 1.0))
        self.points, self.rows = peaks.describe({"spectra": SPECTRA, "correlations": [HSQC, correlation("hmbc", *HMBC, program="hmbcgplpndqf"), cosy]}, "C4H8O")

    def column(self, name):
        return self.rows[:, peaks.NAMES.index(name)].tolist()

    def test_halves_of_a_one_bond_coupling(self):
        self.assertEqual(self.column("coupling_twin"), [0, 0, 0, 0, 0, 2, 2])  # 70 Hz to both sides of the methyl group

    def test_cosy_leads_to_the_carbon(self):
        self.assertEqual(self.column("cosy_to_carbon"), [1, 0, 0, 0, 0, 0, 0])

    def test_formula_and_programme(self):
        self.assertEqual(self.column("unsaturation")[0], 1)
        self.assertEqual((self.column("filtered")[0], self.column("phase_sensitive")[0]), (1, 0))

    def test_the_simple_rule(self):
        self.assertEqual(peaks.at_signals(self.rows).tolist(), [True, True, True, True, False, False, False])

    def test_without_an_hsqc_nothing_is_said(self):
        self.assertIsNone(peaks.describe({"spectra": SPECTRA, "correlations": [correlation("hmbc", *HMBC)]}, "C4H8O"))

    def test_formulas(self):
        self.assertEqual(peaks.atoms_of("C10H8ClN"), {"C": 10, "H": 8, "Cl": 1, "N": 1})
        self.assertEqual(peaks.unsaturation(peaks.atoms_of("C6H6")), 4)


class Learning(unittest.TestCase):
    def test_what_shares_a_paper_or_a_constitution_stays_together(self):
        rows = [{**{n: "0" for n in peaks.NAMES}, "label": "1", "one_pair": "1", "kind": "", "use": "train", "assigned_by": "author",
                 "sample_id": f"N{k}", "group": group, "constitution": constitution}
                for k, (group, constitution) in enumerate([("p1", "A"), ("p1", "B"), ("p2", "B"), ("p3", "C"), ("p4", "D"), ("p5", "E"), ("p6", "F")])]
        found = learn.folds(learn.Peaks(rows), np.arange(len(rows)))
        self.assertEqual(len(set(found[:3])), 1)
        self.assertEqual(len(set(found)), learn.FOLDS)

    def test_ranking(self):
        self.assertEqual(learn.ranking(np.array([3.0, 2.0, 1.0]), np.array([1, 1, 0])), 1.0)
        self.assertEqual(learn.ranking(np.array([1.0, 1.0]), np.array([1, 0])), 0.5)

    def test_the_strict_limit(self):
        label = np.array([1] * 60 + [0] + [1] * 10 + [0] * 5)
        score = np.linspace(1, 0, len(label))
        self.assertEqual(learn.strict_limit(score, label), score[70])


class Picking(unittest.TestCase):
    stored = np.array([[1.05, 36.9, 9.0], [1.05, 209.0, 8.0], [2.14, 209.0, 9.0], [2.14, 29.4, 5.0], [2.45, 7.9, 6.0]])

    def test_the_move_of_the_bag_is_done_again(self):
        weak = np.array([[3.3, 60.0, 0.1]])
        moved = pick.onto(np.vstack([self.stored - (0.1, -2.66, 0), weak]), self.stored)
        self.assertTrue(np.allclose(moved[:5], self.stored))
        self.assertTrue(np.allclose(moved[5, :2], (3.4, 57.34)))

    def test_another_spectrum_is_refused(self):
        other = np.array([[7.1, 128.0, 9.0], [6.8, 114.0, 9.0], [3.7, 159.0, 9.0], [7.3, 60.0, 5.0]])
        self.assertIsNone(pick.onto(other, self.stored))

    def test_files_of_an_experiment(self):
        names = ["7/ser", "7/acqus", "7/pdata/1/2rr", "71/acqus", "8/ser", "8/acqus", "jeol/7.jdf", "jcamp/7.jdx"]
        self.assertEqual(pick.files_of(names, "N1/7", "N1"), ["7/acqus", "7/pdata/1/2rr"])
        self.assertEqual(pick.files_of(names, "N1/8", "N1"), ["8/ser", "8/acqus"])
        self.assertEqual(pick.files_of(names, "7.jdf", "N1"), ["jeol/7.jdf"])

    def test_new_peaks_replace_every_hmbc(self):
        picked = {"spectra": SPECTRA, "correlations": [HSQC, {**correlation("hmbc", *HMBC), "name": "N1/7"}, {**correlation("hmbc", *HMBC), "name": "N1/8"}]}
        found = collect.with_peaks(picked, {"name": "N1/8", "peaks": [[1.0, 2.0, 3.0]]})["correlations"]
        self.assertEqual([(c["experiment"], len(c["peaks"])) for c in found], [("hsqc", 3), ("hmbc", 1)])


if __name__ == "__main__":
    unittest.main()
