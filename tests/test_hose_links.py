"""HMBC and COSY links as evidence in the matching, with made-up spectra."""
import unittest
from unittest import mock

import pytest

pytest.importorskip("rdkit")
pytest.importorskip("numpy")
pytest.importorskip("scipy")

import numpy as np
from rdkit import Chem

from app.modules.hose import likelihood, links, table
from app.modules.hose.csp5 import Expected
from app.modules.hose.multiplicity import evidence
from app.modules.hose.structures import number


def correlation(experiment, *peaks, doubtful=False):
    return {"experiment": experiment, "pulse_sequence": experiment, "doubtful_axis": doubtful, "peaks": [[*p, 1.0] for p in peaks]}


class Offset(unittest.TestCase):
    peaks = np.array([1.20, 2.31, 3.75, 4.02, 6.88, 7.41])

    def test_a_shifted_axis_is_moved_back(self):
        self.assertAlmostEqual(links.offset(self.peaks - 0.13, self.peaks, "1H"), 0.13, places=2)
        moved, = links.aligned([correlation("cosy", *((p - 0.13, p) for p in self.peaks))], {"1H": list(self.peaks), "13C": []})
        self.assertTrue(np.allclose([p[0] for p in moved["peaks"]], self.peaks, atol=0.006))

    def test_a_good_axis_stays(self):
        self.assertEqual(links.offset(self.peaks + 0.008, self.peaks, "1H"), 0.0)

    def test_too_few_peaks_say_nothing(self):
        self.assertEqual(links.offset(self.peaks[:3] - 0.13, self.peaks, "1H"), 0.0)


class Evidence(unittest.TestCase):
    """2-Butanone, CCC(C)=O: C1 and C4 are the methyl groups at the ends."""

    def setUp(self):
        self.structure, _ = number(Chem.MolFromSmiles("CCC(C)=O"))
        self.anchors = {"1H": {1: [2.45]}, "13C": {1: [36.9], 2: [209.0]}}

    def against(self, kind, *peaks, nucleus="13C", shifts=(7.9, 29.4), **more):
        found = links.Links(self.structure, [correlation(kind, *peaks, **more)], [1.05, 2.14, 2.45], [7.9, 29.4, 36.9, 209.0])
        return found.against(nucleus, [[0], [3]], list(shifts), self.anchors)

    def test_an_hmbc_peak_favours_the_nearer_atom(self):
        hexanone, _ = number(Chem.MolFromSmiles("CCCCC(C)=O"))  # its methyl groups are atoms 0 and 5
        spectrum = correlation("hmbc", (2.14, 209.0), (0.90, 22.4), (0.90, 25.9))
        cost = links.Links(hexanone, [spectrum], [0.90, 2.14], [22.4, 25.9, 209.0]).against(
            "1H", [[0], [5]], [0.90, 2.14], {"1H": {}, "13C": {4: [209.0]}})
        self.assertGreater(cost[0, 1], 1.0)
        self.assertEqual(cost[1, 1], 0.0)

    def test_a_cosy_peak_is_read_from_both_sides(self):
        one, other = (self.against("cosy", p, (5.0, 5.5), (6.0, 6.5), nucleus="1H", shifts=(1.05, 2.14)) for p in ((1.05, 2.45), (2.45, 1.05)))
        self.assertTrue(np.array_equal(one, other))
        self.assertGreater(one[1, 0], 1.0)

    def test_doubtful_axes_and_nearly_empty_spectra_are_not_used(self):
        self.assertFalse(self.against("hmbc", (2.45, 7.9), (2.45, 29.4), (1.05, 36.9), doubtful=True).any())
        self.assertFalse(self.against("hmbc", (2.45, 7.9)).any())

    def test_a_peak_between_two_shifts_says_nothing(self):
        near = links.Links(self.structure, [correlation("hmbc", (2.45, 29.1), (1.0, 50.0), (1.0, 60.0))], [2.45], [29.0, 29.5])
        self.assertEqual(near.seen["hmbc"].tolist(), [[links.SEEN_THERE, links.UNCLEAR]])

    def test_the_total_is_limited(self):
        with mock.patch.object(links, "MOST", 0.1):
            self.assertAlmostEqual(self.against("cosy", (1.05, 2.45), (5.0, 5.5), (6.0, 6.5), nucleus="1H", shifts=(1.05, 2.14)).max(), 0.1)

    def test_an_hmbc_is_no_hsqc(self):
        seen = evidence([7.9, 29.4], [], [correlation("hmbc", (1.0, 7.9), (2.1, 29.4))])
        self.assertEqual([e.hydrogens for e in seen.values()], [[], []])


class Matching(unittest.TestCase):
    def test_links_settle_what_shifts_leave_open(self):
        """Atoms 0, 4 and 6 are expected at nearly the same carbon shift, their neighbours are not."""
        structure, _ = number(Chem.MolFromSmiles("CC(=O)CCC(C)=NO"))
        shifts = dict(enumerate((29.4, 207.5, None, 39.0, 28.6, 157.0, 28.9)))
        carbons = {a.GetIdx() for a in structure.mol.GetAtoms() if a.GetAtomicNum() == 6}
        self.assertEqual(carbons, {a for a, s in shifts.items() if s})
        hydrogens = {0: 2.15, 3: 2.75, 4: 2.45, 6: 1.90}
        expected = {"13C": {a: Expected(s, 0.6) for a, s in shifts.items() if s}, "1H": {a: Expected(s, 0.05) for a, s in hydrogens.items()}}
        codes = {a: (f"C-4;{a}/a/b/c/d/e",) * 2 for a in carbons}
        spectra = [{"nucleus": n, "solvent": "CDCl3", "experiment": "1d", "pulse_sequence": "zg", "frequency": f, "peaks": p}
                   for n, f, p in (("13C", 100.0, [207.5, 157.0, 39.0, 29.8, 29.1, 28.3]), ("1H", 400.0, [2.75, 2.45, 2.15, 1.90]))]
        hmbc = correlation("hmbc", (2.75, 29.1), (2.45, 39.0), (2.45, 28.3), (2.75, 157.0), (2.75, 207.5), (2.45, 157.0), (2.15, 207.5), (1.90, 157.0),
                           (2.15, 39.0), (2.45, 207.5))

        def match(correlations):
            return {m.atom: (m.shift, m.margin) for m in likelihood.match_sample(structure, codes, spectra, correlations, table.of([]), expected)
                    if m.nucleus == "13C"}
        without, having = match([]), match([hmbc])
        self.assertLess(without[4][1], likelihood.MARGIN)
        self.assertEqual(having[4][0], 29.1)
        self.assertGreater(having[4][1], without[4][1])


if __name__ == "__main__":
    unittest.main()
