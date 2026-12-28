"""Matching complete peak lists from papers, with made-up expectations, without the csp5 package."""
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

import pytest

pytest.importorskip("rdkit")
pytest.importorskip("scipy")
pd = pytest.importorskip("pandas")

from rdkit import Chem

from app.modules.hose import csp5, nmrexp
from app.modules.hose.csp5 import Expected
from app.modules.hose.structures import number

CARBON = {0: Expected(14.2, 0.5), 1: Expected(60.4, 0.5), 3: Expected(171.1, 0.7), 4: Expected(21.0, 0.5)}  # CCOC(C)=O
HYDROGEN = {0: Expected(1.26, 0.03), 1: Expected(4.12, 0.03), 4: Expected(2.04, 0.03)}


def protons(*signals):
    return str([(kind, [], f"{count}H", high, low) for kind, count, high, low in signals])


class Lists(unittest.TestCase):
    def setUp(self):
        self.ester, _ = number(Chem.MolFromSmiles("CCOC(C)=O"))

    def carbon(self, *peaks, expected=CARBON):
        found, reason = nmrexp.match_list(self.ester, expected, "13C", str([(p, None, None) for p in peaks]))
        return {f.atom: f.shift for f in found if f.margin >= nmrexp.LEAST_MARGIN}, reason

    def hydrogen(self, *signals):
        found, reason = nmrexp.match_list(self.ester, HYDROGEN, "1H", protons(*signals))
        return {f.atom: f.shift for f in found if f.margin >= nmrexp.LEAST_MARGIN}, reason

    def test_a_list_that_fits(self):
        self.assertEqual(self.carbon(171.2, 60.5, 21.1, 14.3), ({0: 14.3, 1: 60.5, 3: 171.2, 4: 21.1}, ""))
        self.assertEqual(self.hydrogen(("q", 2, 4.11, 4.11), ("s", 3, 2.03, 2.03), ("t", 3, 1.25, 1.25)), ({0: 1.25, 1: 4.11, 4: 2.03}, ""))

    def test_lists_of_something_else(self):
        self.assertEqual(self.carbon(171.2, 60.5, 40.0, 21.1, 14.3), ({}, "more peaks than carbons"))
        self.assertEqual(self.carbon(171.2, 60.5), ({}, "too few peaks"))
        self.assertEqual(self.carbon(140.0, 130.0, 120.0, 110.0)[1], "does not fit")
        self.assertEqual(self.carbon(172.0, 61.3, 21.9, 15.1)[1], "shifted")
        self.assertEqual(self.hydrogen(("q", 2, 4.11, 4.11), ("s", 3, 2.03, 2.03))[1], "hydrogens do not add up")
        self.assertEqual(self.hydrogen(("q", 2, 7.5, 7.5), ("s", 3, 7.1, 7.1), ("t", 3, 6.9, 6.9))[1], "does not fit")

    def test_unreadable_lists(self):
        for text in ("", "[(None, None, None)]", "[('s', [], 'H', 1.0, 1.0)]", "[(1.0"):
            for nucleus, expected in (("13C", CARBON), ("1H", HYDROGEN)):
                self.assertEqual(nmrexp.match_list(self.ester, expected, nucleus, text), ([], "list unreadable"))
        self.assertEqual(self.carbon(1712.0, 60.5, 21.1, 14.3)[1], "out of range")

    def test_what_could_be_exchanged_is_left_out(self):
        near = {**CARBON, 0: Expected(20.6, 0.5)}
        self.assertEqual(self.carbon(171.2, 60.5, 21.3, 20.4, expected=near)[0], {1: 60.5, 3: 171.2})

    def test_wide_multiplets_give_no_shift(self):
        self.assertEqual(self.hydrogen(("m", 2, 4.2, 4.0), ("s", 3, 2.03, 2.03), ("t", 3, 1.25, 1.25))[0], {0: 1.25, 4: 2.03})


class Parts(unittest.TestCase):
    def source(self, folder):
        rows = [(s, f"e{i}", kind, "CDCl3", paper, "[(14.3, None, None), (60.5, None, None), (171.2, None, None), (21.1, None, None)]", note)
                for i, (s, kind, paper, note) in enumerate([
                    ("CCOC(C)=O", "13C NMR", "10.1021_a_b", None), ("CCOC(C)=O", "19F NMR", "10.1021_a_b", None),
                    ("CCOC(C)=O", "13C NMR", "10.1021_LEFT", None), ("O=C(C)OCC", "13C NMR", "10.1021_c", "major isomer"),
                    ("CCOC(C)=O.Cl", "13C NMR", "10.1021_d", "none")])]
        pd.DataFrame(rows, columns=["SMILES", "nmrexp_id", "NMR_type", "NMR_solvent", "Filename", "NMR_processed", "NMR_note"]).to_parquet(folder / "n.parquet")
        return nmrexp.compounds(folder / "n.parquet", {"10.1021/left"})

    def test_a_block(self):
        pytest.importorskip("pyarrow")
        with tempfile.TemporaryDirectory() as root:
            chosen = self.source(Path(root))
        self.assertEqual({smiles: [x[0] for x in lists] for smiles, lists in chosen}, {"CCOC(C)=O": ["e0"], "CCOC(C)=O.Cl": ["e4"]})
        with mock.patch.object(csp5, "expect", return_value={("CCOC(C)=O", "cdcl3", "13C"): CARBON}):
            rows, counts = nmrexp.match_block(chosen)
            self.assertEqual(nmrexp.match_block(chosen, frozenset({number(Chem.MolFromSmiles("CCOC(C)=O"))[0].skeleton}))[0], [])
        self.assertEqual(counts, Counter({"13C used": 1, "structure not suited, or in the test group": 1}))
        self.assertEqual([dict(zip(nmrexp.COLUMNS, r))["shift"] for r in rows], [14.3, 60.5, 171.2, 21.1])
        self.assertEqual({(r[0], r[6], r[7], r[8]) for r in rows}, {("e0", "CDCl3", "10.1021/a_b", "program")})

    def test_the_test_group(self):
        rows = [{"kind": "paper", "id": "10.1021/A"}, {"kind": "constitution", "id": "ABC"}, {"kind": "sample", "id": "N1"}]
        self.assertEqual(nmrexp.left_out(rows), ({"ABC"}, {"10.1021/a"}))


if __name__ == "__main__":
    unittest.main()
