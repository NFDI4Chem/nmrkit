"""Matching by what CSP5 expects, tested with made-up expectations, without the csp5 package."""
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pytest

pytest.importorskip("rdkit")
pytest.importorskip("numpy")
pytest.importorskip("scipy")

import numpy as np
from rdkit import Chem

from app.modules.hose import combined, csp5, likelihood, predict, table
from app.modules.hose.csp5 import Expected
from app.modules.hose.structures import number

ETHYL_ACETATE = (14.2, 60.4, 171.1, 21.0)  # CH3, CH2, C=O, CH3 in the order of the canonical SMILES CCOC(C)=O


def spectrum(peaks, nucleus="13C", program="zgpg30"):
    return {"nucleus": nucleus, "solvent": "CDCl3", "experiment": "1d", "pulse_sequence": program, "frequency": 100.0, "peaks": peaks}


class Pairing(unittest.TestCase):
    def test_a_sure_atom_tolerates_less(self):
        self.assertGreater(likelihood.surprise(2.0, 0.5), likelihood.surprise(2.0, 2.0))
        self.assertEqual(likelihood.surprise(0.0, 1.0), 0.0)

    def test_margin_is_small_where_peaks_can_be_exchanged(self):
        expected, peaks = np.array([20.0, 20.4, 60.0]), [20.1, 20.6, 60.1]
        cost = likelihood.surprise(expected[:, None] - np.array(peaks), 1.0)
        first, second, far = likelihood.margins(cost, peaks, 0.3)
        self.assertLess(max(first[1], second[1]), likelihood.MARGIN)
        self.assertGreater(far[1], likelihood.MARGIN)

    def test_a_signal_without_peak_can_claim_that_of_another(self):
        cost = likelihood.surprise(np.array([[20.0], [20.2]]) - np.array([[20.1]]), 1.0)
        self.assertLess(max(m[1] for m in likelihood.margins(cost, [20.1], 0.3) if m), likelihood.MARGIN)

    def test_no_peaks(self):
        self.assertEqual(likelihood.margins(np.zeros((2, 0)), [], 0.3), [None, None])


class Sample(unittest.TestCase):
    def setUp(self):
        self.structure, _ = number(Chem.MolFromSmiles("CCOC(C)=O"))
        self.carbons = [a.GetIdx() for a in self.structure.mol.GetAtoms() if a.GetAtomicNum() == 6]
        self.codes = {a: (f"C-4;{a}/a/b/c/d/e",) * 2 for a in self.carbons}
        self.expected = {"13C": {a: Expected(ppm, 0.5) for a, ppm in zip(self.carbons, ETHYL_ACETATE)}, "1H": {}}

    def match(self, peaks, known=None):
        return likelihood.match_sample(self.structure, self.codes, [spectrum(peaks)], [], known or table.of([]), self.expected)

    def test_atoms_unknown_to_the_table_are_matched_with_the_measured_peak(self):
        found = self.match([171.0, 77.16, 60.3, 21.1, 14.1])
        self.assertEqual({m.atom: m.shift for m in found}, dict(zip(self.carbons, (14.1, 60.3, 171.0, 21.1))))
        self.assertFalse([m for m in found if m.doubt])

    def test_another_compound_is_not_matched(self):
        self.assertEqual(self.match([210.0, 130.0, 120.0, 110.0]), [])

    def test_a_shifted_spectrum_is_held_back(self):
        found = self.match([172.7, 77.16, 61.9, 22.6, 15.7])
        self.assertEqual({m.doubt for m in found}, {likelihood.SHIFTED})

    def test_the_table_can_object(self):
        carbonyl = self.carbons[2]
        known = table.of([("x", "other", self.codes[carbonyl], "13C", 180.0)])
        doubts = {m.atom: m.doubt for m in self.match([171.0, 60.3, 21.1, 14.1], known)}
        self.assertEqual(doubts, {a: likelihood.AGAINST_TABLE if a == carbonyl else "" for a in self.carbons})


class Build(unittest.TestCase):
    def test_measured_peaks_are_stored_never_the_expected_shifts(self):
        import json

        from app.modules.hose import build, scales
        from app.modules.quickcheck.review import Review
        from tests.test_dataset_import import FakeS3

        case = Sample()
        case.setUp()
        picked = {"spectra": [{**spectrum([171.0, 77.16, 60.3, 21.1, 14.1]), "name": "N1/1"}]}
        s3 = FakeS3()
        s3.put_object(Bucket="b", Key="quickcheck/peaks/N1.json", Body=json.dumps(picked).encode())
        predictions = mock.Mock(get=mock.Mock(return_value=case.expected))
        found = build.matched(s3, "b", {"N1": ["C1"]}, {"C1": case.structure}, {"C1": case.codes}, table.of([]),
                              scales.Scales(Review(), set()), predictions, 1)
        self.assertEqual(sorted(s["shift"] for s in found), [14.1, 21.1, 60.3, 171.0])
        self.assertEqual({(s["compound_id"], s["sample_id"], s["origin"]) for s in found}, {("C1", "N1", "automatic")})
        predictions.add.assert_called_once()
        self.assertEqual(list(predictions.add.call_args[0][0]), [(case.structure.smiles, "cdcl3")])


class BetweenSamples(unittest.TestCase):
    def test_the_majority_stays(self):
        def shift(sample, ppm, solvent="CDCl3"):
            return {"compound_id": "C1", "sample_id": sample, "nucleus": "13C", "atom": 0, "shift": ppm, "solvent": solvent}
        a, b, c, other = shift("a", 20.0), shift("b", 20.1), shift("c", 30.0), shift("d", 25.0, "DMSO")
        self.assertEqual(likelihood.between_samples([a, b, c, other]), [a, b, other])
        self.assertEqual(likelihood.between_samples([a, c]), [])


class Stored(unittest.TestCase):
    def test_solvent_names(self):
        self.assertEqual([csp5.solvent_name(s) for s in ("CDCl3", "MeOD", "H2O+D2O", "Pyr", "")],
                         ["cdcl3", "cd3od", "d2o", "unknown", "unknown"])

    def test_predictions_are_kept_by_version(self):
        with tempfile.TemporaryDirectory() as root, mock.patch.object(csp5.Predictions, "version", staticmethod(lambda: "csp5 1")):
            kept = csp5.Predictions(Path(root) / "p.sqlt")
            kept.db.execute("insert into predictions values ('CO', 'cdcl3', 'csp5 1', ?)",
                            ('{"13C": {"0": [[50.0, 0.4]]}, "1H": {"0": [[3.4, 0.05], [3.6, 0.07]]}}',))
            kept.db.execute("insert into predictions values ('CC', 'cdcl3', 'csp5 0', '{}')")
            kept.db.execute("""insert into predictions values ('C1', 'cdcl3', 'csp5 1', '{"error": "no geometry"}')""")
            found = kept.get("CO", "cdcl3")
            self.assertEqual(found["13C"][0], Expected(50.0, 0.4, 0.0))
            self.assertAlmostEqual(found["1H"][0].split, 0.2)
            self.assertIsNone(kept.get("CC", "cdcl3"))
            self.assertIsNone(kept.get("C1", "cdcl3"))
            kept.db.close()


class Combined(unittest.TestCase):
    @staticmethod
    def made(shift, spheres):
        return table.Prediction(shift, shift, shift, spheres, "2D", 1, shift, shift)

    def test_the_better_of_the_two_counts_more(self):
        weights = combined.Weights()
        weights.learn("13C", [(self.made(20.0, 6), 21.0, 20.0)] * 40 + [(self.made(30.0, 3), 21.0, 21.5)] * 40 + [(self.made(9.0, 1), 5.0, 9.0)] * 3)
        self.assertEqual(weights.weights, {("13C", 6): 0.0, ("13C", 3): 0.9})
        self.assertAlmostEqual(weights.shift("13C", self.made(30.0, 3), 20.0), 21.0)
        self.assertEqual(weights.shift("13C", self.made(30.0, 1), 20.0), 20.0)  # too little known with 1 sphere
        self.assertEqual(weights.within("13C", self.made(20.0, 6), 21.2), 0.0)
        self.assertIsNone(weights.within("13C", self.made(20.0, 6), 20.1))
        db = sqlite3.connect(":memory:")
        self.assertIsNone(combined.Weights.read(db))
        weights.write(db)
        self.assertEqual(combined.Weights.read(db), weights)

    def test_kept_expectations_belong_to_atom_and_solvent(self):
        with tempfile.TemporaryDirectory() as name:
            corpus, path = sqlite3.connect(":memory:"), Path(name) / "csp5.sqlt"
            corpus.execute("create table compounds (compound_id text, smiles text)")
            corpus.execute("create table shifts (origin text, compound_id text, atom int, solvent text, nucleus text)")
            corpus.execute("insert into compounds values ('a', 'CO')")
            corpus.executemany("insert into shifts values (?, 'a', 0, ?, '13C')", [("author", "CDCl3"), ("author", "DMSO"), ("automatic", "D2O")])
            kept = sqlite3.connect(path)
            kept.execute("create table predictions (smiles text, solvent text, version text, found text)")
            kept.execute("insert into predictions values ('CO', 'cdcl3', '1', ?)", (json.dumps({"13C": {"0": [[50.0, 1.0]]}}),))
            kept.commit()
            kept.close()
            self.assertEqual(combined.stored(corpus, path, "13C"), {("a", 0, "CDCl3"): 50.0})

    def test_prediction_gives_both_shifts(self):
        class Known:
            basis = "cumulative"

            def predict(self, nucleus, codes):
                return Combined.made(60.0 if nucleus == "13C" else 3.6, 6)

        weights = combined.Weights({("13C", 6): 0.5, ("1H", 6): 0.5}, {("13C", 4): 7.0})
        expected = {"13C": {0: Expected(50.0, 1.0)}, "1H": {0: Expected(3.5, 0.1)}}
        with mock.patch.object(predict, "make_codes", lambda wanted, jobs: [("", {0: ("C-4;a/b/c/d/e/f",) * 2})]), \
                mock.patch.object(combined, "expected", lambda smiles, solvent: expected):
            found = predict.spectrum("CO", Known(), weights)
            alone = predict.spectrum("CO", Known())
        carbon, hydrogen = found["signals"]["13C"][0], found["signals"]["1H"][0]
        self.assertEqual([carbon[k] for k in ("shift", "table_shift", "csp5_shift", "within", "far")], [55.0, 60.0, 50.0, 7.0, True])
        self.assertEqual((hydrogen["shift"], hydrogen["far"]), (3.55, False))
        self.assertEqual((alone["signals"]["13C"][0]["shift"], "far" in alone["signals"]["13C"][0]), (60.0, False))
