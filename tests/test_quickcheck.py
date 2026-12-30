"""The quick check, tested on made-up peaks and predictions, without Java and nmr-cli."""
import argparse
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

pytest.importorskip("rdkit")

from app.modules.dataset import compounds, registry
from app.modules.dataset.common import UsageError
from app.modules.dataset.storage import remote_files
from app.modules.dataset.tables import read_table, table_bytes
from app.modules.quickcheck.bag_peaks import add_downward, spectrum_of
from app.modules.quickcheck import bucket_peaks, exchanged, run
from app.modules.quickcheck.compare import (FITS, LOOK, MISMATCH, OWN, UNCLEAR, Measured, Signal, compare, judge_compound, judge_sample,
                                            merge_peaks, predicted_signals)
from app.modules.quickcheck.score import check_assignments, offset_of, score
from app.modules.quickcheck.downward import downward_lines, without_tiny
from app.modules.quickcheck.peaks import solvent_lines, wanted_folders, with_downward
from app.modules.quickcheck.structure import read_structure
from app.modules.quickcheck.review import DISPUTED, FINDINGS, SCALES, Review
from tests.test_dataset_import import FakeS3

ANISOLE = ("COc1ccccc1", "InChI=1S/C7H8O/c1-8-7-5-3-2-4-6-7/h2-6H,1H3", "RDOXTESZEPMUJZ-UHFFFAOYSA-N")
CARBONS = {0: 55.1, 2: 159.8, 3: 114.0, 4: 129.5, 5: 120.7, 6: 129.5, 7: 114.0}


def signals(*shifts, spheres=6):
    return [Signal([n + 1], s, s, s, spheres) for n, s in enumerate(shifts)]


def cdcl3(peaks, **more):
    return Measured(peaks, "CDCl3", 100.0, **more)


def spectrum(nucleus="13C", peaks=(), experiment="1d", solvent="CDCl3", frequency=100.0):
    return {"nucleus": nucleus, "solvent": solvent, "experiment": experiment, "pulse_sequence": "", "frequency": frequency,
            "name": "", "peaks": list(peaks)}


class Structures(unittest.TestCase):
    def test_equivalent_atoms_share_a_group(self):
        s = read_structure(*ANISOLE)
        self.assertEqual(s.groups[3], s.groups[7])
        self.assertNotEqual(s.groups[3], s.groups[4])

    def test_inchi_replaces_a_wrong_or_unreadable_smiles(self):
        for smiles in ("CCO", "C1CC(", ""):
            self.assertEqual(read_structure(smiles, *ANISOLE[1:]).mol.GetNumAtoms(), 8)

    def test_amides_are_written_as_amides(self):
        s = read_structure("CC(O)=NC", "", "")
        self.assertEqual([a.GetTotalNumHs() for a in s.mol.GetAtoms()], [3, 0, 0, 1, 3])
        self.assertEqual(s.exchangeable(), 1)

    def test_nothing_readable(self):
        self.assertIsNone(read_structure("", "", ""))
        self.assertIsNone(read_structure("C" * 101, "", ""))


class Comparing(unittest.TestCase):
    def test_right_structure_fits(self):
        r = compare(signals(159.8, 129.5, 120.7, 114.0, 55.1), [], cdcl3([159.6, 129.4, 120.6, 113.9, 77.2, 55.0]), "13C")
        self.assertEqual((r.verdict, r.solvent_peaks, r.unexplained), (FITS, [77.2], []))

    def test_wrong_structure_does_not_fit(self):
        r = compare(signals(159.8, 129.5, 120.7, 114.0, 55.1), [], cdcl3([210.0, 41.0, 35.5, 27.0, 22.0]), "13C")
        self.assertEqual(r.verdict, MISMATCH)

    def test_weak_spectrum_says_nothing(self):
        def expected():
            return signals(170.0, 150.0, 140.0, 130.0, 100.0, 60.0, 40.0, 30.0)
        self.assertEqual(compare(expected(), [], Measured([39.52], "DMSO", 100.0), "13C").verdict, UNCLEAR)
        self.assertEqual(compare(expected(), [], cdcl3([130.1, 60.2, 49.0]), "13C").found, 2 / 8)

    def test_shifted_scale_is_corrected_from_the_solvent(self):
        off = [p - 1.5 for p in (159.8, 129.5, 120.7, 114.0, 77.48, 77.16, 76.84, 55.1)]
        r = compare(signals(159.8, 129.5, 120.7, 114.0, 55.1), [], cdcl3(off), "13C")
        self.assertEqual((r.verdict, r.moved, r.mean_deviation), (FITS, 1.5, 0.0))

    def test_solvent_lines_need_even_spacing(self):
        self.assertEqual(len(solvent_lines("CDCl3", [77.48, 77.16, 76.84], 100.0)), 3)
        self.assertEqual(solvent_lines("CDCl3", [77.9, 77.16, 76.84], 100.0), [])

    def test_two_signals_can_share_a_peak(self):
        r = compare(signals(129.0, 128.6, 55.0), [], cdcl3([128.9, 55.0]), "13C")
        self.assertEqual((r.found, r.verdict), (1.0, FITS))

    def test_other_compounds_and_mobile_hydrogens_explain_peaks(self):
        r = compare(signals(3.8, 7.0), signals(1.0), Measured([7.0, 5.1, 3.8, 1.0], "DMSO", 400.0), "1H", exchangeable=1)
        self.assertEqual((r.explained, r.verdict), (1.0, FITS))

    def test_dept_adds_peaks_and_the_richest_spectrum_is_used(self):
        peaks, solvent, *_ = merge_peaks([spectrum(peaks=[77.2]), spectrum(peaks=[77.2, 55.0, 30.0]),
                                         spectrum(peaks=[55.1, 20.0], experiment="dept"), spectrum("1H", [7.3])], "13C")
        self.assertEqual((peaks, solvent), ([77.2, 55.0, 30.0, 20.0], "CDCl3"))

    def test_verdicts_of_samples_and_compounds(self):
        def result(verdict):
            return mock.Mock(verdict=verdict)
        self.assertEqual(judge_sample(result(FITS), result(LOOK)), FITS)
        self.assertEqual(judge_sample(result(FITS), result(MISMATCH)), LOOK)
        self.assertEqual(judge_sample(None, result(FITS)), FITS)
        self.assertEqual(judge_compound([FITS, UNCLEAR]), FITS)
        self.assertEqual(judge_compound([FITS, LOOK]), FITS)
        self.assertEqual(judge_compound([FITS, MISMATCH]), LOOK)
        self.assertEqual(judge_compound([UNCLEAR]), UNCLEAR)

    def test_only_1d_carbon_and_proton_data_is_read(self):
        nuclei = {"1/acqus": "##$NUC1= <13C>\n", "2/acqus": "##$NUC1= <19F>\n"}
        names = ["1/acqus", "1/fid", "2/acqus", "2/fid", "3/acqus", "3/acqu2s", "3/ser", "jcamp/1.jdx"]
        self.assertEqual(wanted_folders(names, nuclei.get), ["1/acqus", "1/fid", "jcamp/1.jdx"])

    def test_proton_spectra_with_a_doubtful_phase_are_left_out(self):
        spectra = [{**spectrum(nucleus), "name": f"NAAAAAAAA/{n}"} for n, nucleus in ((1, "1H"), (2, "13C"), (12, "1H"))]
        kept = run.drop_doubtful({"spectra": spectra}, "1_1h;2_1h", "NAAAAAAAA")
        self.assertEqual(([s["name"] for s in kept["spectra"]], kept["left_out"]), (["NAAAAAAAA/2", "NAAAAAAAA/12"], 1))
        renumbered = run.drop_doubtful({"spectra": spectra[:2]}, "10_1h", "NAAAAAAAA")
        self.assertEqual([s["nucleus"] for s in renumbered["spectra"]], ["13C"])
        self.assertEqual(len(run.drop_doubtful({"spectra": spectra}, "")["spectra"]), 3)
        copy = {**spectrum("1H"), "name": "1"}  # jcamp/1.jdx
        self.assertEqual(run.drop_doubtful({"spectra": [spectra[0], copy]}, "1_1h", "NAAAAAAAA")["spectra"], [copy])


class Scoring(unittest.TestCase):
    def setUp(self):
        self.structure = read_structure(*ANISOLE)
        self.expected = {atom: {"shift": s, "low": s, "high": s, "spheres": 6} for atom, s in CARBONS.items()}

    def score(self, *peaks):
        r = compare(predicted_signals(self.structure, self.expected, "13C"), [], cdcl3(list(peaks)), "13C", limits=OWN)
        return score(r, self.structure, "13C")

    def test_atoms_are_counted_and_cost_points(self):
        self.assertEqual(self.score(159.8, 129.5, 120.7, 114.0, 55.1)["score"], 10)
        found = self.score(159.8, 132.5, 120.7, 114.0)  # two borderline atoms, one missing, 1 ppm on average
        self.assertEqual((found["score"], found["counts"]["match"], found["counts"]["borderline"], found["counts"]["missing"]), (7, 4, 2, 1))
        del self.expected[2]
        self.assertEqual(self.score(129.5, 120.7, 114.0, 55.1)["counts"]["impossible"], 1)

    def test_no_score_for_a_spectrum_that_says_nothing(self):
        self.assertIsNone(self.score(77.2)["score"])

    def check(self, **changed):
        shifts = {**CARBONS, **{int(k[1:]): v for k, v in changed.items()}}
        return check_assignments([("13C", atom, s) for atom, s in shifts.items() if s], self.structure, {"13C": self.expected, "1H": {}})

    def test_assignments_are_checked_as_the_authors_gave_them(self):
        self.assertEqual(self.check()["result"], "consistent")
        found = self.check(c5=114.0, c3=120.7, c7=120.7)  # para and ortho exchanged
        self.assertEqual((found["result"], found["swaps"]), ("inconsistent", [{"nucleus": "13C", "atoms": [[4, 8], [6]], "gain": 13.4}]))
        self.assertEqual(self.check(c0=None)["issues"], [{"type": "missing_signal", "nucleus": "13C", "atoms": [1]}])
        self.assertEqual(self.check(c4=128.0)["issues"], [{"type": "equivalence_violation", "nucleus": "13C", "atoms": [5, 7]}])

    def test_a_wrong_reference_is_told_from_single_wrong_shifts(self):
        self.assertEqual(self.check(**{f"c{a}": s + 1.5 for a, s in CARBONS.items()})["offset"], {"13C": 1.5, "1H": None})
        self.assertIsNone(offset_of([-9.0, 0.1, 1.2, 1.4, 8.0], "13C"))


class Reviewed(unittest.TestCase):
    """What dataset review found is followed."""

    def row(self, experiment, ppm, nucleus="13C", **more):
        return ("N1", experiment), {"add_ppm": ppm, "nucleus": nucleus, "reason": "never calibrated", "evidence": "seen", "solvent": "DMSO-d6",
                                    "stored_solvent": "CDCl3", **more}

    def test_listed_spectra_are_moved_once(self):
        spectra = [{**spectrum(peaks=[45.0]), "name": n} for n in ("N1/2", "2", "2.jdf")]
        review = Review(dict([self.row("2", "-5.2"), self.row("jeol/2.jdf", "1")]))
        raw, jcamp, jeol = review.apply("N1", {"spectra": spectra})["spectra"]
        self.assertEqual((raw["peaks"], raw["solvent"], jeol["peaks"]), ([39.8], "DMSO-d6", [46.0]))
        self.assertEqual((jcamp["peaks"], "added" in jcamp), ([45.0], False))  # not Bruker folder 2
        varian, = review.apply("N1", {"spectra": spectra[1:2]})["spectra"]
        self.assertEqual(varian["peaks"], [39.8])

        off = [p - 1.5 for p in (159.8, 129.5, 120.7, 114.0, 77.48, 77.16, 76.84, 55.1)]
        r = compare(signals(159.8, 129.5, 120.7, 114.0, 55.1), [], cdcl3(off, added=0.0), "13C")
        self.assertEqual((r.moved, r.mean_deviation), (0.0, 1.5))
        r = compare(signals(159.8, 129.5), [], cdcl3([159.8, 129.5], added=1.5, evidence="why"), "13C")
        self.assertEqual((r.moved, r.moved_because, r.mean_deviation), (1.5, "why", 0.0))

    def test_a_dept_follows_the_carbon_spectrum_beside_it(self):
        spectra = [{**spectrum(peaks=[45.0], experiment=e), "name": n} for e, n in (("1d", "N1/2"), ("dept", "N1/3"))]
        for reason, expected in (("never calibrated", 44.0), ("calibrated to a wrong value", 45.0)):
            review = Review(dict([self.row("2", "-1", reason=reason)]))
            self.assertEqual(review.apply("N1", {"spectra": spectra})["spectra"][1]["peaks"], [expected])

    def test_disputed_spectra_are_left_out(self):
        spectra = [{**spectrum(peaks=[45.0]), "name": n} for n in ("N1/1", "N1/2")]
        kept = Review(disputed={("N1", "2"): "N2"}).apply("N1", {"spectra": spectra})
        self.assertEqual(([s["name"] for s in kept["spectra"]], kept["disputed"]), (["N1/1"], {"2": "N2"}))
        copy = {**spectra[1], "name": "7"}
        self.assertEqual(Review(disputed={("N1", "2"): "N2"}).apply("N1", {"spectra": [spectra[1], copy]})["disputed"],
                         {"2": "N2", "jcamp/7.jdx": "N2"})

    def test_missed_peaks_are_not_held_against_a_structure(self):
        expected = (170.0, 150.0, 140.0, 130.0, 100.0, 60.0)
        for missed, verdict in ((False, MISMATCH), (True, UNCLEAR)):
            r = compare(signals(*expected), [], cdcl3([20.0, 15.0]), "13C", missed=missed)
            self.assertEqual((r.verdict, r.reason.startswith("too few peaks to judge")), (verdict, missed))


class Exchanged(unittest.TestCase):
    SHIFTS = {"A": [128.0, 55.0, 21.0], "B": [133.0, 60.0, 14.0], "C": [170.0, 100.0, 40.0]}

    def record(self, letter, spectrum=None, sample=None, **more):
        peaks = {"13C": self.SHIFTS[spectrum or letter]}
        return exchanged.Record(sample or f"N{letter}", f"C{letter}", letter, letter.lower(), "", FITS, {**peaks, **more},
                                {"13C": [(s, 6) for s in self.SHIFTS[letter]]})

    def find(self, *records, papers=None):
        rows = exchanged.find(records, papers or {r.sample: "10.1/x" for r in records})
        return [(r["sample_a"], r["sample_b"], r["gain"], r["stated_a"], r["exchanged_a"]) for r in rows]

    def test_only_exchanged_spectra_are_reported(self):
        swapped = self.record("A", "B"), self.record("B", "A"), self.record("C")
        self.assertEqual(self.find(*swapped), [("NA", "NB", 36.0, 18.0, 0.0)])
        self.assertEqual(self.find(*(self.record(x) for x in "ABC")), [])
        self.assertEqual(self.find(*swapped, papers={"NA": "10.1/x", "NB": "10.1/y"}), [])
        self.assertEqual(self.find(self.record("A", "B"), self.record("B")), [])  # one wrong spectrum is no exchange

    def test_both_sides_are_compared_on_the_same_nuclei(self):
        with_1h = self.record("A", **{"1H": [7.0, 3.0]})
        with_1h.signals["1H"] = [(1.0, 6), (5.0, 6), (9.0, 6)]  # fits badly, but nothing is known about the 1H of B
        self.assertEqual(self.find(with_1h, self.record("B")), [])
        # The 1H of B is known from another of its samples, which has no 13C itself.
        proton = exchanged.Record("NB2", "CB", "B", "b", "", FITS, {"1H": [7.0]}, {"1H": [(7.0, 6)]})
        kept = exchanged.complete([with_1h, self.record("B"), proton])
        self.assertEqual([(r.sample, sorted(r.signals)) for r in kept], [("NA", ["13C", "1H"]), ("NB", ["13C", "1H"])])

    def test_far_off_and_little_known_signals_count_less(self):
        self.assertEqual(exchanged.cost([10.0, 200.0], [(11.0, 6), (50.0, 2)], "13C"), 1.0 + 0.5 * 4 + 0.5 * (1 + 4))


class Command(unittest.TestCase):
    def setUp(self):
        self.s3 = FakeS3()
        smiles, inchi, key = ANISOLE
        rows = [{"id": sid, "source": "made-up", "compound_name": "anisole", "smiles": smiles, "inchi": inchi, "inchikey": key,
                 "formula": "C7H8O", "anonymised": state, "anonymised_sha256": "1"}
                for sid, state in (("NAAAAAAAA", "clean"), ("NBBBBBBBB", "held"))]
        self.s3.objects("b")[compounds.INDEX] = table_bytes(rows, registry.INDEX_COLUMNS)
        compounds.run(argparse.Namespace(bucket="b", look_up=False), {}, self.s3)
        self.cid = read_table(self.s3, "b", compounds.COMPOUNDS)[0][0]["compound_id"]
        self.s3.objects("b")["anonymised/NAAAAAAAA/1/acqus"] = b"##$NUC1= <13C>\n"
        self.picked = {"spectra": [spectrum(peaks=[159.6, 129.4, 120.6, 113.9, 77.2, 55.0])], "problems": []}

    def quickcheck(self, **options):
        def predict(compound, structure, solvent, nucleus):
            return {atom: {"shift": s, "low": s, "high": s, "spheres": 6} for atom, s in CARBONS.items()} if nucleus == "13C" else {}
        predict.about = {"name": "test", "table": "", "csp5": ""}
        a = argparse.Namespace(**{"bucket": "b", "ids": [], "source": None, "all": True, "limit": None, "force": False,
                                  "jobs": 1, "root": self.root, **options})
        with mock.patch.object(bucket_peaks, "pick_peaks", return_value=self.picked) as pick:
            self.assertEqual(run.quickcheck(a, {}, self.s3, predict), 0)
        return pick.call_count

    def test_reports_are_stored_and_peaks_reused(self):
        with tempfile.TemporaryDirectory() as self.root:
            self.assertEqual([self.quickcheck(), self.quickcheck(), self.quickcheck(force=True)], [1, 0, 1])
            with self.assertRaises(UsageError):
                self.quickcheck(all=False)
        row, = read_table(self.s3, "b", run.RESULTS)[0]
        self.assertEqual(read_table(self.s3, "b", exchanged.FILE)[0], [])
        self.assertEqual((row["verdict"], row["based_on"], row["samples"], row["13C_found"]), (FITS, "13C", "2", "5"))
        report = json.loads(self.s3.objects("b")[f"quickcheck/reports/{self.cid}.json"])
        self.assertEqual([s["verdict"] for s in report["samples"]], [FITS, UNCLEAR])
        self.assertIn("V2000", report["molfile"])
        self.assertIn("no anonymised copy", report["samples"][1]["notes"][0])
        self.assertIn(b"anisole", self.s3.objects("b")[row["report"]])
        self.assertFalse(any(key.startswith("quickcheck/") for key in remote_files(self.s3, "b", "")))

    def test_the_review_is_read_and_each_sample_has_a_verdict(self):
        self.picked["spectra"][0]["name"] = "NAAAAAAAA/1"
        objects = self.s3.objects("b")
        objects[SCALES] = b"id,experiment,nucleus,add_ppm,certain,reason,evidence,stored_solvent,solvent\nN,1,13C,1,no,a,b,,\n"
        objects[FINDINGS] = b"id,rule\nN,phase\nNX,missed-peaks\n"
        self.assertEqual((Review.read(self.s3, "b").scales, Review.read(self.s3, "b").missed), ({}, {"NX"}))
        with tempfile.TemporaryDirectory() as self.root:
            self.quickcheck()
            self.assertEqual([r["verdict"] for r in read_table(self.s3, "b", run.SAMPLES)[0]], [FITS, UNCLEAR])
            objects[DISPUTED] = b"id,experiment,also_in\nNAAAAAAAA,1,NCCCCCCCC\n"
            self.quickcheck()
        first, second = read_table(self.s3, "b", run.SAMPLES)[0]
        self.assertEqual((first["verdict"], first["compound_id"], second["sample_id"]), (UNCLEAR, self.cid, "NBBBBBBBB"))
        self.assertIn("NCCCCCCCC", first["note"])

    def test_bags_are_read_as_they_are(self):
        def read(folder, delta, shift=0, meta=None, **info):
            spectrum = {"info": {"nucleus": "1H", "dimension": 1, "isFt": True, "solvent": "CDCl3", **info}, "meta": meta or {},
                        "selector": {"files": [f"x/{folder}/procpar"]}, "ranges": {"values": [{"signals": [{"delta": delta, "kind": "signal"}]}]},
                        "filters": [{"name": "shiftX", "value": {"shift": shift}}] if shift else []}
            result = spectrum_of(spectrum, {}, set())
            return result and (result["nucleus"], result["peaks"], result.get("added"))

        self.assertEqual(read("1_13c", 77.2), ("13C", [77.2], None))
        self.assertIsNone(read("1_19f", -110.0))
        # a very wide 1H spectrum stays 1H, and a displaced axis whose scale was measured is not moved again
        self.assertEqual(read("1_1h", 7.26, baseFrequency=399.78, frequencyOffset=43975.8), ("1H", [7.26], None))
        varian = {"rfl": [606.0, None], "rfp": [0, None], "sw": [5997.9, None], "reffrq": [499.826, None]}
        self.assertEqual(read("2_noesy", 7.26, 2.42, varian, nucleus="1H", baseFrequency=499.826, frequencyOffset=1112.0), ("1H", [7.26], 2.42))
        self.assertIsNone(read("2_13c", -90.0, meta={"ORIGIN": "SpinWorks 4.2.10"}))

    def test_downward_lines_are_added(self):
        rng = np.random.default_rng(1)
        shifts = 220 - np.arange(65536) * 240 / 65536

        def spectrum(lines, wave=0.0):
            heights = rng.normal(0, 100, len(shifts)) + wave * np.sin(shifts)
            return sum((h / (1 + ((shifts - p) / 0.01) ** 2) for p, h in lines), heights)

        def found(lines, pulse="zgpg30", wave=0.0):
            return [round(p) for p, _ in downward_lines(shifts, spectrum(lines, wave), pulse)]
        apt = [(130, 9000), (60, 9000), (140, -8000), (30, -6000)]
        self.assertEqual(found(apt), [140, 30])
        self.assertEqual(found(apt, "dept90"), [])
        self.assertEqual(found(apt[:3]), [])  # one line alone may be a spur
        self.assertEqual(found(apt[:3], "jmod"), [140])
        self.assertEqual(found([(130, 9000), (60, 9000), (130.05, -8000), (60.05, -8000)]), [])  # wrong phase
        self.assertEqual(found([(130, 9000), (60, 9000)], "jmod", 4000), [])  # wavy baseline

        clean = [(130, 900000), (60, 900000), (140, -8000), (30, -6000)]  # tiny against the picked lines
        self.assertEqual(len(downward_lines(shifts, spectrum(clean), "jmod", [130.0, 60.0])), 0)

        self.assertEqual(without_tiny([(60, 90.0), (56, 70.0), (54, -1.0), (30, -5.0), (77, -900.0), (20, None)], {77}),
                         [(60, 90.0), (56, 70.0), (30, -5.0), (77, -900.0), (20, None)])

        heights = spectrum(apt).astype("<i4")
        files = {"a/1_13c/pdata/1/1r": heights.tobytes(),
                 "a/1_13c/pdata/1/procs": b"##$BYTORDP= 0\n##$DTYPP= 0\n##$NC_proc= 1\n##$OFFSET= 220\n##$SF= 100\n##$SW_p= 24000\n"}
        result = {"nucleus": "13C", "pulse_sequence": "jmod", "peaks": [131.0, 61.0], "intensities": [18000.0, 18000.0], "added": 1.0}
        add_downward(result, ["a/1_13c/pdata/1/1i", *files], files.get)
        self.assertEqual([round(p) for p in result["peaks"]], [141, 131, 61, 31])
        self.assertLess(result["intensities"][0], -14000)
        result.update(peaks=[141.02, 131.0, 61.0, 31.3], intensities=[-9.0, 18000.0, 18000.0, 7.0], marked=[31.3])
        add_downward(result, list(files), files.get)  # nmr-cli has listed one of them, and marked the other
        self.assertEqual(result["peaks"], [141.02, 131.0, 61.0, 31.3])
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "pdata/1").mkdir(parents=True)
            for name, content in files.items():
                (Path(folder) / "pdata/1" / Path(name).name).write_bytes(content)
            self.assertEqual([round(p) for p in with_downward([130.0, 60.0], Path(folder), "jmod")], [140, 130, 60, 30])

    def test_peaks_come_from_a_new_bag(self):
        objects = self.s3.objects("b")

        def viewer(folder, nucleus, deltas, filters=(), file="acqus"):
            signals = [{"signals": [{"delta": d, "kind": kind}]} for d, kind in deltas]
            return {"info": {"nucleus": nucleus, "dimension": 1, "isFt": True, "solvent": "CDCl3", "originFrequency": 100.0},
                    "selector": {"files": [f"anisole/{folder}/{file}"]}, "ranges": {"values": signals},
                    "filters": [{"name": "shiftX", "value": {"shift": s}} for s in filters]}
        carbon = [(d, "signal") for d in (159.6, 129.4, 120.6, 113.9, 55.0, 41.0)] + [(77.2, "nmrSolvent"), (90.0, "nmrSolvent")]
        spectra = [viewer("7_13c", "13C", carbon, [-1.4]), viewer("9_1h", "1H", [(7.0, "signal")]), viewer("10_1h", "1H", [], file="a.jdx")]
        spectra[0]["ranges"]["values"][0]["signals"][0]["peaks"] = [{"y": 2.0}, {"y": -5.0}]
        cross = {"x": {"delta": 55.0}, "y": {"delta": 3.8}, "peaks": [{"z": -4.0}]}
        spectra.append({"info": {"nucleus": ["13C", "1H"], "dimension": 2, "experiment": "hsqc"},
                        "selector": {"files": ["anisole/8_hsqc/ser"]}, "zones": {"values": [{"signals": [cross]}]}})
        pair = {"x": {"delta": 3.8}, "y": {"delta": 7.0}}
        spectra += [{"info": {"nucleus": ["1H", "1H"], "dimension": 2, "experiment": kind}, "selector": {"files": [f"anisole/{kind}/ser"]},
                     "zones": {"values": [{"signals": [pair]}]}} for kind in ("cosy", "noesy")]
        objects["original/NAAAAAAAA/anonymise-report.json"] = json.dumps({"experiments": {"x.zip: x/7": "1", "x.zip: x/9": "2", "x.zip: x/a.jdx": "jcamp/1.jdx",
                                                                                          "x.zip: x/8": "left out"}}).encode()
        objects["standardised/NAAAAAAAA/data/anisole/nmrxiv-meta/NAAAAAAAA.nmrium"] = json.dumps({"nmriumState": {"data": {"spectra": spectra}}}).encode()

        def index(checksum):
            objects[run.BAGS] = f"id,bag_version,manifest_sha256,doubtful_phase\nNAAAAAAAA,4,{checksum},9_1h\n".encode()
        index("m")
        objects[SCALES] = (b"id,experiment,nucleus,add_ppm,certain,reason,evidence,stored_solvent,solvent\n"
                           b"NAAAAAAAA,1,13C,-1.4,yes,never calibrated,b,CDCl3,DMSO-d6\n")
        with tempfile.TemporaryDirectory() as self.root:
            self.assertEqual(self.quickcheck(peaks_only=True), 0)
            self.assertNotIn(run.RESULTS, objects)
            stored = json.loads(objects["quickcheck/peaks/NAAAAAAAA.json"])
            self.assertEqual([(s["name"], s.get("added"), s.get("doubtful_phase")) for s in stored["spectra"]],
                             [("NAAAAAAAA/1", -1.4, None), ("NAAAAAAAA/2", 0.0, True), ("1", None, None)])
            self.assertEqual(stored["spectra"][0]["intensities"][:2], [-5.0, None])
            self.assertEqual([(c["bag_folder"], c["peaks"]) for c in stored["correlations"]], [("8_hsqc", [[3.8, 55.0, -4.0]]), ("cosy", [[3.8, 7.0, None]])])
            self.assertEqual(self.quickcheck(), 0)
            result = json.loads(objects[f"quickcheck/reports/{self.cid}.json"])["samples"][0]
            self.assertEqual((result["13C"]["moved"], result["13C"]["solvent"], result["13C"]["unexplained"]), (-1.4, "DMSO-d6", []))
            self.assertEqual(set(result["13C"]["solvent_peaks"]), {77.2, 90.0, 41.0})
            spectra[0]["ranges"]["values"].pop()
            objects["standardised/NAAAAAAAA/data/anisole/nmrxiv-meta/NAAAAAAAA.nmrium"] = json.dumps({"nmriumState": {"data": {"spectra": spectra}}}).encode()
            self.quickcheck(peaks_only=True)
            self.assertEqual(json.loads(objects["quickcheck/peaks/NAAAAAAAA.json"]), stored)
            index("n")  # the bag was rebuilt
            self.quickcheck(peaks_only=True)
            self.assertNotEqual(json.loads(objects["quickcheck/peaks/NAAAAAAAA.json"]), stored)

    def test_failed_reading_is_tried_again(self):
        self.picked = {"spectra": [], "problems": ["nmr-cli timed out"]}
        with tempfile.TemporaryDirectory() as self.root:
            self.assertEqual([self.quickcheck(), self.quickcheck()], [1, 1])


if __name__ == "__main__":
    unittest.main()
