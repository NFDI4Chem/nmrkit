"""Which spectra of a sample the list of scale corrections moves."""

import shutil
import tempfile
import unittest
from pathlib import Path

from app.modules.dataset.scales import WRONG_LOCK, shifts_for


def row(experiment, nucleus, add, certain="yes", reason="never calibrated", sf="100.61", solvent="CDCl3"):
    return {"id": "N", "experiment": experiment, "nucleus": nucleus, "add_ppm": str(add), "certain": certain, "reason": reason,
            "stored_sf": sf, "bf1": "", "solvent": solvent}


class Scales(unittest.TestCase):
    folders = {"1": "1_1h", "2": "2_13c", "3": "3_hsqc"}
    twod = {"3_hsqc": ["1H", "13C"]}

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.payload = Path(tmp.name)
        folder = self.payload / "3_hsqc/pdata/1"
        folder.mkdir(parents=True)
        (folder / "procs").write_text("##$SF= 400.1\n")
        (folder / "proc2s").write_text("##$SF= 100.61\n")

    def shifts(self, *rows):
        return shifts_for(list(rows), self.folders, self.twod, self.payload, {"1_1h": "1H", "2_13c": "13C"})

    def test_a_2d_spectrum_of_the_same_magnet_moves_too(self):
        hints, doubtful = self.shifts(row("2", "13C", -0.5))
        self.assertEqual(hints["2_13c"], {"shift": {"13C": -0.5}, "solvent": "CDCl3"})
        self.assertEqual(hints["3_hsqc"], {"shift": {"13C": -0.5}})
        self.assertEqual(doubtful, [])
        # 1 ppm between the two zeros
        self.assertEqual(self.shifts(row("2", "13C", -0.5, sf="100.60989939"))[0]["3_hsqc"], {"shift": {"13C": 0.5}})
        self.assertEqual(self.shifts(row("2", "13C", -1, sf="100.60989939"))[0].get("3_hsqc"), None)
        self.assertEqual(self.shifts(row("2", "13C", -0.5, sf="125.76"))[1], ["3_hsqc"])  # another magnet

    def test_a_2d_spectrum_follows_only_the_1d_in_its_solvent(self):
        (self.payload / "2_13c").mkdir()
        (self.payload / "2_13c/acqus").write_text("##$SOLVENT= <DMSO>\n")
        (self.payload / "3_hsqc/acqus").write_text("##$SOLVENT= <CDCl3>\n")
        self.assertEqual(list(self.shifts(row("2", "13C", -0.5))[0]), ["2_13c"])
        (self.payload / "3_hsqc/acqus").write_text("##$SOLVENT= <DMSO>\n")
        self.assertEqual(self.shifts(row("2", "13C", -0.5))[0]["3_hsqc"], {"shift": {"13C": -0.5}})

    def test_the_default_zero_is_off_by_the_same_on_another_magnet(self):
        (self.payload / "3_hsqc/acqu2s").write_text("##$BF1= 100.61\n")
        self.assertEqual(self.shifts(row("2", "13C", 1.4, sf="201.2")), ({"2_13c": {"shift": {"13C": 1.4}, "solvent": "CDCl3"},
                                                                          "3_hsqc": {"shift": {"13C": 1.4}}}, []))
        self.assertEqual(self.shifts(row("2", "13C", 1.4, sf="201.2", reason="other"))[1], ["3_hsqc"])

    def test_a_raw_2d_spectrum_has_its_zero_at_the_base_frequency(self):
        folder = self.payload / "3_hsqc"
        shutil.rmtree(folder / "pdata")
        (folder / "acqus").write_text("##$BF1= 400.1\n")
        (folder / "acqu2s").write_text("##$BF1= 100.61\n")
        self.assertEqual(self.shifts({**row("2", "13C", 1.4, sf=""), "bf1": "100.61"})[0]["3_hsqc"], {"shift": {"13C": 1.4}})

    def test_a_2d_spectrum_with_another_zero_moves_to_the_1d_without_a_row(self):
        for file, base in (("acqus", "400.1"), ("acqu2s", "100.61")):
            (self.payload / "3_hsqc" / file).write_text(f"##$BF1= {base}\n")
        for name, zero in (("2_13c", "100.61027163"), ("1_1h", "400.100008")):  # 2.7 ppm above, and 0.02 ppm
            folder = self.payload / name / "pdata/1"
            folder.mkdir(parents=True)
            (folder / "procs").write_text(f"##$SF= {zero}\n")
        self.assertEqual(self.shifts(), ({"3_hsqc": {"shift": {"13C": -2.7}}}, []))
        self.assertEqual(self.shifts(row("2", "13C", -0.5, certain="no")), ({}, ["2_13c"]))
        (folder / "procs").write_text("##$SF= 400.10004\n")
        self.assertEqual(self.shifts()[0]["3_hsqc"], {"shift": {"1H": -0.1, "13C": -2.7}})
        (folder / "procs").write_text("##$SF= 400.1008\n")  # 2 ppm: hardly the same tube
        self.assertEqual(self.shifts()[0]["3_hsqc"], {"shift": {"13C": -2.7}})
        (folder / "procs").write_text("##$SF= 400.10004\n")
        # a zero that somebody set stays
        (self.payload / "3_hsqc/acqu2s").write_text("##$BF1= 100.611\n")
        self.assertEqual(self.shifts()[0]["3_hsqc"], {"shift": {"1H": -0.1}})

    def test_each_axis_of_a_cosy_moves_by_its_own_zero(self):
        for name, files in {"1_1h": {"pdata/1/procs": "SF= 400.1"},
                            "4_cosy": {"pdata/1/procs": "SF= 400.1", "pdata/1/proc2s": "SF= 400.10008",
                                       "acqus": "BF1= 400.10004", "acqu2s": "BF1= 400.10008\n##$SFO1= 400.102"}}.items():
            for file, text in files.items():
                (self.payload / name / file).parent.mkdir(parents=True, exist_ok=True)
                (self.payload / name / file).write_text(f"##${text}\n")
        self.twod = {"4_cosy": ["1H", "1H"]}
        self.assertEqual(self.shifts(), ({"4_cosy": {"shift": {"F1": 0.2}}}, []))
        # the second axis of a J spectrum holds couplings and never moves
        (self.payload / "4_cosy/acqu2s").write_text("##$BF1= 400.1\n##$SFO1= 400.10008\n")
        self.assertEqual(self.shifts(), ({}, []))
        (self.payload / "4_cosy/pdata/1/procs").write_text("##$SF= 400.10004\n")
        self.assertEqual(self.shifts(), ({"4_cosy": {"shift": {"1H": 0.1, "F1": 0}}}, []))

    def test_uncertain_rows_move_nothing(self):
        self.assertEqual(self.shifts(row("2", "13C", -0.5, certain="no")), ({}, ["2_13c"]))

    def test_after_a_wrong_lock_a_2d_spectrum_moves_only_with_both_nuclei(self):
        carbon, proton = row("2", "13C", -4.4, reason=WRONG_LOCK), row("1", "1H", -5.3, reason=WRONG_LOCK, sf="400.1")
        hints, doubtful = self.shifts(carbon)
        self.assertNotIn("3_hsqc", hints)
        self.assertEqual(doubtful, ["3_hsqc"])
        self.assertEqual(self.shifts(carbon, proton)[0]["3_hsqc"], {"shift": {"1H": -5.3, "13C": -4.4}})


if __name__ == "__main__":
    unittest.main()
