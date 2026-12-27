"""Which spectra of a sample the list of scale corrections moves."""

import tempfile
import unittest
from pathlib import Path

from app.modules.dataset.scales import WRONG_LOCK, shifts_for


def row(experiment, nucleus, add, certain="yes", reason="never calibrated", sf="100.61", solvent="CDCl3"):
    return {"id": "N", "experiment": experiment, "nucleus": nucleus, "add_ppm": str(add), "certain": certain, "reason": reason,
            "stored_sf": sf, "solvent": solvent}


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
        return shifts_for(list(rows), self.folders, self.twod, self.payload)

    def test_a_2d_spectrum_with_the_same_zero_moves_too(self):
        hints, doubtful = self.shifts(row("2", "13C", -0.5))
        self.assertEqual(hints["2_13c"], {"shift": {"13C": -0.5}, "solvent": "CDCl3"})
        self.assertEqual(hints["3_hsqc"], {"shift": {"13C": -0.5}})
        self.assertEqual(doubtful, [])
        self.assertNotIn("3_hsqc", self.shifts(row("2", "13C", -0.5, sf="100.62"))[0])

    def test_uncertain_rows_move_nothing(self):
        self.assertEqual(self.shifts(row("2", "13C", -0.5, certain="no")), ({}, ["2_13c"]))

    def test_after_a_wrong_lock_a_2d_spectrum_moves_only_with_both_nuclei(self):
        carbon, proton = row("2", "13C", -4.4, reason=WRONG_LOCK), row("1", "1H", -5.3, reason=WRONG_LOCK)
        hints, doubtful = self.shifts(carbon)
        self.assertNotIn("3_hsqc", hints)
        self.assertEqual(doubtful, ["3_hsqc"])
        self.assertEqual(self.shifts(carbon, proton)[0]["3_hsqc"], {"shift": {"1H": -5.3, "13C": -4.4}})


if __name__ == "__main__":
    unittest.main()
