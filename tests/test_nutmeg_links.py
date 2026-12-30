"""Which compounds Nutmeg has calculated, with a stand-in for its list."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

from app.modules import nutmeg_links
from app.modules.dataset_browser import FolderStore, create_app

ACETONE, ETHANOL = "CSCPPACGZOOCGX-UHFFFAOYSA-N", "LFQSCWFLJHTTHZ-UHFFFAOYSA-N"


def job(number, smiles="CC(C)=O", solvent="chcl3", preset="pbe0", status="complete", day="01"):
    return {"smiles": smiles, "job_id": number, "solvent": solvent, "preset": preset, "status": status, "created_at": f"2026-12-{day}", "owner_id": "secret"}


JOBS = [job("newer", day="05"), job("older", day="02"), job("other", solvent="dmso", preset="b3lyp"), job("runs1", "CCO", status="running"),
        job("../../x", "CCO"), job("bad1", "C(")]


def ask(url):
    start = int(url.rsplit("=", 1)[1]) // nutmeg_links.PAGE * 4  # four jobs in each answer
    return {"total": len(JOBS), "results": JOBS[start:start + 4]}


class NutmegTest(unittest.TestCase):
    def test_the_newest_finished_job_for_each_solvent_and_method(self):
        found = nutmeg_links.finished("https://n", ask)
        self.assertEqual(list(found), [ACETONE])
        self.assertEqual(sorted(found[ACETONE], key=lambda j: j["job"]),
                         [{"job": "newer", "solvent": "CDCl3", "method": "PBE0"}, {"job": "other", "solvent": "DMSO-d6", "method": "B3LYP"}])

    def test_keeps_the_last_list_while_nutmeg_does_not_answer(self):
        known = nutmeg_links.Finished("https://n/", ask)
        known.read()
        known.ask = mock.Mock(side_effect=OSError)
        with contextlib.redirect_stderr(io.StringIO()):
            known.read()
        self.assertEqual((list(known.jobs), known.version), ([ACETONE], 1))

    def test_leaves_out_compounds_that_the_key_does_not_tell_apart(self):
        rows = [{"compound_id": "C1", "inchikey": ACETONE}, {"compound_id": "C2", "inchikey": ACETONE, "stereo": "Rp"}, {"compound_id": "C3", "inchikey": ETHANOL},
                {"compound_id": "C4", "inchikey": ""}]
        self.assertEqual(list(nutmeg_links.matching(rows, {ACETONE: [1]})), ["C1"])

    def test_browser(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "original").mkdir()
            (root / "index.html").write_text("app")
            (root / "original/compounds.csv").write_text(f"compound_id,inchikey\nC2345678A,{ACETONE}\n")
            with mock.patch.object(nutmeg_links.Finished, "now", lambda self: (1, {ACETONE: [{"job": "newer"}]}) if self.url else (0, {})):
                for url, found in (("https://n", {"C2345678A": [{"job": "newer"}]}), ("", {}), ("javascript:x", {})):
                    client = TestClient(create_app(FolderStore(root), "", root, nutmeg=url), base_url="http://localhost:8765")
                    self.assertEqual(client.get("/api/nutmeg").json(), found)
                    self.assertEqual(client.get("/api/settings").json()["nutmeg"], "https://n" if found else "")


if __name__ == "__main__":
    unittest.main()
