"""New compounds in an unpacked HOSE table, without Java and CSP5."""
import argparse
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pytest

pytest.importorskip("rdkit")
pytest.importorskip("numpy")

from rdkit import Chem

from app.modules.dataset.common import UsageError
from app.modules.dataset.compounds import COMPOUNDS, LINKS
from app.modules.dataset.tables import table_bytes
from app.modules.hose import build, csp5, extend, registry
from app.modules.quickcheck.bucket_peaks import PEAKS
from tests.test_dataset_import import FakeS3
from tests.test_hose import fake_codes


def compound(cid, smiles):
    mol = Chem.MolFromSmiles(smiles)
    return {"compound_id": cid, "name": cid, "smiles": smiles, "inchi": Chem.MolToInchi(mol), "inchikey": Chem.MolToInchiKey(mol), "stereo": "", "review": ""}


class Extend(unittest.TestCase):
    def test_only_new_compounds_are_added(self):
        rows = [compound("C1", "CCO"), compound("C2", "CC(C)=O"), compound("C3", "CCN")]
        links = [{"sample_id": "N1", "compound_id": "C1"}, {"sample_id": "N2", "compound_id": "C2"}, {"sample_id": "N3", "compound_id": "C3"}]
        s3, predictions = FakeS3(), mock.Mock()
        s3.put_object(Bucket="b", Key=COMPOUNDS, Body=table_bytes(rows, list(rows[0])))
        s3.put_object(Bucket="b", Key=LINKS, Body=table_bytes(links, list(links[0])))
        s3.put_object(Bucket="b", Key=f"{PEAKS}N2.json", Body=json.dumps({"spectra": [{"solvent": "DMSO"}, {"solvent": "DMSO"}]}).encode())
        with tempfile.TemporaryDirectory() as folder:
            a = argparse.Namespace(bucket="b", root=folder, jobs=1)
            with self.assertRaises(UsageError):
                extend.extend(a, None, s3, predictions)
            with sqlite3.connect(Path(folder) / build.DATABASE) as db:
                db.executescript(build.SCHEMA + registry.SCHEMA)
                db.execute("insert into compounds (compound_id, molregno) values ('C1', 1)")
            with mock.patch.object(build, "make_codes", fake_codes):
                extend.extend(a, None, s3, predictions)
                wanted = {("CC(C)=O", "dmso-d6"), ("CCN", csp5.UNKNOWN)}
                self.assertEqual(predictions.add.call_args.args[0], wanted)
                predictions.reset_mock()
                extend.extend(a, None, s3, predictions)
            self.assertEqual(predictions.add.call_args.args[0], wanted)  # again, in case the first run was interrupted; known ones are skipped
            with sqlite3.connect(Path(folder) / build.DATABASE) as db:
                self.assertEqual(db.execute("select compound_id, molregno from compounds order by 1").fetchall(), [("C1", 1), ("C2", None), ("C3", None)])
                self.assertEqual(db.execute("select compound_id, atom, equivalents, hydrogens from atoms order by 1, 2").fetchall(),
                                 [("C2", 0, 2, 3), ("C2", 1, 1, 0), ("C2", 2, 2, 3), ("C3", 0, 1, 3), ("C3", 1, 1, 2)])


if __name__ == "__main__":
    unittest.main()
