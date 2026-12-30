"""What the tables expect for a compound without itself and its papers."""
import sqlite3
import tempfile
import unittest
from pathlib import Path

import pytest

pytest.importorskip("rdkit")
pytest.importorskip("duckdb")

from app.modules.hose import leave_out
from app.modules.hose.cumulative import Sources

CODE = "C-4;HHHC/{}//////"


class LeavingOut(unittest.TestCase):
    def test_quantiles_without_some_values(self):
        quantile = leave_out.without([1.0, 2.0, 2.0, 5.0, 9.0], [2.0, 9.0])
        self.assertEqual([quantile(x) for x in (0, 0.25, 0.5, 1)], [1.0, 1.5, 2.0, 5.0])
        self.assertEqual(leave_out.without([1.0, 2.0], [])(0.5), 1.5)
        self.assertIsNone(leave_out.without([2.0, 2.0], [2.0, 2.0]))

    def test_neither_the_compound_nor_its_paper_speaks_for_it(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            db = sqlite3.connect(folder / "corpus.sqlt")
            db.executescript("""create table compounds (compound_id text, skeleton text);
                create table atoms (compound_id text, atom integer, hydrogens integer, code_3d text, code_2d text);
                create table shifts (nucleus text, skeleton text, code_3d text, code_2d text, shift real, flag text);""")
            db.execute("insert into compounds values ('C1', 'A')")
            db.execute("insert into atoms values ('C1', 0, 3, ?, ?)", (CODE.format("CC"), CODE.format("CC")))
            for skeleton, second, shift, flag in (("A", "CC", 10.0, ""), ("B", "CC", 11.0, ""), ("C", "CC", 20.0, "far"), ("D", "OO", 30.0, "")):
                db.execute("insert into shifts values ('13C', ?, ?, ?, ?, ?)", (skeleton, CODE.format(second), CODE.format(second), shift, flag))
            db.commit()
            db.close()

            def expected(papers):
                leave_out.predict(folder / "corpus.sqlt", Sources(None), folder, papers, {})
                return sqlite3.connect(folder / leave_out.DATABASE).execute("select shift, spheres, compounds, nucleus from expected").fetchall()

            self.assertEqual(expected([]), [(11.0, 6, 1, "13C")])
            self.assertEqual(expected([{"A", "B"}]), [(30.0, 1, 1, "13C")])


if __name__ == "__main__":
    unittest.main()
