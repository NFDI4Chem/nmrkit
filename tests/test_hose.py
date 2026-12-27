"""HOSE code table, assignments and registry, tested on made-up shifts, without Java."""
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
from rdkit.Chem import AllChem

from app.modules.dataset import compounds, registry as dataset_registry
from app.modules.dataset.tables import read_table, table_bytes
from app.modules.hose import assignments, build, codes, cumulative, diversity, predict, scales, table
from app.modules.hose.automatic import match_sample
from app.modules.hose.structures import number, overlay
from tests.test_dataset_import import FakeS3

ETHANOL = "CCO"
L_ALANINE, D_ALANINE = "C[C@H](N)C(=O)O", "C[C@@H](N)C(=O)O"


def block(smiles):
    mol = Chem.MolFromSmiles(smiles)
    AllChem.Compute2DCoords(mol)
    return Chem.MolToMolBlock(mol)


def sdf(smiles, **fields):
    return block(smiles) + "".join(f">  <{k.replace('__', '.')}> \n{v}\n\n" for k, v in fields.items()) + "$$$$\n"


def fake_codes(structures, jobs):
    """Stand-in for the Java generators: the surroundings from RDKit, cut into spheres."""
    for key, smiles in structures:
        mol = Chem.MolFromSmiles(smiles)
        found = {}
        for atom in mol.GetAtoms():
            if atom.GetAtomicNum() == 6:
                spheres = []
                for radius in range(1, codes.SPHERES + 1):
                    bonds = Chem.FindAtomEnvironmentOfRadiusN(mol, radius, atom.GetIdx())
                    spheres.append(str(len(bonds)) + "".join(sorted(mol.GetBondWithIdx(b).GetOtherAtom(atom).GetSymbol()
                                                                    for b in bonds if atom.GetIdx() in
                                                                    (mol.GetBondWithIdx(b).GetBeginAtomIdx(), mol.GetBondWithIdx(b).GetEndAtomIdx()))))
                code = "C-4;" + "/".join(spheres)
                found[atom.GetIdx()] = (code, code)
        yield key, found


class Codes(unittest.TestCase):
    def test_cutting(self):
        self.assertEqual(codes.cut("C-4;HHC(=OO/,H)A/B", 2), "C-4;HHC/=OO")
        self.assertEqual(codes.cut("C-4;HHHH", 3), "C-4;HHHH//")
        full = codes.cut("C-4;HHC(=OO/,H)A/B", 6)
        self.assertEqual(codes.cut(full, 2), codes.cut("C-4;HHC(=OO/,H)A/B", 2))

    def test_mirror_images(self):
        self.assertEqual(Chem.MolToSmiles(codes.mirror(Chem.MolFromSmiles(L_ALANINE))), Chem.CanonSmiles(D_ALANINE))
        self.assertIsNone(codes.mirror(Chem.MolFromSmiles(ETHANOL)))


class Assignments(unittest.TestCase):
    def test_mestrenova_export(self):
        text = sdf(ETHANOL, SOLVENT="CDCl3", CHEMICAL_SHIFTS__13C="1,18.10\n2,57.80", CHEMICAL_SHIFTS__1H="1,1.20,0.01\n2a,3.70\n2b,3.60\n3,2.5")
        found, = assignments.read_sdf(text.replace("\n", "\r\n"))
        self.assertEqual((found.kind, found.solvent), ("MestReNova export", "CDCl3"))
        self.assertEqual(found.shifts, [(0, "13C", 18.1), (1, "13C", 57.8), (0, "1H", 1.2), (1, "1H", 3.7), (1, "1H", 3.6)])  # not O-H

    def test_nmredata(self):
        lines = "a, 18.1, 1\\\nHa, 1.2, H1\\\nb, 57.8, 2\\\nc, 3.6-3.7, H2\\\nd, 30.5\\\ne, 9999, 1\\"
        found, = assignments.read_sdf(sdf(ETHANOL, NMREDATA_SOLVENT="CDCl3\\", NMREDATA_ASSIGNMENT=lines))
        self.assertEqual((found.solvent, found.shifts), ("CDCl3", [(0, "13C", 18.1), (0, "1H", 1.2), (1, "13C", 57.8)]))

    def test_nmredata_on_drawn_hydrogens(self):
        mol = Chem.AddHs(Chem.MolFromSmiles(ETHANOL))
        AllChem.Compute2DCoords(mol)
        text = Chem.MolToMolBlock(mol) + ">  <NMREDATA_ASSIGNMENT>\ns0, 1.2, 4, 5, 6\\\ns1, 3.7, 7\\\ns2, 2.6, 9\\\n\n$$$$\n"
        self.assertEqual(set(assignments.read_sdf(text)[0].shifts), {(0, "1H", 1.2), (1, "1H", 3.7)})

    def test_nmrshiftdb2_leaves_out_calculated_spectra(self):
        text = sdf(ETHANOL, **{"Spectrum 13C 0": "18.1;0.0Q;0|57.8;0.0T;1|", "Spectrum 13C 1": "20.0;0.0Q;0|", "Spectrum 1H 2": "1.2;0.0;0|",
                               "Solvent": "0:Chloroform-D1 (CDCl3) 1:Unreported 2:Unknown", "NMRProgram": "1:Gaussian"})
        (molfile, data), = assignments.records(text)
        carbon, proton = assignments.nmrshiftdb2_entry(molfile, data)
        self.assertEqual((carbon.solvent, carbon.shifts), ("Chloroform-D1 (CDCl3)", [(0, "13C", 18.1), (1, "13C", 57.8)]))
        self.assertEqual((proton.solvent, proton.shifts), ("", [(0, "1H", 1.2)]))

    def test_other_drawings_get_the_numbers_of_the_compound(self):
        compound, _ = number(Chem.MolFromSmiles("CCOC(C)=O"))
        drawn = Chem.MolFromSmiles("O=C(OCC)C")
        atoms = overlay(drawn, compound)
        for old, new in atoms.items():
            self.assertEqual(drawn.GetAtomWithIdx(old).GetTotalNumHs(), compound.mol.GetAtomWithIdx(new).GetTotalNumHs())
        self.assertIsNone(overlay(Chem.MolFromSmiles("CCOCC=O"), compound))


class Lookup(unittest.TestCase):
    def setUp(self):
        near, far = "C-4;C/O/N/C/C/C", "C-4;C/O/S/C/C/C"
        self.near, self.far = (near, near), (far, far)
        self.table = table.of([("x", "A", self.near, "13C", 10.0), ("x", "A", self.near, "13C", 12.0), ("x", "B", self.near, "13C", 20.0),
                               ("x", "C", self.far, "13C", 40.0)])

    def test_a_constitution_counts_once(self):
        p = self.table.predict("13C", self.near)
        self.assertEqual((p.shift, p.low, p.high, p.spheres, p.kind, p.compounds), (15.5, 11.0, 20.0, 6, "3D", 2))

    def test_own_values_can_be_left_out(self):
        self.assertEqual(self.table.predict("13C", self.near, without="A").shift, 20.0)
        p = self.table.predict("13C", self.far, without="C")  # nothing left for this code, so two spheres have to do
        self.assertEqual((p.shift, p.spheres), (15.5, 2))
        self.assertIsNone(self.table.predict("1H", self.near))

    def test_3d_codes_come_first(self):
        t = table.of([("x", "A", ("C-4;@", "C-4;"), "13C", 10.0), ("x", "B", ("C-4;", "C-4;"), "13C", 20.0)])
        self.assertEqual((t.predict("13C", ("C-4;@", "C-4;")).shift, t.predict("13C", ("C-4;|", "C-4;")).shift), (10.0, 15.0))

    def test_stored_table_gives_the_same(self):
        db = sqlite3.connect(":memory:")
        build.write_lookup(db, {"all": self.table})
        for pair in (self.near, self.far, ("C-4;C/O/P///", "C-4;C/O/P///")):
            self.assertEqual(table.StoredTable(db).predict("13C", pair), self.table.predict("13C", pair))


class Automatic(unittest.TestCase):
    def test_only_clear_matches_are_used(self):
        structure, _ = number(Chem.MolFromSmiles("CCOC(C)=O"))
        (_, found), = fake_codes([("", structure.smiles)], 1)
        shifts = dict(zip(sorted(found), (14.2, 60.4, 171.1, 21.0)))
        known = table.of([("x", "other", found[a], "13C", ppm) for a, ppm in shifts.items()])
        spectrum = {"nucleus": "13C", "solvent": "CDCl3", "experiment": "1d", "pulse_sequence": "", "frequency": 100.0,
                    "peaks": [171.0, 77.16, 60.3, 21.1, 14.1]}
        matched = match_sample(structure, found, [spectrum], known)
        self.assertEqual({a: ppm for a, _, ppm, _ in matched}, dict(zip(sorted(found), (14.1, 60.3, 171.0, 21.1))))
        self.assertEqual(match_sample(structure, found, [{**spectrum, "peaks": [210.0, 130.0, 120.0, 110.0]}], known), [])


class Diversity(unittest.TestCase):
    def test_groups_and_surroundings(self):
        mols = [Chem.MolFromSmiles(s) for s in ("CCCCCCCCO", "CCCCCCCCCO", "c1ccccc1C(=O)N")]
        rows, _ = diversity.compounds(mols)
        self.assertEqual(rows[0]["group"], rows[1]["group"])
        self.assertNotEqual(rows[0]["group"], rows[2]["group"])
        self.assertEqual((rows[0]["nearest"], rows[2]["scaffold"], rows[0]["scaffold"]), (1, "c1ccccc1", ""))
        found = {"a": {0: ("C-4;X", "C-4;X")}, "b": {0: ("C-4;X", "C-4;X"), 1: ("C-4;Y", "C-4;Y")}}
        self.assertEqual(diversity.own_environments(found, {"a": "1", "b": "2"}), {"a": (1, 0), "b": (2, 1)})
        first = diversity.environments(found, {"a": "1", "b": "2"}, {("3D", 1, "C-4;X")})[0]
        self.assertEqual((first["atoms"], first["codes"], first["in_one_compound"], first["not_in_reference"]), (3, 2, 1, 1))


class Registry(unittest.TestCase):
    def test_large_compounds_are_kept(self):
        self.assertEqual(build.of_compound({"smiles": "C" * 150, "inchi": "", "inchikey": ""}).mol.GetNumAtoms(), 150)

    def test_isomers_with_one_structure_keep_their_own_number(self):
        pytest.importorskip("lwreg")
        rows = [{"compound_id": c, "name": c, "inchikey": "K", "inchi": "", "smiles": ETHANOL, "stereo": s} for c, s in (("C1", "Rp"), ("C2", "Sp"), ("C3", "rac"))]
        with tempfile.TemporaryDirectory() as root:
            db, numbers, refused = build.registry.register(Path(root) / "r.sqlt", [(r, build.of_compound(r)) for r in rows])
            self.assertEqual((len(set(numbers.values())), refused), (3, []))
            self.assertEqual(db.execute("select stereo from compounds order by compound_id").fetchall(), [("Rp",), ("Sp",), ("rac",)])
            db.close()


class Build(unittest.TestCase):
    def setUp(self):
        pytest.importorskip("lwreg")
        self.s3 = FakeS3()
        rows = []
        for sid, name, smiles in (("NAAAAAAAA", "ethanol", ETHANOL), ("NBBBBBBBB", "L-alanine", L_ALANINE), ("NCCCCCCCC", "D-alanine", D_ALANINE)):
            mol = Chem.MolFromSmiles(smiles)
            rows.append({"id": sid, "source": "made-up", "compound_name": name, "smiles": smiles, "inchi": Chem.MolToInchi(mol),
                         "inchikey": Chem.MolToInchiKey(mol), "anonymised": "clean", "content_sha256": sid})
        self.s3.objects("b")[compounds.INDEX] = table_bytes(rows, dataset_registry.INDEX_COLUMNS)
        compounds.run(argparse.Namespace(bucket="b", look_up=False), {}, self.s3)
        self.s3.objects("b")["original/NAAAAAAAA/files/x.sdf"] = sdf(ETHANOL, CHEMICAL_SHIFTS__13C="1,18.10\n2,57.80").encode()

    def test_build_and_predict(self):
        with tempfile.TemporaryDirectory() as root, mock.patch.object(build, "make_codes", fake_codes), \
                mock.patch.object(predict, "make_codes", fake_codes):
            a = argparse.Namespace(bucket="b", root=root, upload=False, jobs=1, nmrshiftdb2=None, without_nmrshiftdb2=True)
            self.assertEqual(build.build(a, {}, self.s3), 0)
            db = sqlite3.connect(Path(root) / build.DATABASE)
            ids = {c["name"]: c["compound_id"] for c in read_table(self.s3, "b", compounds.COMPOUNDS)[0]}
            numbers = dict(db.execute("select compound_id, molregno from compounds"))
            self.assertEqual(set(numbers), set(ids.values()))
            self.assertNotEqual(numbers[ids["L-alanine"]], numbers[ids["D-alanine"]])
            self.assertEqual(db.execute("select count(*) from hashes").fetchone()[0], 3)  # lwreg's own table
            self.assertEqual(db.execute("select origin, compound_id, shift from shifts order by shift").fetchall(),
                             [("author", ids["ethanol"], 18.1), ("author", ids["ethanol"], 57.8)])
            from lwreg.utils import query, retrieve

            config = build.registry.configuration(Path(root) / build.DATABASE)  # as /registration does with REGISTRATION_FILE
            self.assertIn(numbers[ids["L-alanine"]], query(smiles=L_ALANINE, config=config))
            self.assertNotIn(numbers[ids["D-alanine"]], query(smiles=L_ALANINE, config=config))
            self.assertEqual(len(retrieve(ids=list(numbers.values()), config=config)), 3)
            result = predict.spectrum("OCC", table.StoredTable(db, "dataset"))
            self.assertTrue(result["predicted"])
            self.assertEqual([(s["shift"], s["multiplicity"], s["spheres"]) for s in result["signals"]["13C"]], [(57.8, "t", 6), (18.1, "q", 6)])
            self.assertEqual(json.loads((Path(root) / "summary.json").read_text())["compounds_with_shifts"], 1)
            db.close()


class Scale(unittest.TestCase):
    def spectrum(self, name, peaks, solvent="CDCl3", nucleus="13C", sequence="zgpg30"):
        return {"name": name, "peaks": peaks, "solvent": solvent, "nucleus": nucleus, "experiment": "1d", "pulse_sequence": sequence, "frequency": 100.0}

    def test_names_of_nmr_cli(self):
        self.assertEqual([scales.experiment("N1", n) for n in ("N1/2", "4.jdf", "2")], ["2", "jeol/4.jdf", "jcamp/2.jdx"])

    def test_each_spectrum_is_moved_once(self):
        row = {"id": "N1", "nucleus": "13C", "solvent": ""}
        s = scales.Scales([{**row, "experiment": "1", "add_ppm": "-2.66", "certain": "yes"},
                           {**row, "experiment": "2", "add_ppm": "5", "certain": "no"},
                           {**row, "experiment": "6", "add_ppm": "-1.0", "certain": "yes"}], [{"id": "N1", "experiment": "3", "also_in": "N2"}])
        solvent = [78.48, 78.16, 77.84]  # CDCl3, 1 ppm too high
        kept = s.apply("N1", [self.spectrum("N1/1", [100.0], "D2O"), self.spectrum("N1/2", [100.0]), self.spectrum("N1/3", [100.0]),
                              self.spectrum("N1/4", [100.0], "D2O"), self.spectrum("N1/5", [*solvent, 30.0]),
                              self.spectrum("N1/6", [*solvent, 30.0]), self.spectrum("N1/7", [30.0], sequence="dept135"),
                              self.spectrum("N1/8", [7.0], nucleus="1H")])
        self.assertEqual({k["name"][3:]: k["peaks"][-1] for k in kept}, {"1": 97.34, "5": 29.0, "6": 29.0, "7": 29.0, "8": 7.0})


class Cumulative(unittest.TestCase):
    A, B = "C-4;CO/C/N//,/", "C-4;CO/C/F//,/"  # the same for two spheres

    def test_sql_cuts_codes_as_python_does(self):
        duckdb = pytest.importorskip("duckdb")
        code = codes.cut("C-4;C,O(,C/=O,,)N/", 6)
        for n in range(1, 7):
            self.assertEqual(duckdb.execute(f"select {cumulative.CUT.format(n)} from (select ? as code)", [code]).fetchone()[0], codes.cut(code, n))

    def test_coconut_is_used_only_where_it_knows_more(self):
        def made(spheres, origin):
            return table.Prediction(1.0, 1.0, 1.0, spheres, "2D", 1, 1.0, 1.0, origin)

        for measured, predicted, winner in ((3, 5, "coconut"), (3, 3, "measured"), (4, 6, "measured"), (None, 1, "coconut"), (2, None, "measured")):
            found = cumulative.choose(made(measured, "measured") if measured else None, made(predicted, "coconut") if predicted else None)
            self.assertEqual(found.origin, winner)

    def test_table(self):
        duckdb = pytest.importorskip("duckdb")
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            db = sqlite3.connect(root / "corpus.sqlt")
            build.write_lookup(db, {b: table.of([("x", "S1", (self.A, self.A), "13C", 20.0)]) for b in ("all", "dataset")})
            duckdb.execute(f"copy (select * from (values ('S1', '{self.A}', 30.0::float), ('S1', '{self.A}', 32.0::float), ('S2', '{self.B}', 40.02::float)) "
                           f"v(skeleton, code, shift)) to '{root / 'c.parquet'}' (format parquet)")
            rows = [dict(zip(cumulative.COLUMNS, r)) for r in cumulative.rows(root / "corpus.sqlt", root / "c.parquet", root)]
            found = {(r["kind"], r["spheres"], r["code"]): r for r in rows}
            both = found["2D", 1, "C-4;CO"]
            self.assertEqual((both["measured_shift"], both["dataset_compounds"], both["nmrshiftdb2_compounds"]), (20.0, 1, 0))
            self.assertEqual((both["coconut_compounds"], both["coconut_shift"], both["coconut_high"]), (2, 35.51, 40.02))  # each constitution once
            self.assertEqual(found["2D", 6, self.B]["measured_compounds"], 0)
            self.assertEqual(found["3D", 1, "C-4;CO"]["coconut_compounds"], 0)
            stored = sqlite3.connect(":memory:")
            stored.execute(cumulative.SCHEMA)
            stored.executemany(f"insert into cumulative values ({', '.join('?' * len(cumulative.COLUMNS))})", [tuple(r.values()) for r in rows])
            lookup = cumulative.CumulativeTable(stored)
            self.assertEqual([(p.shift, p.origin, p.spheres) for p in (lookup.predict("13C", (c, c)) for c in (self.A, self.B))],
                             [(20.0, "measured", 6), (40.02, "coconut", 6)])
            left_out = cumulative.without_own([("x", "S1", (self.A, self.A), "13C", 20.0)], root / "c.parquet", root, least=1)
            self.assertEqual((round(left_out[0].shift, 2), left_out[0].spheres), (40.02, 2))
            db.close()


if __name__ == "__main__":
    unittest.main()
