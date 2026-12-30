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

from app.modules.dataset.common import UsageError
from app.modules.dataset import compounds, registry as dataset_registry
from app.modules.dataset.tables import read_table, table_bytes
from app.modules.hose import (assignments, bmrb, build, codes, contradictions, cumulative, diversity, external, mnova, multiplets, multiplicity, page, predict, ranges, scales, solvents,
                              table, testgroup)
from app.modules.quickcheck.review import Review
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
    def test_hybridisation(self):
        found = [codes.hybridisation(c) for c in ("C-4-6;CCC/", "C-3-5;*C*NC/*C", "C-3;=OCN", "C-3-6;CCC/*C*C", "C-2;%CC", "C-1-;%N+/C", "C-3+-3;*C*CC")]
        self.assertEqual(found, ["sp3", "aromatic", "sp2", "sp2", "sp", "sp", "aromatic"])
        self.assertEqual(codes.hybridisation(codes.cut("C-3-5;*C*NC/*C", 1)), "aromatic")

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

    def test_a_carbon_named_for_its_hydrogens_gets_no_shift(self):
        (found,) = assignments.read_sdf(sdf(ETHANOL, NMREDATA_ASSIGNMENT="a, 18.10, 1\\\nb, 3.65, 2, 2\\"))
        self.assertEqual(found.shifts, [(0, "13C", 18.1)])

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

    def test_stored_table_tells_where_a_shift_comes_from(self):
        db = sqlite3.connect(":memory:")
        build.write_lookup(db, {"all": self.table, "dataset": table.of([("x", "A", self.near, "13C", 10.0)])})
        self.assertEqual(table.StoredTable(db).predict("13C", self.near).origins, {"dataset": 1})


class Automatic(unittest.TestCase):
    def test_only_clear_matches_are_used(self):
        structure, _ = number(Chem.MolFromSmiles("CCOC(C)=O"))
        (_, found), = fake_codes([("", structure.smiles)], 1)
        shifts = dict(zip(sorted(found), (14.2, 60.4, 171.1, 21.0)))
        known = table.of([("x", "other", found[a], "13C", ppm) for a, ppm in shifts.items()])
        spectrum = {"nucleus": "13C", "solvent": "CDCl3", "experiment": "1d", "pulse_sequence": "", "frequency": 100.0,
                    "peaks": [171.0, 77.16, 60.3, 21.1, 14.1]}
        matched = match_sample(structure, found, [spectrum], [], known)
        self.assertEqual({a: ppm for a, _, ppm, _ in matched}, dict(zip(sorted(found), (14.1, 60.3, 171.0, 21.1))))
        self.assertEqual(match_sample(structure, found, [{**spectrum, "peaks": [210.0, 130.0, 120.0, 110.0]}], [], known), [])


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
            a = argparse.Namespace(bucket="b", root=root, upload=False, jobs=1, nmrshiftdb2=None, without_nmrshiftdb2=True, csp5=False)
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
            for signal in result["signals"]["13C"]:  # the code is the one that is in the table
                self.assertEqual(db.execute("select shift from lookup where nucleus = '13C' and basis = 'dataset' and kind = ? and spheres = ? and code = ?",
                                            (signal["code"], signal["spheres"], signal["hose"])).fetchall(), [(signal["shift"],)])
            self.assertEqual(json.loads((Path(root) / "summary.json").read_text())["compounds_with_shifts"], 1)
            db.close()


class Contradictions(unittest.TestCase):
    AROMATIC, ALKYL = ("C-3-6;*C*C/*C,*C/*C/",) * 2, ("C-4;CO/C/",) * 2

    def flagged(self, *signals):
        given = [("x", skeleton, pair, "13C", ppm) for skeleton, pair, ppm in signals]
        return [reason for reason, _ in contradictions.flags(given, table.of(given))]

    def test_the_odd_one_out_is_flagged(self):
        others = [(s, self.AROMATIC, p) for s, p in (("A", 128.0), ("B", 129.0), ("C", 127.0))]
        self.assertEqual(self.flagged(*others, ("D", self.AROMATIC, 28.0)), ["", "", "", contradictions.SURROUNDINGS])
        self.assertEqual(self.flagged(*others, ("D", self.AROMATIC, 137.0)), [""] * 4)

    def test_one_word_against_the_other(self):
        pair = [("A", self.ALKYL, 65.0), ("B", self.ALKYL, 25.0)]
        self.assertEqual(self.flagged(*pair), [contradictions.SURROUNDINGS] * 2)  # nobody knows which
        near = ("C-4;CO/C/X",) * 2  # the same up to the second sphere
        self.assertEqual(self.flagged(*pair, *[(s, near, 64.0) for s in "CDEF"])[:2], ["", contradictions.SURROUNDINGS])

    def test_authors_against_csp5_and_the_table(self):
        known = table.of([("x", s, self.AROMATIC, "13C", 128.0) for s in "ABC"])

        def doubts(*pairs):
            return [bool(reason) for reason, _ in contradictions.far_from_both([("D", self.AROMATIC, "13C", *p) for p in pairs], known)]
        self.assertEqual(doubts((128.5, 129.0), (134.0, 129.0), (134.0, 133.5), (134.0, None)), [False, True, False, False])
        self.assertEqual(doubts(*[(130.7, 128.0)] * 4), [False] * 4)  # the same distance everywhere is a matter of the scale

    def test_hybridisation(self):
        rough = ("C-3-6;*C*C/*N,*C/*C/",) * 2  # shares one sphere only
        found = self.flagged(*[(s, self.AROMATIC, 128.0) for s in "ABCDE"], ("F", rough, 20.0))
        self.assertEqual(found[-1], contradictions.HYBRIDISATION)


class Multiplicity(unittest.TestCase):
    def spectrum(self, program, peaks, nucleus="13C", **more):
        return {"nucleus": nucleus, "experiment": "dept" if "dept" in program else "1d", "pulse_sequence": program, "solvent": "CDCl3",
                "frequency": 100.0 if nucleus == "13C" else 400.0, "peaks": peaks, "added": 0.0, **more}

    def hsqc(self, *peaks, program="hsqcedetgpsisp2.3"):
        return {"experiment": "hsqc", "pulse_sequence": program, "doubtful_axis": False, "peaks": [list(p) for p in peaks]}

    def likely(self, peak, spectra, correlations=()):
        return multiplicity.evidence([20.0, 50.0], spectra, list(correlations))[peak].against.index(0.0)

    def test_dept_and_edited_hsqc_tell_the_hydrogens(self):
        plain, dept = self.spectrum("zgpg30", [50.0, 20.0]), self.spectrum("dept135", [20.0, 30.0])
        edited = self.hsqc((3.5, 50.2, -5.0), (1.2, 20.1, 9.0))
        self.assertEqual(self.likely(50.0, [plain], [edited]), 2)
        self.assertIn(self.likely(20.0, [plain, dept], [edited]), (1, 3))
        self.assertEqual(self.likely(50.0, [plain, dept], [self.hsqc((1.2, 20.1, 9.0), (1.0, 30.0, 9.0))]), 0)
        self.assertEqual(multiplicity.evidence([20.0], [dept], [])[20.0].against, [0.0] * 4)  # without the plain spectrum it says nothing
        signed = self.spectrum("dept135", [20.0, 50.0], intensities=[5.0, -4.0])
        self.assertEqual(self.likely(50.0, [plain, signed]), 2)
        self.assertIn(self.likely(20.0, [plain, signed]), (1, 3))

    def test_close_signals_are_told_apart(self):
        """Two carbons with nearly the same expected shift, one CH2 and one CH."""
        structure = number(Chem.MolFromSmiles("CC(C)OCC"))[0]
        by_hydrogens = {(a.GetTotalNumHs(), a.GetIdx()): a.GetIdx() for a in structure.mol.GetAtoms() if a.GetSymbol() == "C"}
        ch2, = [i for (h, i) in by_hydrogens if h == 2]
        ch, = [i for (h, i) in by_hydrogens if h == 1]
        shifts = {i: 66.0 if i == ch2 else 67.0 if i == ch else 20.0 for i in by_hydrogens.values()}
        methyls = sorted((i for (h, i) in by_hydrogens if h == 3), key=lambda i: structure.groups.count(structure.groups[i]))
        shifts[methyls[0]] = 10.0

        pairs = {i: (str(shifts[i]),) * 2 for i in shifts}  # the shift itself stands in for the code

        class Known:
            def predict(self, nucleus, pair, without=""):
                return table.Prediction(float(pair[0]), 0, 200, 4, "2D", 5, 0, 200) if nucleus == "13C" else None
        plain = self.spectrum("zgpg30", [67.5, 66.6, 20.0, 10.0])

        def matched(*correlations):
            return {atom: ppm for atom, _, ppm, _ in match_sample(structure, pairs, [plain], list(correlations), Known())}
        self.assertNotIn(ch, matched())
        crossed = matched(self.hsqc((3.5, 67.5, -5.0), (3.9, 66.6, 5.0), (1.0, 20.0, 9.0), (1.2, 10.0, 9.0)))
        self.assertEqual((crossed[ch2], crossed[ch]), (67.5, 66.6))


class Bmrb(unittest.TestCase):
    """An entry for ethanol, whose table lists the atoms in another order than the molfile, as BMRB's do."""

    def entry(self, standard="DSS", bonds="1 C1 C2\n 2 C2 O3"):
        return block(ETHANOL) + f"""
save_chem_comp_1
   loop_
      _Chem_comp_atom.Atom_ID
      _Chem_comp_atom.Type_symbol

     O3 O
     C2 C
     C1 C

   stop_

   loop_
      _Chem_comp_bond.ID
      _Chem_comp_bond.Atom_ID_1
      _Chem_comp_bond.Atom_ID_2

     {bonds}

   stop_

save_

save_sample_1
   loop_
      _Sample_component.ID
      _Sample_component.Mol_common_name
      _Sample_component.Type
      _Sample_component.Sample_ID

     1 'ethyl alcohol' Solute 1
     2 D2O Solvent 1

   stop_

save_

save_reference
   _Chem_shift_reference.ID   1
   loop_
      _Chem_shift_ref.Atom_type
      _Chem_shift_ref.Mol_common_name
      _Chem_shift_ref.Atom_group

     H {standard} 'methyl protons'
     C {standard} 'methyl protons'

   stop_

save_

save_shifts
   _Assigned_chem_shift_list.Chem_shift_reference_ID   1
   loop_
      _Chem_shift_experiment.Experiment_ID
      _Chem_shift_experiment.Sample_ID

     1 1

   stop_

   loop_
      _Atom_chem_shift.ID
      _Atom_chem_shift.Atom_ID
      _Atom_chem_shift.Atom_type
      _Atom_chem_shift.Atom_isotope_number
      _Atom_chem_shift.Val
      _Atom_chem_shift.Ambiguity_code

     1 C1 C 13 19.66 1
     2 C2 C 13 60.66 4

   stop_

   loop_
      _Ambiguous_atom_chem_shift.Ambiguous_shift_set_ID
      _Ambiguous_atom_chem_shift.Atom_chem_shift_ID

     1 1
     1 2

   stop_

save_
"""

    def test_atoms_scale_and_ambiguity(self):
        (found,) = bmrb.read_entry(self.entry())
        self.assertEqual((found.shifts, found.solvent), ([(0, "13C", 17.0)], "D2O"))  # 60.66 could belong to another atom
        (found,) = bmrb.read_entry(self.entry("TMS").replace("13 60.66", "13 19.90"))
        self.assertEqual(found.shifts, [(0, "13C", 19.66), (1, "13C", 19.9)])  # as close as this, it does not matter
        self.assertEqual(bmrb.read_entry(self.entry("dioxane")), [])  # nobody knows the scale

    def test_an_atom_with_several_shifts_is_left_out(self):
        repeated = self.entry("TMS").replace("     2 C2 C 13 60.66 4\n", "     2 C2 C 13 60.66 1\n     3 C2 C 13 19.66 1\n")
        (found,) = bmrb.read_entry(repeated)
        self.assertEqual(found.shifts, [(0, "13C", 19.66)])

    def test_a_molfile_with_other_bonds_is_not_used(self):
        self.assertEqual(bmrb.read_entry(self.entry(bonds="1 C1 O3\n 2 C2 O3")), [])

    def test_mixed_up_assignments_are_left_out(self):
        structure = number(Chem.MolFromSmiles(ETHANOL))[0]
        (_, found), = fake_codes([("x", structure.smiles)], 1)
        carbons = sorted(found)
        reference = table.of([("nmrshiftdb2", "OTHER", found[a], "13C", ppm) for a, ppm in zip(carbons, (18.0, 58.0))])

        def signals(sample, shifts):
            return [{"sample_id": sample, "compound_id": "x", "file": "f", "nucleus": "13C", "atom": a, "shift": ppm} for a, ppm in zip(carbons, shifts)]
        good, swapped = signals("good", (17.0, 57.0)), signals("swapped", (58.0, 18.0))
        self.assertEqual(build.without_contradictions(good + swapped, {"x": structure}, {"x": found}, reference), good)


class Scale(unittest.TestCase):
    def spectrum(self, name, solvent="CDCl3", nucleus="13C"):
        return {"name": name, "peaks": [100.0], "solvent": solvent, "nucleus": nucleus, "experiment": "1d", "pulse_sequence": "zgpg30", "frequency": 100.0}

    def test_uncertain_disputed_and_unreferenced_spectra_are_left_out(self):
        row = {"id": "N1", "experiment": "1", "nucleus": "13C", "stored_solvent": "D2O", "solvent": "", "add_ppm": "-2.66", "certain": "yes",
               "reason": "DSS scale", "evidence": ""}
        s = scales.Scales(Review({("N1", "1"): row}, {("N1", "3"): "N2"}), {("N1", "2")})
        kept = s.apply("N1", {"spectra": [self.spectrum("N1/1", "D2O"), self.spectrum("N1/2"), self.spectrum("N1/3"), self.spectrum("N1/4", "D2O"),
                                          self.spectrum("N1/5"), self.spectrum("N1/6", "D2O", "1H"), self.spectrum("2"),
                                          {**self.spectrum("7"), "frequency": 125.0}]})  # 2 is a copy of the disputed spectrum
        self.assertEqual([(k["name"], k["peaks"], k.get("added")) for k in kept],
                         [("N1/1", [97.34], -2.66), ("N1/5", [100.0], 0.0), ("N1/6", [100.0], 0.0), ("7", [100.0], None)])
        self.assertEqual(s.disputed, {"N1"})

    def test_listed_samples_are_left_out(self):
        s3 = FakeS3()
        s3.objects("b")[scales.LEFT_OUT] = b"id,reason\nN1,another plate\n"
        s = scales.Scales.read(s3, "b")
        self.assertEqual(s.apply("N1", {"spectra": [self.spectrum("N1/5")]}), [])
        self.assertEqual(len(s.apply("N2", {"spectra": [self.spectrum("N2/5")]})), 1)

    def test_an_axis_that_the_reader_corrected_is_final(self):
        s = scales.Scales(Review(), {("N1", "2")})
        corrected = {**self.spectrum("N1/2"), "axis_corrected": "stretched", "added": -1.5}
        self.assertEqual([(k["peaks"], k["added"]) for k in s.apply("N1", {"spectra": [corrected]})], [([100.0], -1.5)])


class MestReNovaDocuments(unittest.TestCase):
    def test_only_what_an_author_assigned_to_the_samples_own_compound(self):
        def row(sample, atom="1", hydrogen="0", nucleus="13C", shift="18.1", low="", high="", molecule="1"):
            return {"sample_id": sample, "file": "x.mnova", "member": "", "molecule": molecule, "atom": atom, "hydrogen": hydrogen, "nucleus": nucleus,
                    "shift": shift, "low": low, "high": high, "solvent": "CDCl3"}

        block = Chem.MolToMolBlock(Chem.MolFromSmiles("CCO"))
        assigned = [row("N1"), row("N1", hydrogen="2", nucleus="1H", shift="1.2"), row("N1", "2", shift="57.0", low="55.0", high="59.0"),
                    row("N1", molecule="2"), row("N2"), row("N3", nucleus="15N")]
        structures = [{**row(s), "agrees": "yes"} for s in ("N1", "N2", "N3")] + [{**row("N1", molecule="2"), "agrees": "no"}]
        documents = [{**row(s), "automatic_assignments": "3" if s == "N2" else ""} for s in ("N1", "N2", "N3")]
        stored = [json.dumps({"sample_id": s, "file": "x.mnova", "member": "", "document": {"molecules": [{"molfile": block}]}}) for s in ("N1", "N2", "N3", "N1")]
        (sample, name, found), = mnova.read(assigned, structures, documents, stored)
        self.assertEqual((sample, name, found.solvent, found.shifts), ("N1", "x.mnova", "CDCl3", [(0, "13C", 18.1), (0, "1H", 1.2)]))
        self.assertEqual(mnova.from_bucket(FakeS3(), "b"), [])


class Multiplets(unittest.TestCase):
    def test_names_of_patterns(self):
        for name, expected in (("d", "d"), ("br s", "s"), ("brs", "s"), ("bs", "s"), ("broad s", "s"), ("app. t", "t"), ("p", "quint"), ("hept", "sept"), ("dq", "dq"),
                               ("doublet of doublets", "dd"), ("tquint", "tquint"), ("m", ""), ("ds", ""), ("", ""), (None, ""), ("xy", "")):
            self.assertEqual("".join(multiplets.letters(name)), expected, name)

    def test_letters_follow_the_size_of_their_couplings(self):
        self.assertEqual(multiplets.describe("td", ["2.1Hz", "8.0 Hz"]), "dt 8 2.1")
        self.assertEqual(multiplets.describe("dd", ["8.0Hz"]), "dd")  # not clear which one it is
        self.assertEqual((multiplets.describe("d", ["?"]), multiplets.describe("d", ["800Hz"]), multiplets.describe("s", ["3Hz"])), ("d", "d", "s"))

    def test_atoms_get_the_splitting_of_their_signal(self):
        text = str([("d", ["8.1Hz"], "2H", 7.21, 7.21), ("m", [], "1H", 3.12, 3.08), ("s", [], "3H", 2.0, 2.0), ("t", ["7Hz"], "3H", 2.0, 2.0)])
        self.assertEqual(multiplets.of_atoms(text, [(0, 7.21), (1, 3.1), (2, 2.0), (3, 5.0)]), [(0, "d 8.1")])
        self.assertEqual(multiplets.of_atoms("[(1", [(0, 1.0)]), [])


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
            found = cumulative.choose(made(measured, "measured") if measured else None, None, made(predicted, "coconut") if predicted else None)
            self.assertEqual(found.origin, winner)

    def test_table(self):
        duckdb = pytest.importorskip("duckdb")
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            db = sqlite3.connect(root / "corpus.sqlt")
            build.write_lookup(db, {b: table.of([("x", "S1", (self.A, self.A), "13C", 20.0)]) for b in ("all", "dataset")})
            duckdb.execute(f"copy (select * from (values ('S1', '{self.A}', 30.0::float), ('S1', '{self.A}', 32.0::float), ('S2', '{self.B}', 40.02::float)) "
                           f"v(skeleton, code, shift)) to '{root / 'c.parquet'}' (format parquet)")
            rows = [dict(zip(cumulative.COLUMNS, r)) for r in cumulative.rows(root / "corpus.sqlt", cumulative.Sources(root / "c.parquet"), root)]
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
            left_out = cumulative.without_own(duckdb.connect(), [("x", "S1", (self.A, self.A), "13C", 20.0)],
                                              cumulative.Sources(root / "c.parquet").signals("coconut", "13C"), root, "coconut")
            self.assertEqual((round(left_out[0].shift, 2), left_out[0].spheres), (40.02, 2))
            db.close()

    def test_nmrexp_joins_the_measured_shifts_and_dft_does_not(self):
        duckdb = pytest.importorskip("duckdb")
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            db = sqlite3.connect(root / "corpus.sqlt")
            signals = [("nmrshiftdb2", "S1", (self.A, self.A), "1H", 3.0), ("author", "S2", (self.A, self.A), "1H", 3.1)]
            build.write_lookup(db, {b: table.of(signals) for b in ("all", "nmrshiftdb2")})
            db.execute("create table shifts (origin text, skeleton text, code_3d text, code_2d text, nucleus text, shift real, flag text, test text, compound_id text, atom int, solvent text)")
            db.executemany("insert into shifts values (?, ?, ?, ?, ?, ?, '', '', 'c', 0, '')", [(o, s, *pair, n, ppm) for o, s, pair, n, ppm in signals])
            db.commit()
            for file, code, ppm in (("c", self.B, 40.0), ("n", self.A, 3.5), ("d", self.B, 5.0)):
                duckdb.execute(f"copy (select 'S9' as skeleton, '{code}' as code, '1H' as nucleus, {ppm}::float as shift) to '{root / file}.parquet' (format parquet)")
            sources = cumulative.Sources(*(root / f"{file}.parquet" for file in "cnd"))
            rows = [dict(zip(cumulative.COLUMNS, r)) for r in cumulative.rows(root / "corpus.sqlt", sources, root)]
            found = {(r["kind"], r["spheres"], r["code"]): r for r in rows}
            both = found["2D", 6, self.A]
            self.assertEqual((both["measured_compounds"], both["measured_shift"], both["nmrexp_compounds"], both["nmrexp_shift"]), (3, 3.1, 1, 3.5))
            self.assertEqual((found["3D", 6, self.A]["measured_compounds"], found["2D", 6, self.B]["dft8k_shift"]), (2, 5.0))
            self.assertEqual(found["2D", 6, self.B]["measured_compounds"], 0)
            errors, *_ = cumulative.compare(root / "corpus.sqlt", sources, root)
            self.assertEqual({e["table"]: e["mean_error"] for e in errors if e["tested_on"] == "nmrshiftdb2"},
                             {"measured": 0.1, "measured with NMRexp": 0.1, "DFT8K added": 0.1, "cumulative": 0.1})
            joined = next(e for e in errors if e["table"] == "cumulative")
            self.assertEqual(joined["by_spheres"], [{"spheres": 6, "signals": 1, "mean_error": 0.1, "median_error": 0.1}])
            self.assertIn({"origin": "nmrexp", "constitutions": 1, "13C": 0, "1H": 1}, cumulative.contents(root / "corpus.sqlt", sources))
            stored = sqlite3.connect(":memory:")
            stored.execute(cumulative.SCHEMA)
            stored.executemany(f"insert into cumulative values ({', '.join('?' * len(cumulative.COLUMNS))})", [tuple(r.values()) for r in rows])
            flat = next(c for c in cumulative.coverage(stored) if (c["nucleus"], c["kind"], c["spheres"]) == ("1H", "2D", 6))
            self.assertEqual((flat["codes"], flat["measured"], flat["calculated_only"]), (2, 1, 1))
            db.close()

    def test_the_table_knows_how_signals_are_split(self):
        duckdb = pytest.importorskip("duckdb")
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            db = sqlite3.connect(root / "corpus.sqlt")
            build.write_lookup(db, {"all": table.of([("x", "S1", (self.A, self.A), "1H", 3.0)])})
            db.execute("create table shifts (skeleton text, code_2d text, nucleus text, shift real, flag text)")
            db.execute("insert into shifts values ('S1', ?, '1H', 3.0, '')", (self.A,))
            db.commit()
            given = [("S1", self.A, "d 8.0"), ("S1", self.A, "d 8.4"), ("S2", self.A, "dd 7.0 2.0"), ("S3", self.B, "d 7.0"), ("S4", self.B, "s"), ("S4", self.B, "")]
            duckdb.execute("create or replace temp table g (skeleton varchar, code varchar, multiplet varchar)")
            duckdb.executemany("insert into g values (?, ?, ?)", given)
            duckdb.execute(f"copy (select *, '1H' as nucleus, 3.0::float as shift from g) to '{root / 'n.parquet'}' (format parquet)")
            duckdb.execute(f"copy (select 'S9' as skeleton, '{self.B}' as code, 40.0::float as shift) to '{root / 'c.parquet'}' (format parquet)")
            sources = cumulative.Sources(root / "c.parquet", root / "n.parquet", split=True)
            rows = list(cumulative.rows(root / "corpus.sqlt", sources, root))
            db.close()
        stored = sqlite3.connect(":memory:")
        stored.execute(cumulative.SCHEMA)
        stored.executemany(f"insert into cumulative values ({', '.join('?' * len(cumulative.COLUMNS))})", rows)
        found = {(n, k, s, c): (count, text and json.loads(text)) for n, k, s, c, count, text in
                 stored.execute("select nucleus, kind, spheres, code, multiplet_compounds, multiplets from cumulative")}
        self.assertEqual(found["1H", "2D", 6, self.A], (2, [["d", 1, 8.2], ["dd", 1, 7.0, 2.0]]))  # each constitution once
        self.assertEqual(found["1H", "2D", 2, "C-4;CO/C"], (4, [["d", 2, 7.6], ["dd", 1, 7.0, 2.0], ["s", 1]]))
        self.assertEqual({count for (nucleus, kind, *_), (count, _) in found.items() if (nucleus, kind) != ("1H", "2D")}, {0})
        lookup = cumulative.CumulativeTable(stored)
        unknown = "C-4;CO/C/I//,/"
        self.assertEqual(lookup.multiplet((unknown, unknown)), multiplets.Multiplet("d", 0.5, [7.6], 4, 2))
        self.assertIsNone(lookup.multiplet(("C-4;N/C/I//,/",) * 2))

    def test_patterns_are_judged_without_the_tested_constitutions(self):
        duckdb = pytest.importorskip("duckdb")
        db = duckdb.connect()
        db.execute("create table g (skeleton varchar, code varchar, multiplet varchar)")
        db.executemany("insert into g values (?, ?, ?)", [(f"S{n}", self.A, "d 8.0") for n in range(5)] + [("S0", self.B, "")])
        self.assertEqual(multiplets.judge(db, "g", cumulative.CUT, 6, tested=1),
                         {"signals": 1, "predicted": 1, "right": 1, "couplings": 1, "median_error": 0.0, "mean_error": 0.0})
        self.assertEqual(multiplets.judge(db, "g", cumulative.CUT, 6, tested=5)["predicted"], 0)  # nothing is left to predict from

    def test_the_page_holds_the_numbers_of_the_table(self):
        db = sqlite3.connect(":memory:")
        db.execute(cumulative.SCHEMA)
        db.execute("insert into cumulative (nucleus, kind, spheres, code, measured_compounds, measured_shift) values ('13C', '2D', 2, ?, 7, 45.2)",
                   (codes.cut(page.EXAMPLE["code"], 2),))
        self.assertEqual([(r["spheres"], r["compounds"], r["shift"]) for r in page.example(db)], [(2, 7, 45.2)])
        db.execute("insert into cumulative (nucleus, kind, spheres, code, multiplet_compounds, multiplets) values ('1H', '2D', 3, ?, 4, '[[\"q\",3,7.1]]')",
                   (codes.cut(page.EXAMPLE["code"], 3),))
        self.assertEqual(page.example_multiplets(db), [{"spheres": 3, "compounds": 4, "patterns": [["q", 3, 7.1]]}])
        own = {"table": "dataset", "codes": "3D and 2D", "tested_on": "</script>", "nucleus": "13C", "mean_error": 3.7}
        text = page.write({"prediction": [own, {**own, "codes": "2D"}], "contradictions": {"a": 2, "b": 3}}, {"rows": 25, "prediction": []})
        self.assertEqual(text.count("</script>"), 1)
        line = next(x for x in text.splitlines() if x.startswith("const D = "))
        figures = json.loads(line.removeprefix("const D = ").removesuffix(";"))
        self.assertEqual((figures["rows"], figures["contradictions"], figures["prediction"]), (25, 5, [own]))

    def test_shifts_from_training_data_get_codes(self):
        duckdb = pytest.importorskip("duckdb")
        with mock.patch.object(external.codes, "flat_codes", lambda smiles, atoms: {a: f"code{a}" for a in atoms}):
            self.assertEqual(external._many([("S1", "CO", [0, 0], ["13C", "1H"], [50.12345, 3.4], [2.0, 0.0], ["", "d 8.1"])]),
                             [("S1", "code0", "13C", 50.123, 2.0, ""), ("S1", "code0", "1H", 3.4, 0.0, "d 8.1")])
        with tempfile.TemporaryDirectory() as name:
            source = Path(name) / "x.parquet"
            duckdb.execute(f"copy (select 'S1' as skeleton) to '{source}' (format parquet)")
            with self.assertRaises(UsageError):
                external.read([source], Path(name) / "y.parquet", 1)

    def test_ranges_and_the_fixed_test_group(self):
        duckdb = pytest.importorskip("duckdb")
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            db = sqlite3.connect(root / "corpus.sqlt")
            db.execute("create table shifts (origin text, skeleton text, code_3d text, code_2d text, nucleus text, shift real, flag text, test text, compound_id text, atom int, solvent text)")
            db.executemany("insert into shifts values ('nmrshiftdb2', ?, ?, ?, '13C', ?, '', ?, 'c', 0, '')",
                           [("S1", self.A, self.A, 20.0, ""), ("S2", self.A, self.A, 21.0, ""), ("S3", self.A, self.A, 90.0, "left out"),
                            ("S4", self.A, self.A, 21.0, "tested")])
            db.commit()
            duckdb.execute(f"copy (select 'S9' as skeleton, '{self.B}' as code, 40.0::float as shift) to '{root / 'c.parquet'}' (format parquet)")
            errors, within, _ = cumulative.compare(root / "corpus.sqlt", cumulative.Sources(root / "c.parquet"), root)
            joined = next(e for e in errors if e["table"] == "cumulative")
            self.assertEqual((joined["signals"], joined["mean_error"], joined["inside_range"]), (1, 0.5, 1.0))  # against 20.0 and 21.0
            self.assertEqual(within["measured", "13C", 6, 0, 0], 1.0)
            db.close()


class Ranges(unittest.TestCase):
    def test_nine_of_ten_lie_inside(self):
        def made(spheres, compounds=1):
            return table.Prediction(20.0, 20.0, 20.0, spheres, "2D", compounds, 20.0, 20.0)

        found = ranges.calibrate([("13C", made(4), 20.0 + n / 100) for n in range(200)] + [("13C", made(2), 30.0)])
        self.assertEqual(found["measured", "13C", 4, 0, 0], 1.8)
        self.assertEqual(found["measured", "13C", 4, 4, 4], 1.8)  # no such prediction was seen: that of all with 4 spheres
        self.assertEqual(found["measured", "13C", 2, 0, 0], 1.81)  # too few with 2 spheres: that of all
        self.assertEqual(ranges.covered(found, [("13C", made(4), 21.0), ("13C", made(4), 25.0)]), 0.5)
        db = sqlite3.connect(":memory:")
        self.assertEqual(ranges.read(db), {})
        ranges.write(db, found)
        self.assertEqual(ranges.read(db), found)
        self.assertEqual(ranges.with_range(found, "13C", made(4)).within, 1.8)
        self.assertIsNone(ranges.with_range({}, "13C", made(4)).within)


class Solvents(unittest.TestCase):
    def test_one_name(self):
        for written, name in (("CHLOROFORM-D", "CDCl3"), ("cdcl3", "CDCl3"), ("Dimethylsulphoxide-D6 (DMSO-D6, C2D6SO)", "DMSO-d6"), ("(CD3)2SO", "DMSO-d6"),
                              ("Aceton", "acetone-d6"), ("Acetonitrile-D3 (CD3CN)", "CD3CN"), ("H2O+D2O", "D2O"), ("MeOD", "CD3OD"), ("ethanol", "ethanol"),
                              ("Chloroform-d+Methanol-d4", "Chloroform-d+Methanol-d4"), ("NONE", ""), ("5", ""), (None, "")):
            self.assertEqual(solvents.standard(written), name)


class TestGroup(unittest.TestCase):
    INDEX = [{"id": "NA0000001", "source": "acs-joc", "doi": "p1", "note": ""}, {"id": "NA0000002", "source": "acs-joc", "doi": "p1", "note": ""},
             {"id": "NA0000003", "source": "acs-joc", "doi": "p2", "note": ""}, {"id": "NB0000001", "source": "bmrb", "doi": "x", "note": ""},
             {"id": "NC0000001", "source": "npmrd", "doi": "y", "note": "C DSS; same raw signals as NB0000001"},
             {"id": "NC0000002", "source": "npmrd", "doi": "y", "note": ""}]
    MEMBERS = {"NA0000001": {"A"}, "NA0000002": {"B"}, "NA0000003": {"A", "C"}, "NB0000001": {"D"}, "NC0000001": {"E"}, "NC0000002": {"F"}}

    def test_papers_compounds_and_shared_signals_stay_together(self):
        with mock.patch.object(testgroup, "drawn", lambda name, share: name in {"p1", "D", "R"}):
            group = testgroup.choose(self.INDEX, self.MEMBERS, set(), {"R", "Q"})
        self.assertEqual(set(group.samples), {"NA0000001", "NA0000002", "NB0000001", "NC0000001"})
        self.assertEqual(group.constitutions, {"A", "B", "D", "E", "R"})
        self.assertTrue(group.out("A", "NA0000003") and not group.tests("A", "NA0000003"))  # known compound, but another paper
        self.assertTrue(group.tests("R") and not group.out("Q") and not group.out("C", "NA0000003"))
        self.assertTrue(group.out("new", "NA0000001"))

    def test_the_file_is_written_once(self):
        s3 = FakeS3()
        group = testgroup.Group({"p1"}, {"A"}, {"NA0000001": "acs-joc"})
        s3.objects("b")[testgroup.FILE] = table_bytes(group.rows(), testgroup.COLUMNS)
        stored = testgroup.read(s3, "b", self.INDEX)
        self.assertEqual((stored.papers, stored.constitutions, stored.samples), (group.papers, group.constitutions, group.samples))
        self.assertTrue(stored.out("new", "NA0000002"))
        with self.assertRaises(UsageError):
            testgroup.testgroup(argparse.Namespace(bucket="b", root=".", upload=True), {}, s3)

    def test_nmrxiv_samples_belong_to_their_project(self):
        self.assertEqual(testgroup.paper({"source": "nmrxiv", "doi": "10.57992/nmrxiv.p120.s1240"}), "10.57992/nmrxiv.p120")
        self.assertEqual(testgroup.paper({"source": "chemotion", "doi": "10.14272/X"}), "")

    def test_what_is_tested_does_not_teach(self):
        pair = ("C-4;CO/C/", "C-4;CO/C/")
        signals = [("nmrshiftdb2", "A", pair, "13C", 20.0), ("author", "B", pair, "13C", 30.0), ("author", "C", pair, "13C", 21.0)]
        judged, _ = build.judge(signals, [build.NO_DOUBT] * 3, ["", build.LEFT_OUT, build.TESTED])
        row = next(r for r in judged["prediction"] if r["table"] == "all")
        self.assertEqual((row["tested_on"], row["signals"], row["mean_error"]), ("dataset, assigned by authors", 1, 1.0))


if __name__ == "__main__":
    unittest.main()
