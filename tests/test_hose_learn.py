"""The test of networks on 3D surroundings: inputs, what is kept from them, and a tiny run from end to end."""

import argparse
import json
import sqlite3

import numpy as np
import pytest

pytest.importorskip("rdkit")
torch = pytest.importorskip("torch")

from rdkit import Chem  # noqa: E402
from rdkit.Chem import AllChem  # noqa: E402

from app.modules.hose import learn  # noqa: E402
from app.modules.hose.network import data, training  # noqa: E402
from app.modules.hose.network.graphs import BONDS, FAR, graph  # noqa: E402
from app.modules.hose.network.model import VARIANTS, Network  # noqa: E402

COMPOUNDS = {"C1": "Cc1ccccc1", "C2": "CCO", "C3": "CC(C)O", "C4": "CC(=O)c1ccccc1", "C5": "CCN", "C6": "COc1ccccc1"}


def shaped(smiles: str) -> Chem.Mol:
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(mol, randomSeed=1)
    return mol


def test_graph_joins_equivalent_atoms_and_knows_who_carries_hydrogens():
    g = graph(shaped("Cc1ccccc1"))
    assert g.group[2] == g.group[6] and g.group[3] == g.group[5] and g.group[2] != g.group[3]
    assert (g.parent == 0).sum() == 3
    i, j = g.pairs
    assert not (i == j).any()
    assert g.apart[g.bond > 0].max() == 1
    assert g.apart.max() <= FAR and (g.distance[g.apart > BONDS] < 5.0).all()


def corpus(path, extra=()):
    """A database as hose build writes it, as far as `learn` reads it."""
    db = sqlite3.connect(path)
    db.execute("create table compounds (compound_id text, smiles text)")
    db.executemany("insert into compounds values (?, ?)", COMPOUNDS.items())
    db.execute("create table shifts (origin text, compound_id text, reference text, skeleton text, nucleus text, atom integer, shift real, "
               "solvent text, hybridisation text, code_3d text, code_2d text, flag text, method text, test text)")
    rows = []
    for n, (cid, smiles) in enumerate(COMPOUNDS.items()):
        origin = "automatic" if cid == "C3" else "author"
        for atom in Chem.MolFromSmiles(smiles).GetAtoms():
            if atom.GetAtomicNum() == 6:
                test = "tested" if cid in ("C5", "C6") else ""
                code = "C-3;" if not atom.GetIsAromatic() else "C-3;*C*C"
                rows.append((origin, cid, f"N{n}", cid, "13C", atom.GetIdx(), 128.0 if atom.GetIsAromatic() else 25.0, "CDCl3", "", code, code, "", "", test))
                if atom.GetTotalNumHs():
                    rows.append((origin, cid, f"N{n}", cid, "1H", atom.GetIdx(), 7.2 if atom.GetIsAromatic() else 1.5, "", "", code, code, "", "", test))
    db.executemany(f"insert into shifts values ({', '.join('?' * 14)})", rows + list(extra))
    db.commit()
    db.close()


def packed(tmp_path, extra=()):
    corpus(tmp_path / "corpus.sqlt", extra)
    shifts = data.read_shifts(tmp_path / "corpus.sqlt", {})
    data.Shapes(tmp_path / "shapes.sqlt", None).fill([s["smiles"] for s in shifts], 1)
    data.pack(shifts, tmp_path / "shapes.sqlt", None, tmp_path / "packed", 1)
    return shifts, data.Packed(tmp_path / "packed")


def test_doubtful_shifts_and_those_too_close_to_the_test_group_are_not_learned(tmp_path):
    extra = [("author", "C2", "N9", "C2", "13C", 0, 99.0, "", "", "C", "C", "differs", "", ""),
             ("author", "C2", "N9", "C2", "13C", 0, 98.0, "", "", "C", "C", "", "", "left out")]
    shifts, found = packed(tmp_path, extra)
    assert not {98.0, 99.0} & set(np.round(found["shift"], 1).tolist())
    use = {r: u for u in range(3) for e in found.examples(u) for r in found["row"][found["signals_at"][e]:found["signals_at"][e + 1]].tolist()}
    assert {s["skeleton"] for s in shifts if use.get(s["row"]) == 2} == {"C5", "C6"}
    weights = {s["origin"]: float(found["weight"][n]) for n, r in enumerate(found["row"].tolist()) for s in shifts if s["row"] == r}
    assert weights["automatic"] == 0.5 * weights["author"]


def test_only_networks_with_3d_notice_a_moved_atom(tmp_path):
    _, found = packed(tmp_path)
    batch, _ = found.batch(found.examples(0))
    for name, sees in (("flat", False), ("3D", True)):
        torch.manual_seed(0)
        model = Network(VARIANTS[name], len(data.SOLVENTS)).eval()
        before = model(batch)
        batch.distance = batch.distance * 1.1
        assert torch.allclose(before, model(batch)) is not sees


def test_difference_keeps_the_signals_of_a_compound_together():
    off, other = np.array([1.0, 1.0, 1.0, 3.0]), np.zeros(4)
    middle, low, high = learn.difference(off, other, ["a", "a", "a", "b"])
    assert middle == 1.5 and low == 1.0 and high == 3.0


def test_learn_from_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(training, "EXAMPLES", 2)
    corpus(tmp_path / "corpus.sqlt")
    (tmp_path / "nmrshiftdb2.json").write_text("{}")
    a = argparse.Namespace(root=tmp_path, database=tmp_path / "corpus.sqlt", geometries=None, nmrshiftdb2=None, csp5=None,
                           variants=["flat", training.OWN_ONLY], epochs=1, seeds=1, jobs=2)
    monkeypatch.setattr(data, "VALIDATION", 0.3)
    assert learn.learn(a, None) == 0
    results = json.loads((tmp_path / "learn.json").read_text())["results"]
    assert {r["method"] for r in results} == {learn.TABLE, "flat", training.OWN_ONLY}
    assert len({r["signals"] for r in results if r["nucleus"] == "13C"}) == 1
