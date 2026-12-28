"""Tests for app/modules/diversity: groups and classes, coverage by HOSE spheres, and calculated 3D structures."""

import sqlite3

import pytest

pytest.importorskip("rdkit")
import numpy as np  # noqa: E402
from rdkit import Chem  # noqa: E402

from app.modules.diversity import conformers, groups, shapes, space  # noqa: E402
from app.modules.diversity.page import TEMPLATE, page  # noqa: E402

GLUCOSE = "OCC1OC(O)C(O)C(O)C1O"


def names(smiles: str) -> set[str]:
    return {list(groups.GROUPS)[n] for n in groups.groups_of(Chem.MolFromSmiles(smiles))}


@pytest.mark.parametrize("smiles, expected", [
    ("Nc1ncnc2c1ncn2C1OC(CO)C(O)C1O", "Nucleoside, nucleotide"),
    (GLUCOSE, "Carbohydrate"),
    ("O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12", "Flavonoid"),
    ("CC(C)CCCC(C)C1CCC2C1(C)CCC1C2CC=C2CC(O)CCC21C", "Steroid, triterpenoid"),
    ("CC(C)C1CCC(C)CC1O", "Terpenoid-like (C, H, O only)"),
    ("c1cc2ccc1CCc1ccc(cc1)CC2", "Cyclophane"),
    ("CCO", "Acyclic"),
])
def test_class(smiles, expected):
    assert groups.class_of(Chem.MolFromSmiles(smiles)) == expected


def test_functional_groups():
    assert names("CC(=O)Oc1ccccc1C(O)=O") == {"Benzene ring", "Ester", "Carboxylic acid"}
    assert "Sugar ring" in names(GLUCOSE) and "Sugar ring" not in names("C1CCOCC1")


def test_every_carbon_has_a_kind():
    mol = Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(O)=O")
    kinds = groups.carbons_of(mol)
    assert set(kinds) == {a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 6}
    # both carbons of a double bond, although the pattern is symmetric
    assert len(groups.carbons_of(Chem.MolFromSmiles("C=C"))) == 2


def test_depth_leaves_out_the_own_constitution():
    pytest.importorskip("jpype")
    from app.modules.diversity.surroundings import FLAT, Known

    one, other = ("", "C-4;C/O/"), ("", "C-4;C/N/")
    known = Known([("AAA", one), ("BBB", one)], FLAT)
    assert known.depth(one, "AAA") == 6  # BBB has it too
    assert Known([("AAA", one)], FLAT).depth(one, "AAA") == 0
    assert known.depth(other, "CCC") == 1  # the first sphere is the same


def test_similarity_ignores_the_same_constitution():
    prints = space.fingerprints([Chem.MolFromSmiles(s) for s in ("CCO", "CCO", "CCCO")])
    best = space.closest(prints, prints, ["A", "A", "B"], ["A", "A", "B"])
    assert best[0] < 1 and best[0] == pytest.approx(best[2])


def test_conformers_are_minimised_and_sorted():
    found = conformers.conformers("CC(O)C(F)Cl.O")
    assert found["field"] == "MMFF94" and found["guessed"] == 2
    assert found["atoms"] == [0, 1, 2, 3, 4, 5]  # the water is left out
    assert found["energies"] == sorted(found["energies"]) and found["energies"][0] == 0
    mol = found["mol"]
    assert mol.GetNumConformers() == len(found["energies"])
    Chem.AssignStereochemistryFrom3D(mol, 0)
    first = Chem.FindMolChiralCenters(mol)
    for n in range(mol.GetNumConformers()):  # all of one isomer, although the SMILES leaves it open
        Chem.AssignStereochemistryFrom3D(mol, n)
        assert Chem.FindMolChiralCenters(mol) == first


def test_shape_and_space_around():
    rod = conformers.conformers("CC#CC#CC")["mol"]
    disc = conformers.conformers("c1ccccc1")["mol"]
    assert shapes.shape(rod)[0] < 0.1 and shapes.shape(disc)[0] == pytest.approx(0.5, abs=0.02)
    around = shapes.around(disc)
    assert len(around) == 6
    assert np.allclose(around[0][0], around[3][0], atol=0.05)  # equivalent atoms


def test_page_holds_the_data_safely():
    assert TEMPLATE.read_text(encoding="utf-8").count("/*DATA*/null") == 1
    made = page('{"name":"</script><b>"}')
    assert "</script><b>" not in made and "\\u003c/script>" in made


def test_growth_counts_carbons():
    pytest.importorskip("jpype")
    from app.modules.diversity.surroundings import FLAT, growth

    compounds = [[("", "C-4;C/O/"), ("", "C-4;C/N/")], [("", "C-4;C/O/"), ("", "C-4;C/O/")]]
    assert growth(compounds, FLAT, 2, [4]) == [2]
    assert growth(compounds, FLAT, 1, [2, 4]) == [1, 1]


def test_the_map_gives_the_middle_more_room():
    points = np.array([[0, 0], [1, 0], [-1, 0], [0, 2], [0, -2], [100, 0]], float)
    placed = space.spread(points)
    away = np.linalg.norm(placed - 0.5, axis=1)
    assert away[0] == 0 and away[1] < away[3] < away[5] <= 0.5  # the order of the distances stays
    assert placed[1, 0] > 0.5 > placed[2, 0]
    assert away[5] / away[1] < 4


@pytest.mark.parametrize("flagged", [False, True])
def test_doubtful_shifts_are_left_out(tmp_path, flagged):
    run = pytest.importorskip("app.modules.diversity.run")
    db = sqlite3.connect(tmp_path / "corpus.sqlt")
    db.execute("create table compounds (compound_id text, smiles text)")
    db.execute("create table atoms (compound_id text, atom int, code_3d text, code_2d text)")
    db.execute(f"create table shifts (origin text, skeleton text, code_3d text, code_2d text, shift real, reference text, atom int, compound_id text, nucleus text{', flag text' if flagged else ''})")
    for ppm, flag in ((20.0, ""), (90.0, "differs from the same surroundings")):
        db.execute(f"insert into shifts values ('author', 'S', 'a', 'b', ?, 'R', 0, 'C1', '13C'{', ?' if flagged else ''})", (ppm, flag) if flagged else (ppm,))
    db.commit()
    db.close()
    assert [s[3] for s in run.load(tmp_path / "corpus.sqlt")[1]] == ([20.0] if flagged else [20.0, 90.0])


def test_published_shifts_count_as_known(tmp_path):
    pytest.importorskip("jpype")
    duckdb = pytest.importorskip("duckdb")
    from app.modules.diversity.surroundings import FLAT, Known, published

    near, far, other = "C-4;C/O/,,/,,,/,,,/,,,", "C-4;C/N/,,/,,,/,,,/,,,", "C-4;O/N/,,/,,,/,,,/,,,"
    path = tmp_path / "nmrexp-codes.parquet"
    rows = [("AAA", near, "13C"), ("BBB", near, "13C"), ("AAA", far, "13C"), ("CCC", other, "1H")]
    duckdb.sql(f"copy (select * from (values {', '.join(map(str, rows))}) t(skeleton, code, nucleus)) to '{path}' (format parquet)")
    known = Known([], FLAT)
    known.learn(published(path, [("X", ("", c)) for c in (near, far, other)]))
    assert known.depth(("", near), "AAA") == 6  # BBB has it too
    assert known.depth(("", far), "AAA") == 1 and known.depth(("", far), "BBB") == 6
    assert known.depth(("", other), "CCC") == 0  # only its 1H shift is there
