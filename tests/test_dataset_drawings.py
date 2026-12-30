"""Structures read from the drawings in the supporting information. DECIMER and the check of the spectra are replaced."""

import argparse

import pytest

from app.modules.dataset import drawings
from app.modules.dataset.drawings import (
    READ_FROM_DRAWING,
    Reading,
    own_pages,
    repeated,
    skeletons,
    structure_of,
)
from app.modules.dataset.labels import mentions, own_formulas
from app.modules.dataset.sources import acs
from app.modules.dataset.tables import read_table
from tests.test_dataset_acs import imported, rows  # noqa: F401

pytest.importorskip("rdkit")

ANISOLE = "COC1=CC=C(C=C1)C#N"
PHENYL = "COC1=CC=C(C=C1)[Pb]"  # DECIMER takes Ph for lead


def reading(*found, formulas=()):
    return Reading("N1", "3a", "77", 5, list(found), list(formulas))


def test_pages_that_name_one_compound():
    pages = ["Synthesis of 3a, 3b and 3c", "1H NMR (400 MHz) of 3a, 7.26 (2H, 3d)", "13C NMR of 3b and 3c, ppm", "NMR of compound 12",
             "NMR 3c " + "words " * 200, "19F NMR 3d", "13C NMR of 3a " + " ".join(str(n) for n in range(0, 200, 10))]
    # 3a: the page with an axis; 3b shares its page; 3c is in the text; 3d may be a multiplet unless it is looked for
    assert own_pages(pages, {"3a", "3b", "3c", "12"}) == {"3a": 6, "12": 3}
    assert own_pages(pages, {"3d"}) == {"3d": 5}


@pytest.mark.parametrize("drawing, formulas, reason", [
    ((ANISOLE, ANISOLE, 0.9), [], ""),
    ((ANISOLE, ANISOLE, 0.5), [], "not sure enough"),
    ((ANISOLE, ANISOLE, 0.5), ["C8H7NNaO"], ""),  # the sodium adduct
    ((ANISOLE, ANISOLE, 0.9), ["C9H9NO"], "does not fit the formula"),
    ((ANISOLE, "COC1=CC=CC(=C1)C#N", 0.9), [], "read differently at another size"),
    ((ANISOLE, "", 0.9), [], "read differently at another size"),
    ((PHENYL, PHENYL, 0.5), ["C13H12O"], ""),
    (("COC1=CC=C(C=C1)[U]", ANISOLE, 0.9), [], "the drawing cannot be read"),
    (("CCO", "CCO", 0.9), [], "no structure on the page"),
])
def test_rules(drawing, formulas, reason):
    structure, why, by_formula = structure_of(reading(drawing, formulas=formulas))
    assert why == reason and bool(structure) == (not reason) and by_formula == (not reason and bool(formulas))


def test_one_structure_on_a_page():
    assert len(skeletons([ANISOLE, "N#Cc1ccc(OC)cc1"])) == 1
    assert structure_of(reading((ANISOLE, ANISOLE, 0.9), (PHENYL, "", 0.9)))[1] == "several structures on the page"


def test_one_structure_for_two_numbers():
    known = {"N1": ("3a", ""), "N2": ("3a", ""), "N3": ("3b", ""), "N4": ("3c", "OTHER")}
    table = {sid: {"doi": "d", "original_name": n, "inchikey": k, "review": ""} for sid, (n, k) in known.items()}
    assert repeated({"N1": {"inchikey": "KEY"}, "N2": {"inchikey": "KEY"}}, table) == set()
    assert repeated({"N1": {"inchikey": "KEY"}, "N3": {"inchikey": "KEY"}}, table) == {"N1", "N3"}
    assert repeated({"N1": {"inchikey": "OTHER"}}, table) == {"N1"}


def test_read_and_accept(imported, monkeypatch, tmp_path):  # noqa: F811
    web, s3, run = imported
    source = run()
    before = rows(s3)
    asked = []

    def reader(pdf, page, folder, formulas):
        asked.append((page, formulas))
        return [(ANISOLE, ANISOLE, 0.5)] if formulas else [(PHENYL, PHENYL, 0.9)]

    monkeypatch.setattr(drawings, "page_texts", lambda pdf: ["contents", "13C NMR of 3a, HRMS C8H7NO", "13C NMR of 3b"])
    a = argparse.Namespace(source="acs-joc", papers=None, known=False, part="1/1", limit=None, minutes=None, bucket="b", cache=None, dry_run=None, leave_out=None, suggested=None)
    clock = iter([0, 0, 100])  # the time is up after the first page
    monkeypatch.setattr(drawings.time, "monotonic", lambda: next(clock))
    a.minutes = 1
    assert drawings.read(a, None, s3=s3, source=source, reader=reader) == 0 and len(asked) == 1
    monkeypatch.undo()
    monkeypatch.setattr(acs, "ask", web.ask)
    monkeypatch.setattr(drawings, "page_texts", lambda pdf: ["contents", "13C NMR of 3a, HRMS C8H7NO", "13C NMR of 3b"])
    a.minutes = None
    assert drawings.read(a, None, s3=s3, source=source, reader=reader) == 0
    assert asked == [(1, ["C8H7NO"]), (2, [])]
    assert drawings.read(a, None, s3=s3, source=source, reader=reader) == 0 and len(asked) == 2  # the paper is in the cache
    assert rows(s3) == before

    # without a formula, the spectra have to confirm the structure
    assert drawings.accept(a, None, s3=s3, source=source, checker=lambda s3, bucket, found: dict.fromkeys(found, "look at it")) == 0
    after = rows(s3)
    assert after["3b"] == before["3b"]
    assert (after["3a"]["formula"], after["3a"]["review"], after["3a"]["compound_name"]) == ("C8H7NO", READ_FROM_DRAWING, "3a")
    proof = [r["found_in"] for r in read_table(s3, "b", "original/evidence.csv")[0] if r["id"] == after["3a"]["id"] and r["value"] == after["3a"]["inchikey"]]
    assert len(proof) == 1 and proof[0].startswith(READ_FROM_DRAWING) and proof[0].endswith("page 2, by DECIMER")

    a.leave_out = tmp_path / "ids.txt"
    a.leave_out.write_text(before["3b"]["id"])
    assert drawings.accept(a, None, s3=s3, source=source, checker=lambda s3, bucket, found: dict.fromkeys(found, "fits")) == 0
    assert rows(s3) == after
    a.leave_out = None
    assert drawings.accept(a, None, s3=s3, source=source, checker=lambda s3, bucket, found: dict.fromkeys(found, "fits")) == 0
    assert rows(s3)["3b"]["formula"] == "C13H12O" and rows(s3)["3a"] == after["3a"]


def test_structures_from_a_table(imported, monkeypatch, tmp_path):  # noqa: F811
    _, s3, run = imported
    source = run()
    before = rows(s3)
    monkeypatch.setattr(drawings, "page_texts", lambda pdf: ["4-Methoxybenzonitrile (3a). HRMS C8H7NO", "Another one (3b). HRMS C9H9NO"])
    table = tmp_path / "suggested.csv"
    table.write_text("sample_id,smiles\n" + "".join(f"{before[n]['id']},{ANISOLE}\n" for n in ("3a", "3b")))
    a = argparse.Namespace(source="acs-joc", known=False, bucket="b", cache=None, dry_run=None, leave_out=None, suggested=table)
    assert drawings.accept(a, None, s3=s3, source=source, checker=lambda s3, bucket, found: dict.fromkeys(found, "fits")) == 0
    after = rows(s3)
    assert after["3a"]["review"] == drawings.READ_FROM_DOCUMENT and after["3a"]["formula"] == "C8H7NO"
    assert after["3b"] == before["3b"]  # the paper prints another formula


def test_formula_of_the_right_compound():
    numbers = {"3d", "3e", "3f"}

    def formulas(text: str) -> dict[str, list[str]]:
        return {n: [f for m in places for f in own_formulas(m.formulas)] for n, places in mentions(text, numbers).items()}

    # the number below its mass: what follows is the mass of the next compound
    below = "Calcd for C43H47N2O5 671.3479\nHRMS of compound (3d)\n\fcalcd for C43H47N2O6 687.3429\nHRMS of compound (3e)\n\f"
    assert formulas(below) == {"3d": ["C43H47N2O5"], "3e": ["C43H47N2O6"]}
    # the number above its mass, or in the same line
    above = "HRMS of compound (3d)\nCalcd for C43H47N2O5 671.3479\n\fHRMS of compound (3e)\nCalcd for C43H47N2O6 687.3429\n\f"
    assert formulas(above) == formulas(below)
    assert formulas("Mass C9H9NO\nHRMS of (3d) calcd for C8H7NO") == {"3d": ["C8H7NO"]}
    # a page with a formula on both sides says nothing
    assert formulas("found C9H9NO\nHRMS of compound (3d)\nCalcd for C8H7NO") == {"3d": []}
    # the usual text, followed by a compound that has no number of its own
    text = "4-Methoxybenzonitrile (3f). 7.4 (m, C6H5). HRMS calcd for C8H7NONa 156.0420. The next: HRMS calcd for C9H9NO 147.0684."
    assert formulas(text) == {"3f": ["C8H7NONa"]}


def test_sugars_drawn_as_a_chair():
    chair = "CC(=O)C1=CC=C(C=C1)S[C@H]2C(C([C@H](C(COC(=O)C)O2)OC(=O)C)OC(=O)C)OC(=O)C"
    flat = "CC1=C(C2=CC=CC=C2N1)[C@H]3[C@@H]([C@H]([C@@H]([C@@H](CO)O3)O)O)O"
    assert "@" not in structure_of(reading((chair, chair, 0.9)))[0]["smiles"]
    assert structure_of(reading((flat, flat, 0.9)))[0]["smiles"].count("[C@") == 5
