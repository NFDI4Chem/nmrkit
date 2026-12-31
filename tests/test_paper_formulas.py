import argparse
import csv

import pytest

from app.modules.dataset import paper_formulas as formulas

DOI = "10.1021/acs.joc.0c00001"
SYNTHESIS = """
Methyl 4-(phenylamino)benzoate (3a). White solid (40 mg, 80%). HRMS (ESI) m/z: [M + H]+ calcd for C14H14NO2 228.1019; found 228.1020.

Methyl 4-(benzylamino)benzoate (3b). White solid (42 mg, 80%). HRMS (ESI) m/z: [M - H]- calcd for C15H14NO2 240.1030; found 240.1031.
"""


def below(number, formula, value):
    return f"1H NMR spectrum of {number} (400 MHz, CDCl3)\n\nm/z: [M + H]+ Calcd for {formula} {value}; Found {value}\n\nHRMS of {number}\n\f"


CAPTIONS_BELOW = (below("3a", "C14H14NO2", "228.1019") + below("3b", "C15H16NO2", "242.1176") + below("3c", "C16H18NO2", "256.1332")
                  + below("3d", "C17H20NO2", "270.1489"))


@pytest.mark.parametrize("printed, value, ion, compound", [
    ("C14H14NO2", 228.1019, "M+H", "C14H13NO2"), ("C15H14NO2", 240.1030, "M-H", "C15H15NO2"), ("C14H17N2O2", 245.1285, "M+NH4", "C14H13NO2"),
    ("C14H13NO2Na", 250.0838, "M+Na", "C14H13NO2"), ("C14H13NO2", 228.1019, "M+H", "C14H13NO2")])
def test_the_ion_that_the_paper_names_gives_the_compound(printed, value, ion, compound):
    assert formulas.neutral_formulas(printed, [value], ion) == {compound}


def test_a_mass_of_another_substance_confirms_nothing():
    assert formulas.neutral_formulas("C15H20NO", [372.1805], "M+H") == set()


def test_each_compound_gets_the_formula_of_its_own_paragraph():
    found = formulas.read_paper(SYNTHESIS, {"3a", "3b"})
    assert {n: (r["neutral_formula"], r["grade"], r["ion"]) for n, r in found.items()} == {
        "3a": ("C14H13NO2", "A", "M+H"), "3b": ("C15H15NO2", "A", "M-H")}


def test_a_number_below_the_mass_is_not_mixed_up_with_the_next_compound():
    found = formulas.read_paper(CAPTIONS_BELOW, {"3a", "3b", "3d"})
    assert {n: r["neutral_formula"] for n, r in found.items()} == {"3a": "C14H13NO2", "3b": "C15H15NO2", "3d": "C17H19NO2"}


def test_a_number_above_the_mass_is_read_from_below_it():
    text = "".join(f"HRMS for {n}\nHRMS (ESI) m/z: [M + H]+ Calcd for {f}: {m}, found: {m}.\n\n" for n, f, m in [
        ("3a", "C14H14NO2", "228.1019"), ("3b", "C15H16NO2", "242.1176"), ("3c", "C16H18NO2", "256.1332"), ("3d", "C17H20NO2", "270.1489"),
        ("3e", "C18H22NO2", "284.1645")])
    assert formulas.named_below(text) == {}


def test_a_cation_of_a_salt_is_not_taken_for_a_protonated_compound():
    text = ("1-Benzyl-3-methylpyridinium hexafluorophosphate (4a). White solid, a pyridinium salt with PF6. HRMS (ESI) calcd for C14H16N+ 198.1277; "
            "found 198.1280. The PF6 salt is stable.")
    assert formulas.read_paper(text, {"4a"})["4a"]["mass_fits"] == ""


class Answers:
    """The two tables that the command reads."""

    class exceptions:
        class NoSuchKey(Exception):
            pass

    def __init__(self, tables):
        self.tables = tables

    def get_object(self, Bucket, Key):
        import io
        if Key not in self.tables:
            raise self.exceptions.NoSuchKey
        return {"Body": io.BytesIO(self.tables[Key].encode()), "ETag": '"1"'}


def test_what_was_checked_by_hand_has_the_last_word(tmp_path):
    (tmp_path / f"{DOI.replace('/', '_')}__1.txt").write_text(SYNTHESIS, encoding="utf-8")
    review = "no structure found for compound {} of the paper"
    index = "id,source,source_path,original_name,compound_name,doi,inchikey,review\n" + "".join(
        f"{sid},acs-joc,{DOI}#{n},{n},{n},{DOI},{key},{review.format(n)}\n" for sid, n, key in [("N1", "3a", ""), ("N2", "3b", ""), ("N3", "3a", "KEY")])
    checked = "sample_id,neutral_formula,printed_formula,note\nN2,,C15H14NO2,belongs to another compound\n"
    table = tmp_path / "table.csv"
    a = argparse.Namespace(texts=tmp_path, table=table, bucket="b", papers=None, jobs=1)
    assert formulas.run(a, None, Answers({"original/index.csv": index, formulas.CHECKED: checked})) == 0
    with open(table, encoding="utf-8") as f:
        rows = {row["sample_id"]: row for row in csv.DictReader(f)}
    assert set(rows) == {"N1", "N2"}
    assert (rows["N1"]["neutral_formula"], rows["N1"]["mass_fits"]) == ("C14H13NO2", "yes")
    assert (rows["N2"]["neutral_formula"], rows["N2"]["mass_fits"], rows["N2"]["grade"]) == ("", "", "C")
