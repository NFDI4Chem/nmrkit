"""Structures that AILSA proposed go into the dataset once two people have confirmed them. The bucket is a stand-in in memory."""

import csv
import json
from argparse import Namespace

import pytest

pytest.importorskip("rdkit")

from app.modules import history  # noqa: E402
from app.modules.ailsa_confirmed import REMARK, enter, standing, structure_of  # noqa: E402
from app.modules.ailsa_runs import PROPOSALS  # noqa: E402
from app.modules.dataset.compounds import COMPOUNDS, LINKS  # noqa: E402
from app.modules.dataset.importer import EVIDENCE, ORIGINAL  # noqa: E402
from app.modules.dataset.registry import INDEX_COLUMNS  # noqa: E402
from app.modules.dataset.tables import read_table, table_bytes  # noqa: E402
from tests.test_dataset_import import FakeS3  # noqa: E402

ANISOLE, BUTANOL, PHENOL = "COC1=CC=C(C=C1)C#N", "CCC(O)Cc1ccccc1", "Oc1ccc(Cl)cc1C"
NEWCOMER = "0000-0002-1825-0097"
MISSING = "no structure found for compound 3a of the paper"


def said(verdict, proposed=ANISOLE):
    return {"verdict": verdict, "proposed": proposed, "sample": "N", "at": "2026-12-31T00:00:00+00:00"}


@pytest.mark.parametrize("reviews, state, agree, doubt", [
    ({"ann": "correct"}, "open", ["ann"], []),
    ({"bob": "correct", "ann": "correct"}, "confirmed", ["ann", "bob"], []),
    ({"ann": "correct", NEWCOMER: "correct"}, "open", ["ann"], []),
    ({"ann": "correct", "bob": "correct", "eve": "unsure"}, "confirmed", ["ann", "bob"], []),
    ({"ann": "correct", "bob": "correct", "eve": "wrong"}, "disputed", ["ann", "bob"], []),
    ({"ann": "correct", "bob": "correct", NEWCOMER: "wrong"}, "confirmed", ["ann", "bob"], [NEWCOMER]),
])
def test_who_counts(reviews, state, agree, doubt):
    assert standing(ANISOLE, {person: said(v) for person, v in reviews.items()}) == (state, agree, doubt)


def test_reviews_of_an_earlier_proposal():
    assert standing(ANISOLE, {"ann": said("correct"), "bob": said("correct", PHENOL)})[0] == "open"
    assert standing(ANISOLE, {"ann": said("correct"), "bob": said("correct"), "eve": said("wrong", PHENOL)})[0] == "confirmed"


class Dataset:
    """Samples NAAAAAAA1, 2 ... for CASE301, 302 ..., none with a compound."""

    def __init__(self, folder, structures):
        self.s3, self.table = FakeS3(), folder / "papers.csv"
        self.structures = {f"CASE{301 + n}": smiles for n, smiles in enumerate(structures)}
        self.people = {}
        rows = [{"id": self.sample(c), "source": "acs-joc", "original_name": "3a", "compound_name": "3a", "review": f"{MISSING}; CAS check digit wrong: 1"}
                for c in self.structures]
        self.s3.objects("b")[ORIGINAL] = table_bytes(rows, INDEX_COLUMNS)
        self.s3.objects("b")[PROPOSALS] = json.dumps({"runs": [
            {"case": c, "sample": self.sample(c), "proposed": s, "inchikey": ""} for c, s in self.structures.items()]}).encode()
        self.compared()

    @staticmethod
    def sample(case):
        return f"NAAAAAAA{int(case[4:]) - 300}"

    def compared(self, **verdicts):
        with open(self.table, "w", newline="", encoding="utf-8") as f:
            out = csv.DictWriter(f, ["case", "verdict", "note", "ailsa_proposal"])
            out.writeheader()
            out.writerows({"case": c, "verdict": verdicts.get(c, "same"), "ailsa_proposal": s} for c, s in self.structures.items() if verdicts.get(c) != "left out")

    def say(self, person, **verdicts):
        mine = self.people.setdefault(person, {})
        mine |= {c: {**said(v, self.structures[c])} for c, v in verdicts.items()}
        self.s3.objects("b")[f"reviews/{person}.json"] = json.dumps({"format": 1, "person": person, "reviews": mine}).encode()

    def run(self, apply=False):
        return enter(Namespace(bucket="b", papers=self.table, apply=apply, by="tester", why=""), None, s3=self.s3)

    def rows(self, key=ORIGINAL, name="id"):
        return {r[name]: r for r in read_table(self.s3, "b", key)[0]}


@pytest.fixture
def dataset(tmp_path):
    return Dataset(tmp_path, [ANISOLE, BUTANOL, PHENOL])


def test_preview_changes_nothing(dataset, capsys):
    dataset.say("ann", CASE301="correct")
    dataset.say("bob", CASE301="correct")
    before = dict(dataset.s3.objects("b"))
    assert dataset.run() == 0
    said_so = capsys.readouterr().out
    assert "To be entered: 1" in said_so and "Not confirmed yet: 2" in said_so and "Nothing was changed. Add --apply" in said_so
    assert dataset.s3.objects("b") == before


def test_enter(dataset, capsys):
    for person in ("bob", "ann"):
        dataset.say(person, CASE301="correct", CASE302="correct")
    dataset.say("ann", CASE303="correct")
    assert dataset.run(apply=True) == 0
    first, second, third = dataset.rows().values()
    assert first["inchikey"] == structure_of(ANISOLE)["inchikey"] and first["formula"] == "C8H7NO"
    assert first["review"] == f"{REMARK} (CASE301), confirmed by ann and bob; CAS check digit wrong: 1"
    assert "stereochemistry not determined" in second["review"]
    assert not third["inchikey"] and MISSING in third["review"]
    assert [p["found_in"] for p in read_table(dataset.s3, "b", EVIDENCE)[0]][0] == f"{REMARK} (CASE301), confirmed by ann and bob"
    links = dataset.rows(LINKS, "sample_id")
    assert links["NAAAAAAA1"]["compound_id"] and not links["NAAAAAAA3"]["compound_id"] and len(dataset.rows(COMPOUNDS, "compound_id")) == 2
    lines = history.read(dataset.s3, "b", "NAAAAAAA1")
    assert {line["where"] for line in lines} == {ORIGINAL, EVIDENCE, LINKS}
    assert all(line["by"] == "tester" and "confirmed by two people" in line["why"] for line in lines)
    assert not [key for key in dataset.s3.objects("b") if key.startswith(("anonymised/", "hose/", "assignments/"))]

    # again: nothing new
    before = dict(dataset.s3.objects("b"))
    capsys.readouterr()
    assert dataset.run(apply=True) == 0 and dataset.s3.objects("b") == before
    assert "Entered earlier: 2" in capsys.readouterr().out
    # a confirmation that comes in later
    dataset.say("bob", CASE303="correct")
    dataset.run(apply=True)
    assert dataset.rows()["NAAAAAAA3"]["inchikey"]
    # and somebody who disagrees afterwards
    dataset.say("eve", CASE301="wrong")
    before = dict(dataset.s3.objects("b"))
    capsys.readouterr()
    dataset.run(apply=True)
    assert "no longer confirmed: for you to decide: 1" in capsys.readouterr().out and dataset.s3.objects("b") == before


@pytest.mark.parametrize("verdict, why", [
    ("different", "the comparison with the paper says: different"),
    ("wrong formula given to AILSA", "the comparison with the paper says: wrong formula"),
    ("not judged", "the comparison with the paper says: not judged"),
    ("left out", "has not been compared with the paper"),
])
def test_paper_stops_a_proposal(dataset, capsys, verdict, why):
    dataset.compared(CASE301=verdict, CASE302="not checkable")
    for person in ("ann", "bob"):
        dataset.say(person, CASE301="correct", CASE302="correct")
    dataset.run(apply=True)
    rows = dataset.rows()
    assert not rows["NAAAAAAA1"]["inchikey"] and rows["NAAAAAAA2"]["inchikey"]
    assert why in capsys.readouterr().out


def test_comparison_of_another_structure(dataset, capsys):
    dataset.structures["CASE301"] = PHENOL  # the table is about this one, AILSA proposes anisole
    dataset.compared()
    dataset.structures["CASE301"] = ANISOLE
    for person in ("ann", "bob"):
        dataset.say(person, CASE301="correct")
    dataset.run(apply=True)
    assert not dataset.rows()["NAAAAAAA1"]["inchikey"] and "has not been compared" in capsys.readouterr().out


def test_newcomer_disagrees(dataset, capsys):
    for person, verdict in {"ann": "correct", "bob": "correct", NEWCOMER: "wrong"}.items():
        dataset.say(person, CASE301=verdict)
    dataset.run(apply=True)
    assert not dataset.rows()["NAAAAAAA1"]["inchikey"] and f"a newcomer finds it incorrect: {NEWCOMER}" in capsys.readouterr().out


def test_sample_named_meanwhile(dataset, capsys):
    rows = list(dataset.rows().values())
    rows[0] |= structure_of(PHENOL) | {"review": ""}
    dataset.s3.objects("b")[ORIGINAL] = table_bytes(rows, INDEX_COLUMNS)
    for person in ("ann", "bob"):
        dataset.say(person, CASE301="correct")
    dataset.run(apply=True)
    assert dataset.rows()["NAAAAAAA1"]["inchikey"] == structure_of(PHENOL)["inchikey"]
    assert "with another structure" in capsys.readouterr().out


def test_goes_on_after_a_stop(dataset):
    for person in ("ann", "bob"):
        dataset.say(person, CASE301="correct")
    dataset.run(apply=True)
    links = [r | {"compound_id": ""} for r in read_table(dataset.s3, "b", LINKS)[0]]  # as if it had stopped before the compounds
    dataset.s3.objects("b")[LINKS] = table_bytes(links, list(links[0]))
    dataset.run(apply=True)
    assert dataset.rows(LINKS, "sample_id")["NAAAAAAA1"]["compound_id"]
