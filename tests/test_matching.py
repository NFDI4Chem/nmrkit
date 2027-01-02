"""Samples are named by comparing peak lists. Nothing is fetched: the lists and the bucket are made up."""

import gzip
import json
from argparse import Namespace

import numpy as np
import pytest

pytest.importorskip("rdkit")

from app.modules.ailsa_confirmed import structure_of  # noqa: E402
from app.modules.dataset.compounds import LINKS  # noqa: E402
from app.modules.dataset.importer import ORIGINAL  # noqa: E402
from app.modules.dataset.registry import INDEX_COLUMNS  # noqa: E402
from app.modules.dataset.tables import read_table, table_bytes  # noqa: E402
from app.modules.matching import run  # noqa: E402
from app.modules.matching.confirmed import PROPOSALS, REMARK, enter  # noqa: E402
from app.modules.matching.lists import Lists, paper_of, shifts, solvent_of  # noqa: E402
from app.modules.matching.score import carbon, nearest_peaks, proton  # noqa: E402
from app.modules.matching.search import ELSEWHERE, Index, Protons, Sample, elsewhere, in_paper  # noqa: E402
from tests.test_dataset_import import FakeS3  # noqa: E402

LIST = [167.6, 137.1, 133.7, 132.2, 129.7, 128.0, 126.9, 60.8, 31.3, 14.3]
NEIGHBOUR = [166.9, 140.2, 133.1, 131.0, 129.2, 127.1, 125.9, 60.6, 21.3, 14.2]
ESTER, OTHER = "CCOC(=O)c1ccccc1C", "CCOC(=O)c1ccc(C)cc1"
SOLVENT = 77.16


def sample(peaks, doi="10.1/a"):
    own = np.array(sorted(peaks))
    return Sample("N2345678A", doi, "CDCl3", own, np.sort(np.append(own, SOLVENT)), np.array([1.38, 4.35, 7.26]), np.array([1.38, 4.35, 7.26]))


def test_reads_lists_of_nmrexp():
    carbons, protons = shifts([("13C NMR", "[(167.6, 'd', 22.7), (-5.1, None, None), (999.0, None, None)]"),
                               ("1H NMR", "[('m', [], '2H', 7.27, 7.24), ('d', ['3.8Hz'], '2H', 3.68, 3.68)]")])
    assert carbons == [167.6, -5.1] and protons == [7.27, 7.24, 3.68, 3.68]
    assert paper_of("10.1021_acs.orglett.3c00718") == "10.1021/acs.orglett.3c00718"
    assert [solvent_of(s) for s in ("CHLOROFORM-D", "dmso", "MeOD", "not_known", "")] == ["CDCl3", "DMSO-d6", "CD3OD", "", ""]


def test_carbon_allows_another_scale_but_not_another_compound():
    own = np.array(LIST) + 0.16
    fit = carbon(np.array(LIST), own, np.append(own, SOLVENT))
    assert fit.found == fit.explained == 1 and fit.offset == pytest.approx(0.16) and fit.deviation < 0.01
    assert carbon(np.array(NEIGHBOUR), own, own).found < 0.5
    assert carbon(np.array(LIST[:2]), own, own) is None


def test_signal_under_the_solvent_counts_as_found():
    assert carbon(np.array([*LIST, SOLVENT]), np.array(LIST), np.append(LIST, SOLVENT)).found == 1


def test_proton_uses_the_ends_of_multiplets():
    fit = proton(np.array([7.3, 7.2, 4.35, 4.35, 2.5, 2.5]), np.array([7.25, 4.36]), np.array([7.25, 4.36]))
    assert (round(fit.found, 2), fit.explained, fit.listed) == (0.67, 1, 3)


def test_lists_shifts_side_by_side():
    assert nearest_peaks(np.array([10.0, 50.0]), np.array([10.1, 55.0]), 0.1, 0.12) == [[50.0, None], [10.0, 10.1]]


def lists(*rows):
    return Lists.of([(values, solvent, smiles, origin) for values, solvent, smiles, origin in rows])


def test_finds_the_compound_in_the_paper():
    hits = in_paper(sample(LIST), lists((NEIGHBOUR, "CDCl3", OTHER, "10.1/a"), (LIST, "CDCl3", ESTER, "10.1/a")),
                    Protons(lists(([1.38, 1.38, 4.4, 4.3], "CDCl3", ESTER, "10.1/a"))))
    assert hits[0].smiles == ESTER and hits[0].proton.found == 1 and run.good(hits)


def test_two_structures_that_fit_alike_give_no_proposal():
    hits = in_paper(sample(LIST), lists((LIST, "CDCl3", OTHER, "10.1/a"), (LIST, "CDCl3", ESTER, "10.1/a")), Protons(lists()))
    assert len(hits) == 2 and not run.good(hits)


def test_elsewhere_keeps_to_the_solvent_and_away_from_the_samples_own_paper():
    def found(*rows, same=frozenset()):
        return [h.origin for h in elsewhere(sample(LIST), Index(lists(*rows, (NEIGHBOUR, "CDCl3", OTHER, "10.1/x"))), Protons(lists()), same)]

    assert found((LIST, "CDCl3", ESTER, "10.1/b")) == ["10.1/b"]
    assert found((LIST, "DMSO-d6", ESTER, "10.1/b"), (LIST, "", ESTER, "10.1/c")) == []
    assert found((LIST, "CDCl3", ESTER, "NSISTER11"), same={"NSISTER11"}) == []


def test_proposal_tells_what_speaks_against_it():
    tested = sample(LIST)
    hits = elsewhere(tested, Index(lists((LIST, "CDCl3", ESTER, "10.1/b"), (NEIGHBOUR, "CDCl3", OTHER, "10.1/x"))), Protons(lists()), set())
    made = run.proposal(tested, hits, None, "C9H10O2")
    assert made["where"] == ELSEWHERE and made["formula"] == "C10H12O2" and made["formula_agrees"] is False
    assert made["carbon"]["found"] == made["carbon"]["listed"] == len(made["shifts"]) == 10
    assert [n.split()[0] for n in made["notes"]] == ["The", "This", "Few"]
    assert json.dumps(made)
    assert run.lacks_element(ESTER, "1H;13C;19F") and not run.lacks_element(ESTER, "1H;1H-13C")


def test_knows_the_paper_of_a_deposit():
    assert run.paper_of({"doi": "10.5281/zenodo.1", "credit": "A, B (paper: 10.1016/S0040-4039(00)1)"}) == "10.1016/s0040-4039(00)1"
    assert run.paper_of({"doi": "10.1021/ACS.1", "credit": "A, B"}) == "10.1021/acs.1" and run.paper_of({"doi": None, "credit": None}) == ""


def test_keeps_the_proposals_for_other_collections():
    s3, rows = FakeS3(), {"N1": {"source": "new"}, "N2": {"source": "old"}}
    assert run.others_of(s3, "b", rows, ["new"]) == []
    s3.objects("b")[PROPOSALS] = gzip.compress(json.dumps({"matches": [{"sample": "N1"}, {"sample": "N2"}]}).encode())
    assert run.others_of(s3, "b", rows, ["new"]) == [{"sample": "N2"}]


def test_enters_what_two_people_confirmed(capsys):
    s3, ids = FakeS3(), ["NAAAAAAA1", "NAAAAAAA2", "NAAAAAAA3"]
    s3.objects("b")[ORIGINAL] = table_bytes([{"id": i, "source": "acs-joc", "original_name": "3a", "review": "no structure found for compound 3a of the paper"} for i in ids], INDEX_COLUMNS)
    s3.objects("b")[PROPOSALS] = gzip.compress(json.dumps({"matches": [{"sample": i, "proposed": ESTER, "origin": "10.1/b"} for i in ids]}).encode())
    for person, said in {"ann": ["correct"] * 3, "bob": ["correct", "unsure", "wrong"], "0000-0002-1825-0097": ["", "correct", ""]}.items():
        reviews = {i: {"verdict": v, "proposed": ESTER} for i, v in zip(ids, said) if v}
        s3.objects("b")[f"matches/reviews/{person}.json"] = json.dumps({"person": person, "reviews": reviews}).encode()
    before = dict(s3.objects("b"))
    args = Namespace(bucket="b", apply=False, by="tester", why="")
    enter(args, None, s3=s3)
    assert "To be entered: 1" in capsys.readouterr().out and s3.objects("b") == before
    args.apply = True
    enter(args, None, s3=s3)
    first, second, third = read_table(s3, "b", ORIGINAL)[0]
    assert first["inchikey"] == structure_of(ESTER)["inchikey"] and first["review"] == f"{REMARK} (with 10.1/b), confirmed by ann and bob"
    assert not second["inchikey"] and not third["inchikey"]
    assert [bool(link["compound_id"]) for link in read_table(s3, "b", LINKS)[0]] == [True, False, False]
    assert not [key for key in s3.objects("b") if key.startswith("anonymised/")]
