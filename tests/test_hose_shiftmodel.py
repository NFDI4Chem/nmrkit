from collections import Counter

import numpy as np
import pytest

from app.modules.hose.shiftmodel.entries import Entry, from_paper, list_entry, may_be_used, structures
from app.modules.hose.shiftmodel.lists import CAP, distances


def row(licence, source="zenodo"):
    return {"licence": licence, "source": source}


def test_licences():
    assert may_be_used(row("CC BY 4.0")) and may_be_used(row("CC BY-NC 4.0")) and may_be_used(row("", "own"), frozenset({"own"}))
    for used in ("CC0-1.0", "cc-by-sa-4.0", "Creative Commons Attribution Non Commercial Share Alike 4.0 International (CC BY-NC-SA 4.0)", "public domain (bmrb.io)"):
        assert may_be_used(row(used)), used
    for left_out in ("", "CC BY-ND 4.0", "CC_BY_NC_ND", "Attribution-NonCommercial-NoDerivs 3.0", "Creative Commons Attribution No-Derivatives", "Unknown",
                     "All rights reserved", "In Copyright", "not stated", "none", "Original Authors"):
        assert not may_be_used(row(left_out)), left_out


def test_distances_do_not_depend_on_impurities_or_a_missing_peak():
    off = sorted(distances([10.0, 50.0, 120.0], [120.5, 10.0, 77.0], "13C"))
    assert off == pytest.approx([0.0, 0.5, CAP["13C"]])


def test_lists_of_papers():
    ethyl_acetate = "CCOC(C)=O"
    lists = [("a", "13C", "CDCl3", "10.1/x", "x")]
    found, counts = from_paper([(ethyl_acetate, lists)], frozenset())
    assert not found and sum(counts.values()) == 1
    structure = structures([ethyl_acetate])[ethyl_acetate]
    entry = list_entry("nmrexp", "a", "CC BY 4.0", structure, "13C", "CDCl3", [171.1, 60.4, 21.0, 14.2])
    assert not entry.assigned and len(entry.atoms) == 4 and entry.solvent == 1
    assert list_entry("nmrexp", "a", "CC BY 4.0", structure, "13C", "CDCl3", [171.1]) is None


@pytest.fixture(scope="module")
def small(tmp_path_factory):
    pytest.importorskip("csp5")
    pytest.importorskip("torch")
    pd = pytest.importorskip("pandas")
    from app.modules.hose.shiftmodel.entries import signals
    from app.modules.hose.shiftmodel.geometry import Shapes, save, shape

    drawn = list(structures(["CCO", "CC(=O)Nc1ccc(O)cc1", "C=C1C2CCC(C2)C1(C)C"]).values())
    folder = tmp_path_factory.mktemp("shapes")
    save(folder / "00000.npz", [s.smiles for s in drawn], [shape(s.smiles) for s in drawn])
    table = pd.DataFrame([Entry("own", s.smiles, "CC0", s.smiles, s.skeleton, n, 1, False, signals(s, n), [20.0 * (k + 1) for k in range(len(signals(s, n)))])
                          for s in drawn for n in ("13C", "1H")], columns=Entry._fields)
    return drawn, table, Shapes(folder)


@pytest.mark.parametrize("nucleus", ("13C", "1H"))
def test_start_gives_the_shifts_of_csp5(small, nucleus):
    import csp5

    from app.modules.hose.csp5 import _with_geometry
    from app.modules.hose.shiftmodel.training import Data, Plan, network, predict

    drawn, table, shapes = small
    plan = Plan(nucleus, "csp5", 0, 1, 0.0)
    data = Data(table, shapes, nucleus)
    found = predict(network(plan), data, np.arange(len(data)), plan, "cpu")
    frame = csp5.predict_mols([_with_geometry(s.smiles) for s in drawn], smiles=[s.smiles for s in drawn], nucleus=nucleus,
                              model_name=f"CSP5-{nucleus}", solvent="cdcl3").predictions
    for n, structure in enumerate(drawn):
        theirs = {r.atom_index: r.shift_ppm for r in frame[frame.smiles == structure.smiles].itertuples()}
        first, last = shapes.range(shapes.place[structure.smiles])
        for group, shift in zip(data.atoms[n], found[n]):
            members = group if nucleus == "13C" else np.flatnonzero(np.isin(shapes.parents[first:last], group))
            assert shift == pytest.approx(np.mean([theirs[a] for a in members]), abs=0.1)


def test_training_goes_on_where_it_stopped(small, tmp_path, monkeypatch):
    from app.modules.hose.shiftmodel import training

    _, table, shapes = small
    monkeypatch.setattr(training, "watched", lambda skeletons: {table.skeleton[0]})
    plan = training.Plan("13C", "csp5", 0, 2, 1e-4)
    monkeypatch.setattr(training.Data, "batches", lambda self, chosen, atoms, rng=None: [chosen[n:n + 1] for n in range(len(chosen))])
    clock = iter(range(0, 10**6, 100))
    with monkeypatch.context() as slow:
        slow.setattr(training.time, "monotonic", lambda: next(clock))
        assert not training.train(plan, table, shapes, tmp_path, "cpu", 0.06)
    state = training.torch.load(tmp_path / "state.pt", weights_only=False)
    assert (state["epoch"], state["steps"]) == (0, 1)
    del state["plan"]["weak"], state["plan"]["cleaned"]  # as in trainings from before these existed
    training.torch.save(state, tmp_path / "state.pt")
    assert training.train(plan, table, shapes, tmp_path, "cpu", 1.0)
    model, kept = training.load(tmp_path / "model.pt", "cpu")
    assert kept == plan
    assert Counter(len(v) for v in training.predict(model, training.Data(table, shapes, "13C"), np.arange(3), plan, "cpu").values())


def test_structures_with_atoms_on_top_of_each_other_are_left_out(tmp_path):
    from app.modules.hose.shiftmodel.geometry import Shapes, save

    def made(distance):
        return np.array([53, 6], np.uint8), np.array([[0, 0, 0], [0, 0, distance]], np.float32), np.array([-1, -1], np.int16)

    save(tmp_path / "00000.npz", ["CI", "IC", "[I]C"], [made(2.1), made(0.3), made(2.2)])
    shapes = Shapes(tmp_path)
    assert list(shapes.place) == ["CI", "[I]C"] and shapes.range(shapes.place["[I]C"]) == (4, 6)


@pytest.mark.parametrize("given", (float("nan"), 1e6))
def test_a_molecule_without_possible_shifts_does_not_stop_or_spoil_the_training(small, tmp_path, monkeypatch, capsys, given):
    from app.modules.hose.shiftmodel import training

    _, table, shapes = small
    monkeypatch.setattr(training, "watched", lambda skeletons: set())
    plan = training.Plan("13C", "csp5", 0, 1, 1e-4)
    if given == 1e6:
        whole, honest = sum(len(a) for a in table[table.nucleus == "13C"].atoms), training.in_ppm

        def far_off(raw, plan):
            shifts = honest(raw, plan)
            return shifts + given * (torch.arange(len(raw)) < 2) if len(raw) == whole else shifts  # ethanol comes first, as the smallest

        torch = training.torch
        monkeypatch.setattr(training, "in_ppm", far_off)
    else:
        positions, (first, _) = shapes.positions.copy(), shapes.range(shapes.place["CCO"])
        positions[first + 1] = positions[first] + 1e-30  # the same place, as the 3D program does it
        monkeypatch.setattr(shapes, "positions", positions)
        data = training.Data(table, shapes, "13C")
        found = training.predict(training.network(plan), data, np.arange(len(data)), plan, "cpu")
        assert [data.smiles[n] for n, s in found.items() if not np.isfinite(s).all()] == ["CCO"]
    assert training.train(plan, table, shapes, tmp_path, "cpu", 1.0)
    model, _ = training.load(tmp_path / "model.pt", "cpu")
    assert all(p.isfinite().all() for p in model.parameters())
    assert "no possible shifts for ['CCO']" in capsys.readouterr().out


def test_conformers_are_averaged_by_energy(small, tmp_path):
    from app.modules.hose.shiftmodel import training
    from app.modules.hose.shiftmodel.geometry import KEPT, Shapes, save, shape

    drawn, table, _ = small
    made = [shape(s.smiles, 10) for s in drawn]
    assert all(m[1].shape == (len(m[0]), KEPT, 3) and m[3].sum() == pytest.approx(1) and (np.diff(m[3]) <= 0).all() for m in made)
    save(tmp_path / "00000.npz", [s.smiles for s in drawn], made)
    plan = training.Plan("13C", "csp5", 0, 1, 0.0)
    data, model = training.Data(table, Shapes(tmp_path), "13C"), training.network(plan)
    every = np.arange(len(data))
    wanted = 0
    for k in range(KEPT):
        data.pose = np.full(len(data), k)
        wanted = wanted + made[1][3][k] * training.predict(model, data, every, plan, "cpu")[1]
    assert training.average_over_conformers(model, data, every, plan, "cpu")[1] == pytest.approx(wanted, abs=0.01)
    data.draw(np.random.default_rng(0))
    assert all(data.shapes.shares[data.shape[n], data.pose[n]] > 0 for n in every)


def test_only_lists_that_fit_are_taken_from_the_full_nmrexp(small):
    import pandas as pd

    from app.modules.hose.shiftmodel import training

    _, table, shapes = small
    plan = training.Plan("13C", "csp5", 0, 1, 0.0)
    own = table[table.nucleus == "13C"].reset_index(drop=True)
    found = training.predict(training.network(plan), training.Data(own, shapes, "13C"), np.arange(len(own)), plan, "cpu")
    own["shifts"] = [(found[n] + 0.5).tolist() for n in range(len(own))]
    good, bad = own.assign(origin=training.CHECKED), own.assign(origin=training.CHECKED, shifts=[[s + 7 for s in x] for x in own.shifts])
    good["shifts"] = [(found[n] + 0.1).tolist() for n in range(len(own))]
    every = pd.concat([own, good, bad], ignore_index=True)
    assert training.fitting(training.Data(every, shapes, "13C"), plan, "cpu").tolist() == [True] * 6 + [False] * 3


def test_a_compound_is_read_from_a_paper(tmp_path, monkeypatch):
    import json
    import sys
    from types import SimpleNamespace

    from app.modules.hose.shiftmodel import papers

    text = ("<title>Ethyl 4\u2010methoxybenzoate (3a)</title><p>Colourless oil (91%). <sup>1</sup>H NMR (400 MHz, CDCl<sub>3</sub>) \u03b4 8.00 (d, <italic>J</italic> = 8.9 Hz, 2H), 6.91 (d, J = 8.9 Hz, 2H), "
            "4.35 (q, J = 7.1 Hz, 2H), 3.85 (s, 3H), 1.38 (t, J = 7.1 Hz, 3H). <sup>13</sup>C NMR (101 MHz, CDCl<sub>3</sub>) \u03b4 166.4, 163.3, 131.5 (2C), 122.9, 113.5 (d, J = 2.0 Hz), 60.6, 55.4, 14.4. "
            "HRMS (ESI) m/z: [M + H]<sup>+</sup> calcd for C<sub>10</sub>H<sub>13</sub>O<sub>3</sub> 181.0859, found 181.0861.</p>")
    (tmp_path / "xml").mkdir()
    (tmp_path / "xml" / "PMC1.xml").write_text(f"<body>{text}{text.replace('3a', '3b').replace('O<sub>3</sub> 181', 'O<sub>4</sub> 181')}</body>", encoding="utf-8")
    (tmp_path / "articles.json").write_text(json.dumps([{"pmcid": "PMC1", "doi": "10.1/x"}]))
    monkeypatch.setitem(sys.modules, "py2opsin", SimpleNamespace(py2opsin=lambda names: ["CCOC(=O)c1ccc(OC)cc1" if n == "Ethyl 4-methoxybenzoate" else "" for n in names]))
    reports = list(papers.reports(tmp_path))
    structures = papers.structures_of(reports)
    assert structures == ["CCOC(=O)c1ccc(OC)cc1", None]  # the second has another formula
    rows, _ = papers.entries(reports, structures, frozenset())
    assert [(r["nucleus"], r["solvent"], r["reference"]) for r in rows] == [("13C", 1, "10.1/x#0"), ("1H", 1, "10.1/x#1")]
    assert rows[0]["shifts"] == [166.4, 163.3, 131.5, 122.9, 113.5, 60.6, 55.4, 14.4]
    assert papers.entries(reports, structures, frozenset({rows[0]["skeleton"]}))[0] == []


def test_our_network_for_1h_takes_the_place_of_csp5_where_its_file_is(small, tmp_path, monkeypatch):
    from dataclasses import asdict

    import torch
    from rdkit import Chem

    from app.modules.hose import averaged
    from app.modules.hose.shiftmodel import training

    smiles = small[0][1].smiles
    monkeypatch.setenv("NMRKIT_CACHE", str(tmp_path))
    monkeypatch.delenv("SHIFT_MODEL_1H", raising=False)
    before = averaged.expected(smiles, "CDCl3")
    assert averaged.networks() == {"13C": "CSP5", "1H": "CSP5"}
    assert set(before["13C"]) == {a.GetIdx() for a in Chem.MolFromSmiles(smiles).GetAtoms() if a.GetSymbol() == "C"}
    assert all(0 < shift < 220 for shift in before["13C"].values())

    plan = training.Plan("1H", "csp5", 0, 1, 0.0)
    state = {k: v * 1.001 if v.is_floating_point() else v for k, v in training.network(plan).state_dict().items()}
    torch.save({"plan": asdict(plan), "state": state}, tmp_path / "shift-model-1H.pt")
    after = averaged.expected(smiles, "CDCl3")
    assert averaged.networks() == {"13C": "CSP5", "1H": "our own"}
    assert after["13C"] == before["13C"] and after["1H"].keys() == before["1H"].keys() and after["1H"] != before["1H"]


def test_a_peak_is_missing_only_if_the_table_agrees_with_csp5():
    from app.modules.hose.shiftmodel import faults

    predicted = np.array([10.0, 30.0, 50.0, 70.0, 90.0, 110.0, 130.0, 150.0, 170.0, 190.0])
    peaks = np.delete(predicted, [3, 6]) + 2.0  # shifted as a whole, without the signals 3 and 6
    assert faults.offset(predicted[:5], predicted[:5] + 2.0, "13C") == 0  # too few
    doubt, = faults.doubts([(5, "C", "13C", peaks, predicted)])
    assert doubt["signals"] == [3, 6]
    table = {3: (70.5, 5, 4), 6: (124.0, 6, 9), 0: (10.0, 6, 9)}  # of 6 the table says something else than CSP5
    found = faults.judged(doubt, [[n] for n in range(10)], peaks, lambda nucleus, atom: table.get(atom))
    assert found["missing"] == [3] and not found["left_out"]
    table[6] = (130.2, 5, 4)
    assert faults.judged(doubt, [[n] for n in range(10)], peaks, lambda nucleus, atom: table.get(atom))["left_out"]
    hidden = faults.judged(doubt, [[n] for n in range(10)], peaks, lambda nucleus, atom: table.get(atom), [(128.0, 131.0)])
    assert hidden["missing"] == [3, 6] and not hidden["left_out"]


def test_faults_are_taken_out_and_weak_atoms_count_more(small):
    import pandas as pd

    from app.modules.hose.shiftmodel import faults, training

    _, table, shapes = small
    table = table.rename_axis("row").reset_index()
    first, second = table.iloc[2], table.iloc[4]
    bad = pd.DataFrame([dict(row=2, smiles=first.smiles, nucleus=first.nucleus, offset=1.0, missing=[0], left_out=False),
                        dict(row=4, smiles=second.smiles, nucleus=second.nucleus, offset=0.0, missing=[0, 1], left_out=True)])
    clean = faults.without_faults(table, bad)
    assert len(clean) == len(table) - 1 and 4 not in set(clean.row)
    changed = clean[clean.row == 2].iloc[0]
    assert len(changed.atoms) == len(first.atoms) - 1 and changed.shifts == pytest.approx(np.array(first.shifts) - 1)
    with pytest.raises(ValueError):
        faults.without_faults(table, bad.assign(smiles="C"))
    assert faults.weak("CC=NC") == [1] and faults.weak("COC(C)OC") == [2] and faults.weak("CC(=O)N(C)C") == [4, 5] and faults.weak("CC(C)=O") == []
    data = training.Data(clean, shapes, "13C", 4.0)
    assert all(len(c) == len(a) for c, a in zip(data.counts, data.atoms))
