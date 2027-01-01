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
