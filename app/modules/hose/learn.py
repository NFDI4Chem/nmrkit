"""Test whether a neural network learns shifts from the 3D surroundings of atoms.

The same small network is trained several times on the same assigned shifts. Once it sees only the drawing (atoms, bonds and
neighbours up to three bonds away, again and again), once also distances in a calculated 3D structure, once also the solvent.
A fourth one with 3D structures learns from people's assignments only, because the program's own matches lean on CSP5.
All of them, the lookup table and CSP5 are then asked for the signals of the fixed test group (testgroup.py), which none but CSP5 has seen.

This is a test, not a predictor in use: nothing is written to the bucket.
"""

from __future__ import annotations

import json
import multiprocessing
import sqlite3
from pathlib import Path

import numpy as np

from app.modules.dataset.common import UsageError
from app.modules.hose import csp5, table
from app.modules.hose.network import data, training

ORIGINS = {"author": "own spectra, assigned by people", "automatic": "own spectra, matched by program", "nmrshiftdb2": "nmrshiftdb2"}
TABLE, CSP5 = "lookup table", "CSP5"
DRAWS = 2000  # of the bootstrap


def reference_structures(root: Path, file: Path | None) -> dict[str, str]:
    """SMILES of the entries of nmrshiftdb2, numbered as hose build numbers them."""
    kept = root / "nmrshiftdb2.json"
    if kept.exists():
        return {entry: smiles for entry, (_, smiles) in json.loads(kept.read_text(encoding="utf-8")).items()}
    from app.modules.hose.build import read_reference

    entries = {e["id"]: (e["skeleton"], e["smiles"]) for e in read_reference(file)}
    kept.write_text(json.dumps(entries), encoding="utf-8")
    return {entry: smiles for entry, (_, smiles) in entries.items()}


def from_table(shifts: list[dict]) -> dict[int, float]:
    """The tested signals as the lookup table predicts them without the test group, as hose build judges it."""
    judged = table.of((s["origin"], s["skeleton"], (s["code_3d"], s["code_2d"]), s["nucleus"], s["shift"])
                      for s in shifts if not s["test"] and not s["flag"])
    return {s["row"]: p.shift for s in shifts if s["test"] == "tested"
            if (p := judged.predict(s["nucleus"], (s["code_3d"], s["code_2d"]), without=s["skeleton"]))}


def from_csp5(tested: list[dict], path: Path, jobs: int) -> dict[int, float]:
    """The tested signals as CSP5 predicts them, in the solvent of the spectrum."""
    try:
        store = csp5.Predictions(path)
        store.add(((s["smiles"], csp5.solvent_name(s["solvent"])) for s in tested), jobs)
    except ImportError as e:
        raise UsageError(f"--csp5 needs the package csp5: {e}") from e
    found = {}
    for s in tested:
        expected = store.get(s["smiles"], csp5.solvent_name(s["solvent"]))
        if expected and s["atom"] in expected[s["nucleus"]]:
            found[s["row"]] = expected[s["nucleus"]][s["atom"]].shift
    return found


def difference(off: np.ndarray, other: np.ndarray, skeletons: list[str]) -> tuple[float, float, float]:
    """The mean of off - other, and its 95% range if other compounds had been drawn. Signals of one compound stay together."""
    _, place = np.unique(skeletons, return_inverse=True)
    sums, sizes = np.bincount(place, off - other), np.bincount(place)
    draws = np.random.default_rng(0).integers(len(sums), size=(DRAWS, len(sums)))
    means = sums[draws].sum(1) / sizes[draws].sum(1)
    return float((off - other).mean()), *(float(x) for x in np.quantile(means, (0.025, 0.975)))


def compare(tested: list[dict], methods: dict[str, dict[int, float]]) -> list[dict]:
    """The errors of every method on the signals that all of them predict."""
    common = [s for s in tested if all(s["row"] in found for found in methods.values())]
    results = []
    for origin, label in ORIGINS.items():
        for nucleus in table.NUCLEI:
            own = [s for s in common if s["origin"] == origin and s["nucleus"] == nucleus]
            if not own:
                continue
            true, skeletons = np.array([s["shift"] for s in own]), [s["skeleton"] for s in own]
            off = {name: np.abs(np.array([found[s["row"]] for s in own]) - true) for name, found in methods.items()}
            for name, x in off.items():
                results.append({"tested_on": label, "nucleus": nucleus, "method": name, "signals": len(own), "compounds": len(set(skeletons)),
                                "mean_error": round(float(x.mean()), 3), "median_error": round(float(np.median(x)), 3),
                                "nine_in_ten_within": round(float(np.quantile(x, 0.9)), 3),
                                **{f"minus_{other}": [round(v, 3) for v in difference(x, off[other], skeletons)] for other in (TABLE, "flat", "3D") if other in off and other != name}})
    return results


def show(results: list[dict]) -> None:
    for r in results:
        against = r.get("minus_flat")
        print(f"{r['tested_on']:32} {r['nucleus']:4} {r['method']:30} mean {r['mean_error']:.3f}, median {r['median_error']:.3f}, 90% within {r['nine_in_ten_within']:.3f} ppm"
              + (f"; against flat {against[0]:+.3f} ({against[1]:+.3f} to {against[2]:+.3f})" if against else ""))


def learn(a, rules, s3=None) -> int:
    root = Path(a.root)
    root.mkdir(parents=True, exist_ok=True)
    if not Path(a.database).is_file():
        raise UsageError(f"{a.database} does not exist: run hose build, or unpack hose/corpus.sqlt.gz from the bucket")
    shifts = data.read_shifts(Path(a.database), reference_structures(root, a.nmrshiftdb2))
    tested = [s for s in shifts if s["test"] == "tested"]
    if not tested:
        raise UsageError(f"{a.database} was built without the test group: nothing to test on")
    packed, shapes = root / "packed", root / "shapes.sqlt"
    if not (packed / "about.json").exists():
        data.Shapes(shapes, a.geometries).fill((s["smiles"] for s in shifts if s["test"] != "left out"), a.jobs)
        data.pack(shifts, shapes, a.geometries, packed, a.jobs)

    jobs = [(name, seed) for seed in range(a.seeds) for name in a.variants]
    files = {job: root / "runs" / f"{job[0].replace(' ', '_').replace(',', '')}-{job[1]}.npz" for job in jobs}
    todo = [job for job in jobs if not files[job].exists()]
    at_once = min(len(todo), a.jobs) or 1
    with multiprocessing.get_context("spawn").Pool(at_once, maxtasksperchild=1) as pool:  # each training on its own cores
        pool.starmap(training.train, [(packed, name, a.epochs, seed, max(1, a.jobs // at_once), files[name, seed]) for name, seed in todo], chunksize=1)

    methods = {TABLE: from_table(shifts)}
    for name in a.variants:
        runs = [np.load(files[name, seed]) for seed in range(a.seeds)]
        methods[name] = dict(zip(runs[0]["row"].tolist(), np.mean([r["shift"] for r in runs], axis=0).tolist()))
    if a.csp5:
        methods[CSP5] = from_csp5(tested, a.csp5, a.jobs)
    results = compare(tested, methods)
    show(results)
    (root / "learn.json").write_text(json.dumps({"epochs": a.epochs, "seeds": a.seeds, "results": results}, indent=1), encoding="utf-8")
    with sqlite3.connect(root / "learn.sqlt") as db:  # signal by signal, to look closer
        db.execute("drop table if exists predicted")
        db.execute("create table predicted (row integer, method text, shift real, primary key (row, method)) without rowid")
        db.executemany("insert into predicted values (?, ?, ?)", [(row, name, float(x)) for name, found in methods.items() for row, x in found.items()])
    return 0
