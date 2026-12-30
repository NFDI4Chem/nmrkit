"""What the view of a result shows: the calls made for a sample, its structures with all shifts, and its spectra in a small form.

The calls are kept in the folder of the sample, so they are deleted together with it. Nothing is kept for examples, which everybody uses.
"""

from __future__ import annotations

import gzip
import json
import threading
import time
import zipfile
from base64 import b64encode
from pathlib import Path

import numpy as np
from rdkit import Chem

from app.modules.elucidation import solver, spectra

STEPS = "steps.jsonl"
MOST_STEPS = 100
SAME = 0.05  # ppm; the assistant repeats the shifts that it was given
POINTS = 3000  # of a 1D spectrum
CELLS = (300, 480)  # of a 2D spectrum, 13C and 1H
writing = threading.Lock()


def note(folder: Path | None, kind: str, began: float, **what) -> None:
    """Keeps a call for an uploaded sample. The sample can be deleted at any time; then there is nothing to keep."""
    if not folder or not (folder / "uploaded").exists():
        return
    step = {"kind": kind, "at": round(began, 1), "seconds": round(time.time() - began, 1), **what}
    with writing:
        file = folder / STEPS
        try:
            lines = file.read_text(encoding="utf-8").splitlines() if file.exists() else []
            new = file.with_suffix(".new")
            new.write_text("\n".join([*lines, json.dumps(step, separators=(",", ":"))][-MOST_STEPS:]) + "\n", encoding="utf-8")
            new.replace(file)
        except FileNotFoundError:
            pass


def steps_of(folder: Path) -> list[dict]:
    try:
        return [json.loads(line) for line in (folder / STEPS).read_text(encoding="utf-8").splitlines()]
    except FileNotFoundError:
        return []


def _shifts(rows: list[dict]) -> list[dict]:
    return [{"n": r["atom"], "measured": r["measured"], "predicted": round(r["predicted"], 1), "usual": round(r["usual"], 1)} for r in rows]


def solved(p: solver.Problem, answer: dict, details: list[dict]) -> dict:
    """What is kept of a run of the structure generator. `numbers` gives the number in the problem of each atom of the SMILES."""
    structures = [{"smiles": d["smiles"], "misfit": round(d["misfit"], 1), "mean_error": solver.compared(d["rows"])["mean_error"], "numbers": d["numbers"], "shifts": _shifts(d["rows"])}
                  for d in details]
    ran = answer["status"] != "not run"
    return {k: answer[k] for k in ("status", "assignments_found", "different_structures", "assumed", "problems", "next") if k in answer} | {
        "problem": p.model_dump(exclude_defaults=True), "input": solver.lsd_file(p).splitlines() if ran else [], "structures": structures}


def bare(smiles: str) -> str:
    """The structure without stereochemistry, in which LSD's structures are written."""
    mol = Chem.MolFromSmiles(smiles)
    return Chem.MolToSmiles(mol, isomericSmiles=False) if mol else ""


def placed(smiles: str, carbons: list[dict], predictor) -> dict | None:
    """A structure that is not among those of the last run: its carbons get the measured lines that fit best."""
    smiles = bare(smiles)
    mol = Chem.MolFromSmiles(smiles)
    if not smiles or not mol:
        return None
    free = {}
    for c in carbons:
        free.setdefault(c["ppm"], []).append(c["n"])
    found = solver.check(smiles, sorted(free), predictor)
    numbers, shifts = [0] * mol.GetNumAtoms(), []
    for c in found.get("carbons", []):
        if "measured" not in c:
            continue
        for atom, n in zip(c["atoms"], free[c["measured"]] + free[c["measured"]][-1:] * len(c["atoms"])):
            numbers[atom] = n
            shifts.append({"n": n, "measured": c["measured"], "predicted": c["predicted"], "usual": c["usual_error"]})
    if not any(numbers):
        return None
    return {"smiles": smiles, "misfit": None, "mean_error": found.get("mean_error"), "numbers": numbers, "shifts": shifts}


def _carbons(read: dict, problem: dict) -> list[dict]:
    """The carbons in the numbering of the problem if there is one, with what the spectra say about each."""
    seen = read.get("carbons", [])
    if not problem:
        return [{"n": c["n"], "ppm": c["ppm"], "type": c["type"], "protons": c.get("protons", [])} for c in seen]
    found = []
    for n, c in enumerate(problem["carbons"], 1):
        near = min(seen, key=lambda s: abs(s["ppm"] - c["ppm"]), default=None)
        found.append({"n": n, "ppm": c["ppm"], "type": {0: "C", 1: "CH"}.get(c["h"], f"CH{c['h']}"),
                      "protons": near.get("protons", []) if near and abs(near["ppm"] - c["ppm"]) <= SAME else []})
    return found


def _correlations(read: dict, problem: dict, carbons: list[dict]) -> list[dict]:
    """Those given to the structure generator, then those that the spectra show besides them. Without a problem all are of the second kind."""
    of = {s["n"]: [c["n"] for c in carbons if abs(c["ppm"] - s["ppm"]) <= SAME] for s in read.get("carbons", [])}
    peaks = [{"type": "HMBC", "from": of[link["proton_on"]], "to": sorted({n for m in p["to"] for n in of[m]}), "height": p["height"], "used": False}
             for link in read.get("hmbc", []) for p in link["peaks"]]
    peaks += [{"type": "COSY", "from": of[a], "to": of[b], "used": False} for a, b in read.get("cosy", [])]
    given = [{"type": "HMBC", "from": [h["proton_on"]], "to": h["carbons"], "used": True} for h in problem.get("hmbc", [])]
    given += [{"type": "COSY", "from": [a], "to": [b], "used": True} for a, b in problem.get("cosy", [])]
    for g in given:
        for p in peaks:
            ends = [(p["from"], p["to"])] + ([(p["to"], p["from"])] if p["type"] == "COSY" else [])
            if p["type"] == g["type"] and any(set(g["from"]) & set(a) and set(g["to"]) & set(b) for a, b in ends):
                p["used"] = True
                if "height" in p:
                    g["height"] = max(p["height"], g.get("height", 0))
    return given + [p for p in peaks if not p["used"] and p["from"] and p["to"]]


def _bonds(structure: dict, correlations: list[dict]) -> list[int | None]:
    """Over how many bonds each correlation goes in a structure, the shortest way if it is ambiguous: from proton to carbon, or from proton to proton."""
    mol = Chem.MolFromSmiles(structure["smiles"])
    if not mol or mol.GetNumAtoms() != len(structure["numbers"]):
        return [None] * len(correlations)
    away = Chem.GetDistanceMatrix(mol)
    atoms: dict[int, list[int]] = {}
    for atom, n in enumerate(structure["numbers"]):
        atoms.setdefault(n, []).append(atom)
    found = []
    for c in correlations:
        ways = [int(away[a, b]) for x in c["from"] for y in c["to"] for a in atoms.get(x, []) for b in atoms.get(y, [])]
        found.append(min(ways) + (1 if c["type"] == "HMBC" else 2) if ways and min(ways) < mol.GetNumAtoms() else None)  # RDKit gives 1e8 between separate parts
    return found


def run_with(steps: list[dict], smiles: str) -> dict:
    """The last run of the structure generator that gave this structure, else the last one that gave any."""
    runs = [s for s in reversed(steps) if s["kind"] == "solve" and s.get("structures")]
    return next((r for r in runs if any(s["smiles"] == smiles for s in r["structures"])), runs[0] if runs else {})


def weight(formula: str) -> float | None:
    table = Chem.GetPeriodicTable()
    try:
        return round(sum(table.GetAtomicWeight(e) * n for e, n in spectra.formula_of(formula).items()), 2)
    except (ValueError, RuntimeError):
        return None


def view(folder: Path, days: int, shown: dict | None = None) -> dict:
    """Everything the view shows besides the spectra. `shown` is a proposal that is not kept, for an example."""
    steps = steps_of(folder)
    last = lambda kind, key: next((s for s in reversed(steps) if s["kind"] == kind and s.get(key)), {})  # noqa: E731
    read, proposal = last("read", "carbons"), shown or last("show", "kind")
    run = run_with(steps, proposal.get("smiles", ""))
    problem = run.get("problem", {})
    carbons = _carbons(read, problem)
    structures = [dict(s) for s in run.get("structures", [])]
    if proposal.get("structure"):
        structures.append(dict(proposal["structure"]))
    if best := next((s for s in structures if s["smiles"] == proposal.get("smiles")), None) or next(iter(structures), None):
        best["proposed"] = True
    correlations = _correlations(read, problem, carbons)
    for s in structures:
        s["bonds"] = _bonds(s, correlations)
    formula = problem.get("formula") or read.get("formula") or ""
    uploaded = folder / "uploaded"
    kinds = spectra.experiments(folder)
    return {
        "sample": folder.name, "formula": formula, "weight": weight(formula) if formula else None, "solvent": read.get("solvent", ""),
        "until": round(uploaded.stat().st_mtime + days * 86400) if uploaded.exists() else None,
        "spectra": [k for k in ("13c", "1h", "dept135", "dept90", "apt", "hsqc", "hmbc", "cosy") if k in kinds],
        "carbons": carbons, "others": [o["element"] for o in problem.get("others", [])], "protons": read.get("proton_signals", []),
        "structures": structures, "correlations": correlations, "remarks": proposal.get("remarks", []), "notes": read.get("notes", []),
        # the steps, without what is given above
        "steps": [{k: v for k, v in s.items() if k in ("kind", "at", "seconds", "status", "assignments_found", "different_structures", "assumed", "problems", "input", "smiles", "mean_error")}
                  | ({"carbons": len(s.get("carbons", []))} if s["kind"] == "read" else {})
                  | ({"hmbc": len(s["problem"].get("hmbc", [])), "cosy": len(s["problem"].get("cosy", [])), "last": s is run} if s["kind"] == "solve" else {}) for s in steps],
    }


def spectrum(folder: Path, kind: str) -> dict | None:
    """One spectrum, small enough for a drawing: the highest and lowest value of each step of a 1D, the strongest of each cell of a 2D."""
    from app.modules.elucidation.reader import BrukerReader

    found = spectra.experiments(folder).get(kind)
    if not found:
        return None
    if kind in ("hsqc", "hmbc", "cosy"):
        s = BrukerReader.read_2d(found[0])
        data = np.asarray(s.data, float)
        noise = 1.4826 * float(np.median(np.abs(data - np.median(data)))) or 1.0
        (rows, cols), scales = CELLS if kind != "cosy" else (CELLS[1], CELLS[1]), (s.f1_ppm_scale, s.f2_ppm_scale)
        for axis, most in enumerate((rows, cols)):
            step = -(-data.shape[axis] // most)
            starts = np.arange(0, data.shape[axis], step)
            high, low = np.maximum.reduceat(data, starts, axis), np.minimum.reduceat(data, starts, axis)
            data = np.where(high >= -low, high, low)
        level = np.clip(np.log2(np.maximum(np.abs(data) / (4 * noise), 1)) * 12, 0, 127)  # 12 for each doubling above the noise
        cells = (128 + np.sign(data) * level).astype(np.uint8)
        return {"kind": kind, "f1": [round(float(scales[0][i]), 3) for i in (0, -1)], "f2": [round(float(scales[1][i]), 3) for i in (0, -1)],
                "rows": cells.shape[0], "cols": cells.shape[1], "cells": b64encode(cells.tobytes()).decode()}
    s = BrukerReader.read_1d(found[0])
    data, ppm = np.asarray(s.data, float), np.asarray(s.ppm_scale, float)
    data = data - np.median(data)
    starts = np.arange(0, len(data), max(1, len(data) // POINTS))
    top = float(np.abs(data).max()) or 1.0
    high, low = (np.round(f.reduceat(data, starts) / top * 1e4).astype(int).tolist() for f in (np.maximum, np.minimum))
    return {"kind": kind, "from": round(float(ppm[0]), 3), "to": round(float(ppm[-1]), 3), "high": high, "low": low}


def pack(folder: Path, only: str, out) -> int:
    """Writes the processed spectra, all or of one kind, as a zip file for NMRium; raw data only where nothing is processed.
    `out` is an open file, because a sample can be hundreds of megabytes. Returns the size."""
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for processed in (True, False):
            for kind, folders in spectra.experiments(folder, processed).items():
                if only and kind != only:
                    continue
                for experiment in folders:
                    for file in sorted(experiment.rglob("*")):
                        if file.is_file() and file.name != spectra.MADE_HERE and not (processed and file.name in ("fid", "ser", "nuslist")):
                            archive.write(file, f"{folder.name}/{experiment.name}_{kind}/{file.relative_to(experiment)}")
    size = out.tell()
    out.seek(0)
    return size


def small(content: dict) -> bytes:
    return gzip.compress(json.dumps(content, separators=(",", ":")).encode(), 5)
