"""Which peaks belong to which atoms of a compound, for the dataset browser.

Three sources, which must stay apart for the person who looks at them:

    author        the assignments of the people who measured, from hose/shifts.csv.gz
    quick check   matched by a program with predicted shifts, from quickcheck/reports/<compound id>.json
    user          given in the browser, from assignments/<compound id>/<sample id>/<person>.json

Atoms are numbered from 0 in the order of the report's molfile, which is also what the app draws.
"""

from __future__ import annotations

import csv
import gzip
import io
import json
from collections import defaultdict
from collections.abc import Callable
from statistics import median

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
NUCLEI = ("13C", "1H")
ONE_DIMENSIONAL = {"1H": {"1h"}, "13C": {"13c", "dept"}}  # how the bags name these experiments
DETAILS = ("match", "spheres", "hose", "table", "csp5", "low", "high")  # of a signal, since the check has scores


def read_author_shifts(data: bytes) -> dict[str, list[dict]]:
    """The authors' rows of hose/shifts.csv.gz by compound."""
    found = defaultdict(list)
    with gzip.open(io.BytesIO(data), "rt", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["origin"] == "author":
                found[row["compound_id"]].append(row)
    return dict(found)


def key_of(mol: Chem.Mol | None) -> str:
    return Chem.MolToInchiKey(mol) if mol else ""


def table_numbering(report: dict) -> tuple[list[int], list[int]] | None:
    """From the atom numbers of the shift table, which follow the canonical SMILES, to those of the
    molfile, and the symmetry group of each atom. None if the drawing has lost its stereochemistry,
    because the order may then differ."""
    mol = Chem.MolFromMolBlock(report["molfile"])
    stated = {report["inchikey"], key_of(Chem.MolFromSmiles(report.get("smiles") or ""))}  # not always the same
    if mol is None or key_of(mol) not in stated:
        return None
    Chem.MolToSmiles(mol)
    order = list(mol.GetPropsAsDict(True, True)["_smilesAtomOutputOrder"])
    flat = Chem.Mol(mol)
    Chem.RemoveStereochemistry(flat)
    return order, list(Chem.CanonicalRankAtoms(flat, breakTies=False))


def scale_corrections(moved_scale: dict[str, str], scales: list[dict]) -> dict[str, dict[str, float]]:
    """How far the bags of these samples show their 1D spectra from where the files have them, by sample
    and nucleus, in ppm.

    `moved_scale` is the column of standardised/index.csv: the experiments whose scale was corrected.
    `scales` are the rows of review/scales.csv, the only place that has the amount.
    """
    found = defaultdict(lambda: defaultdict(list))
    for row in scales:
        kinds = {name.rsplit("_", 1)[-1] for name in moved_scale.get(row["id"], "").split(";")}
        if row["certain"] == "yes" and kinds & ONE_DIMENSIONAL.get(row["nucleus"], set()):
            found[row["id"]][row["nucleus"]].append(float(row["add_ppm"]))
    return {sid: {nucleus: median(added) for nucleus, added in by_nucleus.items()} for sid, by_nucleus in found.items()}


def assignments(report: dict, author_rows: list[dict], corrections: dict[str, dict[str, float]]) -> dict:
    signals = []
    for sample in report["samples"]:
        for nucleus in NUCLEI:
            result = sample.get(nucleus)
            off = still_off(result, corrections, sample["sample_id"], nucleus) if result else 0
            for s in result["signals"] if result else []:
                # The check may have moved the scale further than the bag, which is on the screen.
                shift = None if s["observed"] is None else round(s["observed"] - off, 3)
                signals.append({"sample": sample["sample_id"], "nucleus": nucleus, "atoms": [a - 1 for a in s["atoms"]],
                                "shift": shift, "origin": "quick check", "status": s["status"], "predicted": s["predicted"],
                                "off": None if shift is None else round(abs(s["observed"] - s["predicted"]), 2),
                                **{k: s[k] for k in DETAILS if "match" in s and k in s}})
    numbering = table_numbering(report) if author_rows else None
    if numbering:
        order, groups = numbering
        for row in author_rows:
            group = groups[order[int(row["atom"])]]
            signals.append({"sample": row["sample_id"], "nucleus": row["nucleus"], "shift": float(row["shift"]),
                            "atoms": [n for n, g in enumerate(groups) if g == group], "origin": "author", "status": "good"})
    return {"molfile": report["molfile"], "signals": signals}


def still_off(result: dict, corrections: dict[str, dict[str, float]], sid: str, nucleus: str) -> float:
    """What is left of the scale error that the quick check found, when the bag has corrected its part."""
    return round(result["moved"] - corrections.get(sid, {}).get(nucleus, 0), 3)


def symmetry(molfile: str) -> list[int]:
    """A number for each atom, the same for those that only the drawing tells apart."""
    mol = Chem.MolFromMolBlock(molfile)
    if mol is None:
        return []
    Chem.RemoveStereochemistry(mol)
    return list(Chem.CanonicalRankAtoms(mol, breakTies=False))


def problem_with(molfile: str, nucleus: str, atoms: list[int]) -> str:
    """Why these atoms, counted from 1, cannot have a signal of this nucleus. Empty if they can."""
    mol = Chem.MolFromMolBlock(molfile)
    if mol is None:
        return "The structure cannot be read"
    if any(not 1 <= n <= mol.GetNumAtoms() for n in atoms):
        return "The structure has no such atom"
    found = [mol.GetAtomWithIdx(n - 1) for n in atoms]
    if nucleus == "13C" and any(a.GetSymbol() != "C" for a in found):
        return "Only carbon atoms have a 13C signal"
    if nucleus == "1H" and any(not a.GetTotalNumHs() for a in found):
        return "An atom without hydrogen has no 1H signal"
    return ""


def to_current(stored: dict, molfile: str) -> dict[int, int] | None:
    """From the atom numbers of a saved file to those of today's molfile, both from 1. None if the
    structure has changed."""
    old, new = Chem.MolFromMolBlock(stored["molfile"]), Chem.MolFromMolBlock(molfile)
    if old is None or new is None or old.GetNumAtoms() != new.GetNumAtoms():
        return None
    if stored["molfile"] == molfile:
        return {n: n for n in range(1, new.GetNumAtoms() + 1)}
    match = new.GetSubstructMatch(old, useChirality=True)
    return {n + 1: at + 1 for n, at in enumerate(match)} if match else None


def as_shown(assignment: dict, corrections: dict[str, float]) -> dict:
    """An assignment at the place where the spectrum shows the peak today. The scale may have been corrected since."""
    added = assignment.get("added", 0)
    shift = round(assignment["shift"] + corrections.get(assignment["nucleus"], 0) - added, 4)
    return {**{k: v for k, v in assignment.items() if k != "added"}, "shift": shift}


def of_users(files: list[dict], molfile: str, corrections: dict[str, dict[str, float]]) -> list[dict]:
    """What people assigned, with the atoms counted from 0 in today's molfile. `lost` counts those
    whose structure has changed since."""
    found = []
    for stored in files:
        numbers = to_current(stored, molfile)
        found.append({"sample": stored["sample_id"], "person": stored["person"], "updated": stored["updated"],
                      "lost": 0 if numbers else len(stored["assignments"]),
                      "assignments": [{**as_shown(a, corrections.get(stored["sample_id"], {})), "atoms": sorted(numbers[n] - 1 for n in a["atoms"])}
                                      for a in stored["assignments"]] if numbers else []})
    return found


def assessment(report: dict, corrections: dict[str, dict[str, float]]) -> dict | None:
    """What the quick check concluded, for each sample and nucleus. Shifts as the spectrum shows them."""
    if not report:
        return None

    def results(sample: dict) -> list[dict]:
        found = [(nucleus, sample[nucleus], still_off(sample[nucleus], corrections, sample["sample_id"], nucleus)) for nucleus in NUCLEI if sample.get(nucleus)]
        return [{"nucleus": nucleus, **{k: r[k] for k in ("solvent", "verdict", "reason", "mean_deviation")},
                 **{k: r[k] for k in ("score", "counts") if k in r},
                 "expected": sum(s["status"] != "under solvent" for s in r["signals"]), "found": sum(s["observed"] is not None for s in r["signals"]),
                 "peaks": [round(p - off, 3) for p in r.get("peaks", [])],
                 "moved": off if r["moved"] else 0,  # the bag may have corrected what the check did not notice
                 "unexplained": [round(p - off, 3) for p in r["unexplained"]]} for nucleus, r, off in found]

    return {"verdict": report["verdict"], **({"method": report["method"]} if "method" in report else {}), "samples": [
        {"sample": s["sample_id"], "verdict": s["verdict"], "notes": s["notes"], "results": results(s),
         **({"authors": from_zero(s["assignment_check"])} if s.get("assignment_check") else {})} for s in report["samples"]]}


def from_zero(check: dict) -> dict:
    """The check of the authors' assignments, with the atoms as the browser counts them."""
    def moved(items: list[dict], convert: Callable) -> list[dict]:
        return [{**item, "atoms": convert(item["atoms"])} for item in items]

    def less(atoms: list[int]) -> list[int]:
        return [a - 1 for a in atoms]

    return {**check, "rows": moved(check["rows"], less), "issues": moved(check["issues"], less),
            "swaps": moved(check["swaps"], lambda pair: [less(atoms) for atoms in pair])}


def of_compound(report: bytes | None, author_rows: list[dict], user_files: list[dict] = (), corrections: dict[str, dict[str, float]] = {}) -> dict:
    parsed = json.loads(report) if report else {}
    found = assignments(parsed, author_rows, corrections) if parsed.get("molfile") else {"molfile": "", "signals": []}
    return {**found, "check": assessment(parsed, corrections), "groups": symmetry(found["molfile"]), "users": of_users(user_files, found["molfile"], corrections)}
