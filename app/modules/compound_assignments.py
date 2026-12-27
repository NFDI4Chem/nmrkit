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

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
NUCLEI = ("13C", "1H")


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


def assignments(report: dict, author_rows: list[dict]) -> dict:
    signals = []
    for sample in report["samples"]:
        for nucleus in NUCLEI:
            result = sample.get(nucleus)
            for s in result["signals"] if result else []:
                # The check may have moved the scale; the spectrum on the screen still has the old one.
                shift = None if s["observed"] is None else round(s["observed"] - result["moved"], 3)
                signals.append({"sample": sample["sample_id"], "nucleus": nucleus, "atoms": [a - 1 for a in s["atoms"]],
                                "shift": shift, "origin": "quick check", "status": s["status"], "predicted": s["predicted"],
                                "off": None if shift is None else round(abs(s["observed"] - s["predicted"]), 2)})
    numbering = table_numbering(report) if author_rows else None
    if numbering:
        order, groups = numbering
        for row in author_rows:
            group = groups[order[int(row["atom"])]]
            signals.append({"sample": row["sample_id"], "nucleus": row["nucleus"], "shift": float(row["shift"]),
                            "atoms": [n for n, g in enumerate(groups) if g == group], "origin": "author", "status": "good"})
    return {"molfile": report["molfile"], "signals": signals}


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


def of_users(files: list[dict], molfile: str) -> list[dict]:
    """What people assigned, with the atoms counted from 0 in today's molfile. `lost` counts those
    whose structure has changed since."""
    found = []
    for stored in files:
        numbers = to_current(stored, molfile)
        found.append({"sample": stored["sample_id"], "person": stored["person"], "updated": stored["updated"],
                      "lost": 0 if numbers else len(stored["assignments"]),
                      "assignments": [{**a, "atoms": sorted(numbers[n] - 1 for n in a["atoms"])} for a in stored["assignments"]] if numbers else []})
    return found


def assessment(report: dict) -> dict | None:
    """What the quick check concluded, for each sample and nucleus. Shifts as the spectrum shows them."""
    if not report:
        return None

    def results(sample: dict) -> list[dict]:
        found = [(nucleus, sample[nucleus]) for nucleus in NUCLEI if sample.get(nucleus)]
        return [{"nucleus": nucleus, **{k: r[k] for k in ("solvent", "verdict", "reason", "mean_deviation", "moved")},
                 "unexplained": [round(p - r["moved"], 3) for p in r["unexplained"]]} for nucleus, r in found]

    return {"verdict": report["verdict"], "samples": [
        {"sample": s["sample_id"], "verdict": s["verdict"], "notes": s["notes"], "results": results(s)} for s in report["samples"]]}


def of_compound(report: bytes | None, author_rows: list[dict], user_files: list[dict] = ()) -> dict:
    parsed = json.loads(report) if report else {}
    found = assignments(parsed, author_rows) if parsed.get("molfile") else {"molfile": "", "signals": []}
    return {**found, "check": assessment(parsed), "groups": symmetry(found["molfile"]), "users": of_users(user_files, found["molfile"])}
