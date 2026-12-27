"""Which peaks belong to which atoms of a compound, for the dataset browser.

Two sources, which must stay apart for the person who looks at them:

    author        the assignments of the people who measured, from hose/shifts.csv.gz
    quick check   matched by a program with predicted shifts, from quickcheck/reports/<compound id>.json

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
                                "shift": shift, "origin": "quick check", "status": s["status"]})
    numbering = table_numbering(report) if author_rows else None
    if numbering:
        order, groups = numbering
        for row in author_rows:
            group = groups[order[int(row["atom"])]]
            signals.append({"sample": row["sample_id"], "nucleus": row["nucleus"], "shift": float(row["shift"]),
                            "atoms": [n for n, g in enumerate(groups) if g == group], "origin": "author", "status": "good"})
    return {"molfile": report["molfile"], "signals": signals, "note": ""}


def of_compound(report: bytes | None, author_rows: list[dict]) -> dict:
    parsed = json.loads(report) if report else {}
    if parsed.get("molfile"):
        return assignments(parsed, author_rows)
    notes = [note for sample in parsed.get("samples", []) for note in sample.get("notes", [])]
    return {"molfile": "", "signals": [], "note": notes[0] if notes else ""}
