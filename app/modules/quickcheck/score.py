"""The assessment as nmrXiv shows it: a score from 1 to 10 for each nucleus, and a check of the authors' assignments.

The rules are those of nmr-cli's validate-assignments, which nmrXiv uses. Four things differ: the expected shifts are our
own, the limits are the narrower ones of compare.OWN, the mean deviation of 1H counts ten times as much as that of
13C, as all its limits are a tenth, and the points for atoms that are off are relative to the number of atoms. With a
fixed price for each, a large molecule scored 1 although its spectrum fits.
"""

from __future__ import annotations

import sqlite3
import threading
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean, median

from rdkit import Chem

from app.modules.hose.structures import number
from app.modules.quickcheck.compare import OWN, RELIABLE_SPHERES, UNCLEAR, Comparison, room
from app.modules.quickcheck.structure import Structure

MATCH, BORDERLINE, MISMATCH, MISSING, IMPOSSIBLE = "match", "borderline", "mismatch", "missing", "impossible"
WORDS = {"good": MATCH, "far": BORDERLINE, "not found": MISSING, "under solvent": None}
POINTS_PER_PPM = {"13C": 0.5, "1H": 5.0}
POINTS = {MATCH: 0, BORDERLINE: 1, MISMATCH: 2, MISSING: 2}
ROUGH = 2  # spheres; such atoms cost half the points
OK, REVIEW, FAIL, NOT_ASSESSABLE = "ok", "review", "fail", "not_assessable"
SWAP_GAIN = {"13C": 2.0, "1H": 0.2}  # ppm by which an exchange must lower the deviations
SWAP_GAP = {"13C": 0.5, "1H": 0.05}  # ppm between the expected shifts
SWAPS = 10  # the most to list
EQUIVALENT = {"13C": 0.5, "1H": 0.05}  # ppm between equivalent atoms
OFFSET = {"13C": 1.0, "1H": 0.1}  # median deviation from which the reference is suspected
ENOUGH = 3  # reliable shifts to tell an offset


def carbons(structure: Structure, nucleus: str) -> list[int]:
    """The atoms that should have a signal, from 0: carbons, or carbons with hydrogens."""
    return [a.GetIdx() for a in structure.mol.GetAtoms() if a.GetAtomicNum() == 6 and (nucleus == "13C" or a.GetTotalNumHs())]


def score(result: Comparison, structure: Structure, nucleus: str) -> dict:
    """Atoms are counted, not signals, and their share decides. No score where the spectrum says too little to judge."""
    counts, lost, off = dict.fromkeys((MATCH, BORDERLINE, MISMATCH, MISSING, IMPOSSIBLE), 0), 0.0, []
    for s in result.signals:
        word = WORDS[s.status]
        if word is None:
            continue
        counts[word] += len(s.atoms)
        lost += POINTS[word] * len(s.atoms) * (0.5 if s.spheres <= ROUGH else 1)
        if s.observed is not None:
            off += [abs(s.observed - s.predicted)] * len(s.atoms)
    counts[IMPOSSIBLE] = len(carbons(structure, nucleus)) - sum(len(s.atoms) for s in result.signals)
    points = 1
    if off:
        seen = counts[MATCH] + counts[BORDERLINE] + counts[MISSING]
        points = 10 - POINTS_PER_PPM[nucleus] * mean(off) - 10 * lost / (POINTS[MISSING] * seen)  # nothing is left if all are missing
    return {"score": None if result.verdict == UNCLEAR else max(1, min(10, round(points))), "counts": counts}


class Assigned:
    """The shifts that authors assigned, from the corpus that `hose build` writes, on its scale."""

    def __init__(self, corpus: Path):
        self.db, self.lock = sqlite3.connect(f"file:{corpus}?mode=ro", uri=True, check_same_thread=False), threading.Lock()
        self.samples = {tuple(row) for row in self.db.execute("select distinct compound_id, reference from shifts where origin = 'author'")}
        self.db.execute("create temp table of_authors as select compound_id, reference, nucleus, atom, shift from shifts where origin = 'author'")
        self.db.execute("create index temp.of_sample on of_authors (compound_id, reference)")

    def get(self, compound: str, sample: str, structure: Structure) -> list[tuple[str, int, float]]:
        """(nucleus, atom from 0 in the structure, shift)."""
        if (compound, sample) not in self.samples or not (numbered := number(structure.mol)):
            return []
        atoms = {n: atom for atom, n in numbered[1].items()}
        with self.lock:
            return [(nucleus, atoms[n], shift) for nucleus, n, shift in self.db.execute(
                "select distinct nucleus, atom, shift from of_authors where compound_id = ? and reference = ?", (compound, sample)) if n in atoms]


def status_of(deviation: float, spheres: int, nucleus: str) -> str:
    if deviation <= OWN.good[nucleus] * room(spheres):
        return OK
    return REVIEW if deviation <= OWN.accepted[nucleus] * room(spheres) else FAIL


def swaps(rows: list[dict], nucleus: str) -> list[dict]:
    """Pairs of assignments that fit clearly better the other way round. A hint, not a correction."""
    found = []
    for a, b in combinations([r for r in rows if r["predicted"] is not None and r["spheres"] >= RELIABLE_SPHERES and not r["reasons"]], 2):
        if abs(a["predicted"] - b["predicted"]) <= SWAP_GAP[nucleus]:
            continue
        after = abs(a["shift"] - b["predicted"]), abs(b["shift"] - a["predicted"])
        gain = abs(a["shift"] - a["predicted"]) + abs(b["shift"] - b["predicted"]) - sum(after)
        if gain >= SWAP_GAIN[nucleus] and max(after) <= OWN.accepted[nucleus]:
            found.append({"nucleus": nucleus, "atoms": [a["atoms"], b["atoms"]], "gain": round(gain, 2)})
    return found


def offset_of(deviations: list[float], nucleus: str) -> float | None:
    """How far the whole scale seems to be off. None unless most shifts deviate by about the same."""
    if len(deviations) < ENOUGH:
        return None
    middle = median(deviations)
    alike = median(abs(d - middle) for d in deviations) <= abs(middle) / 2
    return round(middle, 2) if alike and abs(middle) > OFFSET[nucleus] else None


def check_nucleus(assigned: list[tuple[int, float]], structure: Structure, predictions: dict[int, dict], nucleus: str) -> tuple[list, list, list, float | None]:
    """Rows, swaps, issues and offset. `predictions` are by carbon."""
    together, shifts_of = defaultdict(set), defaultdict(set)
    for atom, shift in assigned:
        together[structure.groups[atom], shift].add(atom)
        shifts_of[atom].add(shift)
    rows, issues = [], []

    def issue(kind: str, atoms) -> None:
        if atoms:
            issues.append({"type": kind, "nucleus": nucleus, "atoms": sorted(a + 1 for a in atoms)})

    for (_, shift), atoms in sorted(together.items(), key=lambda x: -x[0][1]):
        row = {"nucleus": nucleus, "atoms": sorted(a + 1 for a in atoms), "shift": shift, "predicted": None, "spheres": None,
               "status": NOT_ASSESSABLE, "reasons": []}
        rows.append(row)
        if not (known := [predictions[a] for a in atoms if a in predictions]):
            continue
        row["predicted"], row["spheres"] = round(mean(p["shift"] for p in known), 2), min(p["spheres"] for p in known)
        compared = shift
        if nucleus == "1H" and len(both := set().union(*(shifts_of[a] for a in atoms))) > 1:  # two hydrogens of one carbon; there is one prediction for both
            compared = mean(both)
            row["reasons"].append("diastereotopic_pair_mean")
        row["status"] = status_of(abs(compared - row["predicted"]), row["spheres"], nucleus)
        if row["status"] == FAIL and row["spheres"] < RELIABLE_SPHERES:
            row["status"] = REVIEW
            row["reasons"].append("low_confidence_prediction")
    expected = carbons(structure, nucleus)
    covered = {structure.groups[a] for a, _ in assigned}
    issue("missing_signal", [a for a in expected if structure.groups[a] not in covered])
    issue("prediction_impossible", {a for a, _ in assigned if a not in predictions})
    if not Chem.FindMolChiralCenters(structure.mol, includeUnassigned=True):  # beside a stereocentre, atoms that look equivalent can differ
        for group in covered:
            same = {a for a, _ in assigned if structure.groups[a] == group}
            values = [mean(shifts_of[a]) for a in same]
            if max(values) - min(values) > EQUIVALENT[nucleus]:
                issue("equivalence_violation", same)
    sure = [r["shift"] - r["predicted"] for r in rows if r["predicted"] is not None and r["spheres"] >= RELIABLE_SPHERES]
    return rows, swaps(rows, nucleus), issues, offset_of(sure, nucleus)


def check_assignments(assigned: list[tuple[str, int, float]], structure: Structure, predictions: dict[str, dict[int, dict]]) -> dict:
    """Each shift against what is expected for the atom the authors gave it to."""
    rows, exchanges, issues, offsets = [], [], [], {}
    for nucleus in ("13C", "1H"):
        offsets[nucleus] = None
        if own := [(atom, shift) for n, atom, shift in assigned if n == nucleus]:
            found = check_nucleus(own, structure, predictions[nucleus], nucleus)
            rows, exchanges, issues, offsets[nucleus] = rows + found[0], exchanges + found[1], issues + found[2], found[3]
    assessed = [r for r in rows if r["status"] != NOT_ASSESSABLE]
    if all(r["spheres"] <= ROUGH for r in assessed):
        result = NOT_ASSESSABLE
    elif any(r["status"] == FAIL for r in assessed):
        result = "inconsistent"
    elif exchanges or any(r["status"] == REVIEW for r in assessed) or any(i["type"] == "equivalence_violation" for i in issues):
        result = "review"
    else:
        result = "consistent"
    return {"result": result, "rows": rows, "swaps": sorted(exchanges, key=lambda s: -s["gain"] / SWAP_GAIN[s["nucleus"]])[:SWAPS], "issues": issues,
            "offset": offsets}
