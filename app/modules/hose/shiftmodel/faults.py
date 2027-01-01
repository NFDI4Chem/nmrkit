"""Faulty peak lists of the training data, and atoms whose shifts the network often misses.

Lists of papers sometimes lack a signal, belong to another compound or are shifted as a whole. A signal is left out only if
CSP5 and the lookup table, which know it from other compounds, agree on its shift and the list has no such peak. What only
CSP5 misses stays in: there the network may be wrong, and it should learn from it.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

import numpy as np
from rdkit import Chem

from app.modules.hose.shiftmodel.lists import paired

FAR = {"13C": 3.0, "1H": 0.3}  # ppm; no peak this near: missing
SHIFTED = {"13C": 0.7, "1H": 0.07}  # ppm; a list further off as a whole is moved back
LEAST = 8  # paired signals that an offset needs
SPHERES, COMPOUNDS = 4, 2  # what the lookup table must know of an atom
LIST_FAULTY = (2, 0.15)  # missing signals, and their share of those the table knows, from which the whole list is left out
# Kinds of atoms with many errors above FAR on recent papers; the first atom is the one that counts.
WEAK = ("[CX3;!a]=[N,S]", "[CX3;!a]([O,N])=[C;!a]", "[CX4]([O,N,S])[O,N,S]", "[CX4;!H0][NX3;H0]C=O")
PATTERNS = [Chem.MolFromSmarts(p) for p in WEAK]


def offset(predicted: np.ndarray, peaks: np.ndarray, nucleus: str) -> float:
    """How far a list is shifted as a whole; 0 if it is not, or if this is not clear."""
    signals, found = paired(predicted, peaks, nucleus)
    off = found - predicted[signals]
    if len(off) < LEAST:
        return 0.0
    low, middle, high = np.percentile(off, [25, 50, 75])
    return float(middle) if abs(middle) > SHIFTED[nucleus] and high - low < 2 * SHIFTED[nucleus] else 0.0


def alone(predicted: np.ndarray, peaks: np.ndarray, nucleus: str) -> np.ndarray:
    """Places of signals without a peak near them."""
    return np.flatnonzero(np.abs(predicted[:, None] - peaks[None]).min(1) > FAR[nucleus])


def doubts(rows: Iterable[tuple[int, str, str, np.ndarray, np.ndarray]]) -> list[dict]:
    """Lists with an offset or with signals that have no peak, from (row, smiles, nucleus, peaks, prediction)."""
    found = []
    for row, smiles, nucleus, peaks, predicted in rows:
        if not np.isfinite(predicted).all():
            continue
        moved = offset(predicted, peaks, nucleus)
        places = alone(predicted, peaks - moved, nucleus)
        if moved or len(places):
            found.append(dict(row=row, smiles=smiles, nucleus=nucleus, offset=round(moved, 4), signals=places.tolist(), predicted=predicted.round(3).tolist()))
    return found


def judged(doubt: dict, atoms: list[list[int]], peaks: np.ndarray, known: Callable[[str, int], tuple[float, int, int] | None],
           solvent: list[tuple[float, float]] = []) -> dict:
    """Which doubtful signals are faults of the list. `known` gives shift, spheres and compounds of an atom from the lookup table.

    Our own lists lack what lies under the solvent, in the ranges `solvent`. This says nothing against the rest of a list.
    """
    nucleus, peaks = doubt["nucleus"], peaks - doubt["offset"]
    told = [known(nucleus, group[0]) for group in atoms]
    sure = [n for n, t in enumerate(told) if t and t[1] >= SPHERES and t[2] >= COMPOUNDS]
    missing = [n for n in doubt["signals"] if n in sure and abs(told[n][0] - doubt["predicted"][n]) <= FAR[nucleus] / 2 and np.abs(peaks - told[n][0]).min() > FAR[nucleus]]
    bad = [n for n in missing if not any(a - FAR[nucleus] / 2 <= told[n][0] <= b + FAR[nucleus] / 2 for a, b in solvent)]
    least, share = LIST_FAULTY
    return dict(row=doubt["row"], smiles=doubt["smiles"], nucleus=nucleus, offset=doubt["offset"], missing=missing,
                left_out=len(bad) >= least and len(bad) >= share * len(sure))


def without_faults(entries, faults):
    """The training entries with the faults taken out. Both have the number `row` of an entry."""
    at = {f.row: f for f in faults.itertuples()}
    kept, atoms, shifts = [], [], []
    for row, smiles, nucleus, groups, peaks in zip(entries.row, entries.smiles, entries.nucleus, entries.atoms, entries.shifts):
        fault = at.get(row)
        if fault and (fault.smiles, fault.nucleus) != (smiles, nucleus):
            raise ValueError(f"The faults belong to other entries: row {row}")
        missing = set(fault.missing) if fault else ()
        kept.append(not (fault and (fault.left_out or len(missing) == len(groups))))
        atoms.append([g for n, g in enumerate(groups) if n not in missing] if fault else groups)
        shifts.append(np.asarray(peaks, float) - fault.offset if fault else peaks)
    return entries.assign(atoms=atoms, shifts=shifts)[np.array(kept, bool)].reset_index(drop=True)


def weak(smiles: str) -> list[int]:
    """Atoms of the kinds in WEAK."""
    mol = Chem.MolFromSmiles(smiles)
    return sorted({match[0] for p in PATTERNS for match in mol.GetSubstructMatches(p, uniquify=False, maxMatches=5000)})
