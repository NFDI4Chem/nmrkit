"""The truth about HMBC peaks of samples whose structure is known: how many bonds each peak spans.

A peak is called real if atoms known to have its two shifts are 2 or 3 bonds apart. It is called false only if no two
atoms that could be there are: an atom without an assigned shift may lie anywhere around the shift expected for it, and
the peak may be off by twice the usual tolerance. Nor is a peak called false that ends at a signal of the sample which
is assigned to no atom: that can be an impurity, but as well a wrong assignment. All other peaks stay without a label.

The assignments must not come from the HMBC, or the peaks would confirm themselves. So the peaks are matched with atoms
anew here, by the shifts, DEPT and HSQC alone, or the authors' own assignments are taken.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from rdkit import Chem

from app.modules.hose.csp5 import Expected
from app.modules.hose.likelihood import match_sample
from app.modules.hose.links import TOLERANCE, aligned
from app.modules.hose.multiplicity import ONE_BOND, evidence
from app.modules.hose.structures import Numbered
from app.modules.hmbc.peaks import richest, table
from app.modules.quickcheck.compare import merge_peaks

REAL, FALSE, UNKNOWN = 1, 0, -1
NEAR = (2, 3)  # bonds from the hydrogen to the carbon
ONE, FOUR, MORE, NOTHING = "1 bond", "4 bonds", "5 or more bonds", "no known pair"
SPREADS = 4.0  # standard deviations around the expected shift in which an atom without an assigned one may lie
ROOM = {"1H": 0.3, "13C": 3.0}  # ppm, at least
ANYWHERE = 2.0  # ppm for hydrogens on O, N and S
FEWEST_PAIRS, POOR = 4, 0.15  # an HMBC that shows fewer of the pairs 2 or 3 bonds apart does not belong to the structure, or its axis is off


@dataclass
class Atoms:
    """Where the atoms of a sample are. Keys are atoms, for hydrogens those that carry them."""
    known: dict[str, dict[int, list[float]]]
    possible: dict[str, dict[int, tuple[float, float]]] = field(default_factory=dict)  # shift and room around it
    unclaimed: dict[str, list[float]] = field(default_factory=lambda: {"1H": [], "13C": []})  # signals that belong to no known atom


def distances(structure: Numbered) -> np.ndarray:
    """For each two atoms, a set of bond counts between all their equivalents, as bits: bit n is set for n bonds."""
    bonds, groups = Chem.GetDistanceMatrix(structure.mol).astype(int), np.array(structure.groups)
    bits = np.left_shift(1, np.minimum(bonds, 30)).astype(np.int64)
    members = {g: np.flatnonzero(groups == g) for g in set(structure.groups)}
    joined = {(g, k): int(np.bitwise_or.reduce(bits[np.ix_(a, b)], axis=None)) for g, a in members.items() for k, b in members.items()}
    return np.array([[joined[g, k] for k in structure.groups] for g in structure.groups])


def place(structure: Numbered, shifts: list[tuple[int, str, float]], expected: dict[str, dict[int, Expected]], spectra: list[dict],
          correlations: list[dict]) -> Atoms:
    """The atoms with an assigned shift, and where the others may be. The hydrogens of an assigned carbon are where the HSQC shows them."""
    known: dict[str, dict[int, list[float]]] = {"1H": {}, "13C": {}}
    for atom, nucleus, ppm in shifts:
        for same in np.flatnonzero(np.array(structure.groups) == structure.groups[atom]):
            known[nucleus].setdefault(int(same), []).append(ppm)
    carried = {a.GetIdx(): a.GetTotalNumHs() for a in structure.mol.GetAtoms()}
    seen = evidence(sorted({p for values in known["13C"].values() for p in values}), spectra, [c for c in correlations if c["experiment"] in ONE_BOND])
    for atom, values in known["13C"].items():
        if carried[atom] and (hydrogens := [h for p in values for h in seen[p].hydrogens]):
            known["1H"][atom] = sorted({*hydrogens, *(known["1H"].get(atom, []) if carried[atom] != 2 else [])})
    possible: dict[str, dict[int, tuple[float, float]]] = {"1H": {}, "13C": {}}
    for nucleus, atoms in expected.items():
        for atom, e in atoms.items():
            if atom in known[nucleus]:
                continue
            on_carbon = structure.mol.GetAtomWithIdx(atom).GetAtomicNum() == 6
            possible[nucleus][atom] = (e.shift, max(SPREADS * e.spread + e.split, ROOM[nucleus] if on_carbon else ANYWHERE))
    for atom, n in carried.items():  # atoms for which nothing is expected can be anywhere
        if n and atom not in known["1H"] and atom not in possible["1H"]:
            possible["1H"][atom] = (0.0, np.inf)
        if structure.mol.GetAtomWithIdx(atom).GetAtomicNum() == 6 and atom not in known["13C"] and atom not in possible["13C"]:
            possible["13C"][atom] = (0.0, np.inf)
    return Atoms(known, possible, unclaimed(known, spectra, correlations))


def unclaimed(known: dict[str, dict[int, list[float]]], spectra: list[dict], correlations: list[dict]) -> dict[str, list[float]]:
    """The 13C signals apart from the solvent's, and the hydrogens in the HSQC, that are not where a known atom is."""
    carbon, one_bond = merge_peaks(spectra, "13C"), table(richest(correlations, ONE_BOND))
    solvent = np.array(carbon.marked)
    there = {"13C": [p for p in carbon.peaks if p not in carbon.marked],
             "1H": [h for h, c, _ in one_bond if not (np.abs(solvent - c) <= TOLERANCE["13C"]).any()]}
    claimed = {n: np.array([p for shifts in atoms.values() for p in shifts]) for n, atoms in known.items()}
    return {n: [float(p) for p in peaks if not (np.abs(claimed[n] - p) <= TOLERANCE[n]).any()] for n, peaks in there.items()}


def automatic(structure: Numbered, codes, spectra: list[dict], correlations: list[dict], lookup, expected) -> list[tuple[int, str, float]]:
    """Peaks matched with atoms, without a look at HMBC and COSY."""
    found = match_sample(structure, codes, spectra, [c for c in correlations if c["experiment"] in ONE_BOND], lookup, expected)
    return [(m.atom, m.nucleus, m.shift) for m in found if not m.doubt]


def at(points: np.ndarray, atoms: Atoms, nucleus: str, count: int, tolerance: float) -> tuple[np.ndarray, np.ndarray]:
    """Peak by atom: whether the atom is known to be there, and whether it might be."""
    sure, maybe = np.zeros((len(points), count), bool), np.zeros((len(points), count), bool)
    for atom, shifts in atoms.known[nucleus].items():
        sure[:, atom] = (np.abs(points[:, None] - np.array(shifts)) <= tolerance).any(axis=1)
    for atom, (shift, room) in atoms.possible[nucleus].items():
        maybe[:, atom] = np.abs(points - shift) <= room
    return sure, sure | maybe


def bonds_of(hydrogens: np.ndarray, carbons: np.ndarray, bits: np.ndarray) -> np.ndarray:
    """For each peak the bonds between all pairs of its atoms, as bits."""
    return np.array([np.bitwise_or.reduce(bits[np.ix_(h, c)], axis=None) if h.any() and c.any() else 0 for h, c in zip(hydrogens, carbons)], np.int64)


def only_one(hydrogens: np.ndarray, carbons: np.ndarray, structure: Numbered) -> np.ndarray:
    """For each peak whether a single pair of atoms can be there, counting equivalent ones once."""
    groups = np.array(structure.groups)
    return np.array([len(set(groups[h])) == 1 and len(set(groups[c])) == 1 for h, c in zip(hydrogens, carbons)], bool)


def label(points: np.ndarray, structure: Numbered, atoms: Atoms) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """REAL, FALSE or UNKNOWN for each peak, for false ones what they are, and whether only one pair of atoms can be there.

    Where several atoms could be, a peak is real as soon as one pair is near, but false only if none is. So peaks in crowded
    places are real more often than they should be. Those with one possible pair are free of that, and fit to compare the two.
    """
    count, bits = structure.mol.GetNumAtoms(), distances(structure) << 1  # one more bond, to the hydrogen
    near = sum(1 << b for b in NEAR)
    sure, _ = zip(*(at(points[:, k], atoms, n, count, TOLERANCE[n]) for k, n in enumerate(("1H", "13C"))))
    _, wide = zip(*(at(points[:, k], atoms, n, count, 2 * TOLERANCE[n]) for k, n in enumerate(("1H", "13C"))))
    seen, could = bonds_of(*sure, bits), bonds_of(*wide, bits)
    open_end = np.zeros(len(points), bool)
    for k, (n, known) in enumerate(zip(("1H", "13C"), sure)):
        open_end |= (np.abs(points[:, k][:, None] - np.array(atoms.unclaimed[n])[None, :]) <= TOLERANCE[n]).any(axis=1) & ~known.any(axis=1)
    labels = np.where(seen & near, REAL, np.where((could & near > 0) | open_end, UNKNOWN, FALSE))
    kinds = np.where(seen & 2, ONE, np.where(seen & 16, FOUR, np.where(seen > 0, MORE, NOTHING)))
    return labels, np.where(labels == FALSE, kinds, ""), only_one(*wide, structure) & (seen > 0)


def shown(points: np.ndarray, structure: Numbered, atoms: Atoms) -> list[tuple[int, int, bool]]:
    """Each pair of known atoms 2 or 3 bonds apart, one of each group of equivalents, and whether the HMBC has a peak for it."""
    bits, near, groups = distances(structure) << 1, sum(1 << b for b in NEAR), structure.groups
    found = {}
    for h, hydrogens in atoms.known["1H"].items():
        for c, carbons in atoms.known["13C"].items():
            if bits[h, c] & near and (key := (groups[h], groups[c])) not in found:
                there = [(np.abs(points[:, 0] - a) <= TOLERANCE["1H"]) & (np.abs(points[:, 1] - b) <= TOLERANCE["13C"]) for a in hydrogens for b in carbons]
                found[key] = (h, c, bool(np.any(there)))
    return list(found.values())


def belongs(pairs: list[tuple[int, int, bool]]) -> bool:
    return len(pairs) >= FEWEST_PAIRS and np.mean([seen for *_, seen in pairs]) >= POOR


def on_scale(correlations: list[dict], spectra: list[dict]) -> list[dict]:
    """The 2D spectra on the scale of the corrected 1D spectra."""
    return aligned(correlations, {n: merge_peaks(spectra, n).peaks for n in ("1H", "13C")})
