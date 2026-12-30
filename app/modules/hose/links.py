"""What HMBC and COSY spectra say about a pairing of peaks and atoms: which atoms are near each other.

A peak in an HMBC links a hydrogen with a carbon mostly 2 or 3 bonds away, one in a COSY two hydrogens mostly 3 bonds
apart. If one end of a link is known, the other end tells which of two atoms with nearly the same shift a peak belongs
to. No link is certain: some span more bonds, some come from noise, and about half of those expected are missing. So
each one counts by how often it was seen for that many bonds, between atoms matched beyond doubt.
"""

from __future__ import annotations

import numpy as np
from rdkit import Chem

from app.modules.hose.structures import Numbered

# How often a peak is seen, by the number of bonds between the two; the last value is for all that are further apart.
# From 4,400 samples whose authors did not assign them.
SEEN = {"hmbc": {1: 0.13, 2: 0.40, 3: 0.52, 4: 0.06, 5: 0.03, 6: 0.02}, "cosy": {2: 0.18, 3: 0.50, 4: 0.08, 5: 0.02, 6: 0.01}}
NEAR = {"hmbc": (2, 3), "cosy": (3,)}  # bonds of the peaks these experiments are made for
TOLERANCE = {"1H": 0.03, "13C": 0.6}  # ppm between a 2D and a 1D spectrum
NEARER = {"1H": 0.01, "13C": 0.15}  # ppm by which another 1D peak may be closer to a 2D peak
DIAGONAL = 0.08  # ppm; closer to the diagonal nothing can be seen in a COSY
FEWEST = 3  # peaks; spectra with fewer say nothing
ENOUGH, POOR = 4, 0.15  # pairs of known atoms to judge a spectrum by, and the share of them that must show a peak
WEIGHT = 0.6  # links of one atom are not independent of each other
MOST = 6.0  # what the links can count against a pairing, together
REACH = {"1H": 0.2, "13C": 3.0}  # ppm that the scale of a 2D spectrum may be off
STEP = {"1H": 0.01, "13C": 0.15}
FITS_WITHIN = {"1H": 0.02, "13C": 0.3}  # ppm
BETTER = 0.2  # share of the peaks that must fit better before a scale is moved
ABSENT, SEEN_THERE, UNCLEAR = 0, 1, 2


def nuclei_of(correlation: dict) -> tuple[str, str]:
    return ("1H", "1H") if correlation["experiment"] == "cosy" else ("1H", "13C")


def offset(shifts: np.ndarray, peaks: np.ndarray, nucleus: str) -> float:
    """What to add to one axis of a 2D spectrum so that it fits the peaks of the 1D spectrum. 0 unless that is much better."""
    within, step = FITS_WITHIN[nucleus], STEP[nucleus]
    shifts = np.array(sorted({round(s / within) * within: s for s in shifts}.values()))  # one for each row of peaks
    if len(shifts) < ENOUGH or len(peaks) < ENOUGH:
        return 0.0
    moves = np.arange(-round(REACH[nucleus] / step), round(REACH[nucleus] / step) + 1) * step
    away = np.abs((shifts[None, :] + moves[:, None])[:, :, None] - peaks).min(axis=2)
    fits = (away <= within).mean(axis=1)
    best = min(np.flatnonzero(fits == fits.max()), key=lambda i: (round(float(away[i].clip(max=within).sum()), 6), abs(moves[i])))
    here = fits[len(moves) // 2]
    return float(moves[best]) if fits[best] >= here + BETTER and (fits[best] - here) * len(shifts) >= ENOUGH - 1 else 0.0


def aligned(correlations: list[dict], peaks: dict[str, list[float]]) -> list[dict]:
    """The 2D spectra on the scale of the 1D spectra. Many were referenced on their own."""
    found = []
    for c in correlations:
        nuclei = nuclei_of(c)
        if not c["peaks"]:
            continue
        points = np.array([p[:2] for p in c["peaks"]], float)
        if nuclei[0] == nuclei[1]:
            moves = [offset(points[:, k], np.array(peaks["1H"]), "1H") for k in (0, 1)]
        else:
            moves = [offset(points[:, k], np.array(peaks[n]), n) for k, n in enumerate(nuclei)]
        found.append({**c, "peaks": [[round(p[0] + moves[0], 3), round(p[1] + moves[1], 3), *p[2:]] for p in c["peaks"]]} if any(moves) else c)
    return found


def places(points: np.ndarray, peaks: np.ndarray, nucleus: str) -> tuple[np.ndarray, np.ndarray]:
    """For each 2D peak and each 1D peak: whether it is close, and whether no other 1D peak is clearly closer."""
    away = np.abs(points[:, None] - peaks[None, :])
    close = away <= TOLERANCE[nucleus]
    return close, close & (away <= away.min(axis=1, keepdims=True) + NEARER[nucleus])


class Links:
    """The HMBC and the COSY with most peaks. `hydrogens` and `carbons` are the shifts that can be asked for."""

    def __init__(self, structure: Numbered, correlations: list[dict], hydrogens: list[float], carbons: list[float]) -> None:
        self.shifts = {"1H": np.array(sorted(set(hydrogens))), "13C": np.array(sorted(set(carbons)))}
        bonds, groups = Chem.GetDistanceMatrix(structure.mol), np.array(structure.groups)
        members = [np.flatnonzero(groups == g) for g in groups]
        self.bonds = np.array([[bonds[np.ix_(a, b)].min() for b in members] for a in members])
        self.seen = {}
        for kind in SEEN:
            usable = [c for c in correlations if c["experiment"] == kind and not c["doubtful_axis"] and len(c["peaks"]) >= FEWEST]
            if usable and len(self.shifts["1H"]) and (kind == "cosy" or len(self.shifts["13C"])):
                self.seen[kind] = self.states(kind, max(usable, key=lambda c: len(c["peaks"])))

    def states(self, kind: str, correlation: dict) -> np.ndarray:
        points = np.array([p[:2] for p in correlation["peaks"]], float)
        if kind == "cosy":
            points = np.vstack([points, points[:, ::-1]])
        nuclei = nuclei_of(correlation)
        (close, mine), (close_, mine_) = (places(points[:, k], self.shifts[n], n) for k, n in enumerate(nuclei))
        state = np.where((mine.T.astype(int) @ mine_.astype(int)) > 0, SEEN_THERE, np.where((close.T.astype(int) @ close_.astype(int)) > 0, UNCLEAR, ABSENT))
        if kind == "cosy":
            state[np.abs(self.shifts["1H"][:, None] - self.shifts["1H"][None, :]) < DIAGONAL] = UNCLEAR
        return state

    def index(self, nucleus: str, shift: float) -> int | None:
        shifts = self.shifts[nucleus]
        i = int(np.abs(shifts - shift).argmin()) if len(shifts) else None
        return i if i is not None and abs(shifts[i] - shift) <= TOLERANCE[nucleus] else None

    def known(self, nucleus: str, anchors: dict[int, list[float]]) -> dict[int, list[int]]:
        """The atoms at each shift. Several can share one, then a link may come from any of them."""
        found: dict[int, list[int]] = {}
        for atom, shifts in anchors.items():
            for i in {self.index(nucleus, s) for s in shifts} - {None}:
                found.setdefault(i, []).append(atom)
        return found

    def pairs(self, nucleus: str, peaks: list[float], anchors: dict[str, dict[int, list[float]]]):
        """For each experiment and known shift: the state at each peak, and the bonds from each atom."""
        for kind, state in self.seen.items():
            if kind == "cosy" and nucleus == "13C":
                continue
            other = "1H" if kind == "cosy" or nucleus == "13C" else "13C"
            table = state.T if nucleus == "13C" else state  # rows: this nucleus
            rows = [self.index(nucleus, p) for p in peaks]
            further = 2 if kind == "cosy" else 1  # bonds to the hydrogens
            for i, atoms in self.known(other, anchors[other]).items():
                yield kind, np.array([UNCLEAR if r is None else table[r, i] for r in rows]), self.bonds[:, atoms].min(axis=1) + further

    def poor(self, anchors: dict[str, dict[int, list[float]]]) -> set[str]:
        """Experiments that do not even show what they should between the known atoms."""
        found = set()
        for kind in self.seen:
            expected = []
            nucleus = "1H" if kind == "cosy" else "13C"
            for atom, shifts in anchors[nucleus].items():
                for k, states, bonds in self.pairs(nucleus, shifts, anchors):
                    if k == kind and bonds[atom] in NEAR[kind] and UNCLEAR not in states:
                        expected.append(SEEN_THERE in states)
            if len(expected) >= ENOUGH and np.mean(expected) < POOR:
                found.add(kind)
        return found

    def against(self, nucleus: str, signals: list[list[int]], peaks: list[float], anchors: dict[str, dict[int, list[float]]]) -> np.ndarray:
        """What the links count against each signal having each peak, in units of -log probability, less that of the best signal."""
        poor, cost = self.poor(anchors), np.zeros((len(signals), len(peaks)))
        atoms = [s[0] for s in signals]
        for kind, states, bonds in self.pairs(nucleus, peaks, anchors):
            if kind in poor:
                continue
            rates = np.array([SEEN[kind][min(max(int(b), min(SEEN[kind])), max(SEEN[kind]))] for b in bonds[atoms]])
            cost[:, states == SEEN_THERE] -= np.log(rates)[:, None]
            cost[:, states == ABSENT] -= np.log(1 - rates)[:, None]
        return np.minimum(WEIGHT * (cost - cost.min(axis=0, keepdims=True)), MOST) if len(signals) else cost
