"""Match picked peaks with atoms, where nobody has assigned them.

The quick check decides whether the spectrum fits the structure, with shifts from the lookup table made without the
compound's own values. Then peaks and signals are paired so that the shifts agree best, and the numbers of hydrogens
that DEPT and HSQC show, and the 1H shifts at the other end of the HSQC peaks (multiplicity.py).

Such a match exists because the peak lies near the predicted shift, so it can hide what is unusual about a compound.
It is therefore kept apart from assignments made by people, and only used where little can go wrong: the spectrum fits
the structure, its ppm scale is known, the signal is close, and no other pairing of peaks and signals is about as good.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
from scipy.optimize import linear_sum_assignment

from app.modules.hose.multiplicity import Evidence, evidence
from app.modules.hose.structures import Numbered
from app.modules.hose.table import NUCLEI, Prediction, Table
from app.modules.quickcheck.compare import FITS, Signal, compare, merge_peaks, predicted_signals

SPHERES_NEEDED = 3  # predictions from fewer spheres are too rough to match by
MARGIN = {"13C": 2.0, "1H": 0.2}  # ppm by which the chosen pairing must be better than any other. With 3.0 and 0.3 fewer matches are wrong,
# but the table predicts slightly worse, because it knows fewer surroundings
SAME = {"13C": 0.3, "1H": 0.03}  # ppm; peaks this close may be exchanged without harm
CLOSE = {"13C": 3.0, "1H": 0.3}  # largest cost of a match that is used; more for 13C if only 3 spheres are known
CLOSE_ROUGH = 4.0
UNPAIRED = {"13C": 12.0, "1H": 1.2}  # cost of a signal without a peak
# Everything counts in ppm, so that it can be added to the distance from the predicted shift:
WRONG_HYDROGENS = 1.5  # for each unit of -log probability of what DEPT and HSQC show
HYDROGEN_OFF, HYDROGEN_FREE, HYDROGEN_MOST = 5.0, 0.3, 5.0  # for each ppm that the HSQC's 1H shift is off, beyond the first 0.3; at most
NOT_LINKED = 0.5  # for a 1H peak that is not where the HSQC shows the hydrogens of the carbon
LINKED = {"cost": 0.06, "shift": 0.03}  # ppm in 1H


def pair(cost: np.ndarray, unpaired: float) -> dict[int, int]:
    """The peak of each signal, so that the sum of the costs is lowest. A peak that is left goes to no signal."""
    signals, peaks = cost.shape
    rows, columns = linear_sum_assignment(np.hstack([np.minimum(cost, 2 * unpaired), np.full((signals, signals), unpaired)]))
    return {int(i): int(j) for i, j in zip(rows, columns) if j < peaks}


def is_clear(signal: int, chosen: dict[int, int], cost: np.ndarray, peaks: list[float], nucleus: str) -> bool:
    """Whether the peak belongs to this signal and not to another one, nor another peak to this signal."""
    margin, peak = MARGIN[nucleus], chosen[signal]
    own = cost[signal, peak]

    def differs(other: int) -> bool:
        return abs(peaks[other] - peaks[peak]) > SAME[nucleus]

    if any(cost[signal, j] < own + margin and differs(j) for j in set(range(len(peaks))) - set(chosen.values())):
        return False
    for other in range(len(cost)):
        if other == signal:
            continue
        if other not in chosen:
            if cost[other, peak] < own + margin:
                return False
        elif differs(chosen[other]) and cost[signal, chosen[other]] + cost[other, peak] < own + cost[other, chosen[other]] + margin:
            return False
    return True


def clear_matches(signals: list[Signal], peaks: list[float], cost: np.ndarray, nucleus: str) -> list[tuple[Signal, float]]:
    chosen = pair(cost, UNPAIRED[nucleus])
    for i in set(range(len(signals))) - set(chosen):  # two signals can lie on top of each other
        if cost[i].min() <= CLOSE[nucleus]:
            chosen[i] = int(cost[i].argmin())
    claimed = Counter(chosen.values())
    found = []
    for i, j in chosen.items():
        close = CLOSE_ROUGH if nucleus == "13C" and signals[i].spheres == SPHERES_NEEDED else CLOSE[nucleus]
        if claimed[j] == 1 and signals[i].spheres >= SPHERES_NEEDED and cost[i, j] <= close and is_clear(i, chosen, cost, peaks, nucleus):
            found.append((signals[i], peaks[j]))
    return found


def carbon_cost(signal: Signal, peak: float, seen: Evidence, hydrogen: Prediction | None) -> float:
    cost = abs(signal.predicted - peak) + WRONG_HYDROGENS * seen.against[min(signal.hydrogens, 3)]
    if signal.hydrogens and seen.hydrogens and hydrogen and hydrogen.spheres >= SPHERES_NEEDED:
        off = min(abs(h - hydrogen.shift) for h in seen.hydrogens) - HYDROGEN_FREE
        cost += min(HYDROGEN_MOST, HYDROGEN_OFF * max(0.0, off))
    return cost


def match_sample(structure: Numbered, codes: dict[int, tuple[str, str]], spectra: list[dict], correlations: list[dict],
                 table: Table) -> list[tuple]:
    """(atom, nucleus, ppm, solvent) for each signal that can be matched with some confidence. Atoms count from 0.

    `spectra` come from Scales.apply, so that the review's corrections are in them.
    """
    comparable = structure.for_comparison()
    carriers = set(comparable.parents.values())
    predicted = {(nucleus, atom): p for nucleus in NUCLEI for atom, pair_ in codes.items() if nucleus == "13C" or atom in carriers
                 if (p := table.predict(nucleus, pair_, without=structure.skeleton))}
    found, linked = [], {}  # linked: atom to the 1H shifts that the HSQC shows for it
    for nucleus in NUCLEI:
        measured = merge_peaks(spectra, nucleus)
        if not measured.peaks:
            continue
        shifts = {atom: {"shift": p.shift, "low": p.low, "high": p.high, "spheres": p.spheres} for (n, atom), p in predicted.items() if n == nucleus}
        if nucleus == "1H":
            shifts = {hydrogen: shifts[carrier] for hydrogen, carrier in comparable.parents.items() if carrier in shifts}
        result = compare(predicted_signals(comparable, shifts, nucleus), [], measured, nucleus,
                         comparable.exchangeable() if nucleus == "1H" else 0)
        peaks = sorted(set(result.peaks))
        if result.verdict != FITS or not peaks:
            continue
        if nucleus == "13C":
            seen = evidence(peaks, spectra, correlations)
            cost = np.array([[carbon_cost(s, p, seen[p], predicted.get(("1H", s.atoms[0] - 1))) for p in peaks] for s in result.signals])
        else:
            cost = np.array([[abs(s.predicted - p) + (NOT_LINKED if s.atoms[0] - 1 in linked and all(
                abs(p - h) > LINKED["cost"] for h in linked[s.atoms[0] - 1]) else 0.0) for p in peaks] for s in result.signals])
        for signal, peak in clear_matches(result.signals, peaks, cost, nucleus):
            found.append((signal.atoms[0] - 1, nucleus, peak, measured.solvent))
            if nucleus == "13C" and signal.hydrogens and seen[peak].hydrogens:
                linked[signal.atoms[0] - 1] = seen[peak].hydrogens
    return found + through_hsqc(linked, {atom for atom, nucleus, *_ in found if nucleus == "1H"}, spectra)


def through_hsqc(linked: dict[int, list[float]], known: set[int], spectra: list[dict]) -> list[tuple]:
    """1H peaks of carbons that are matched, where the HSQC shows one shift and the 1H spectrum has a peak there."""
    proton = [(p, s["solvent"]) for s in spectra if s["nucleus"] == "1H" for p in s["peaks"]]
    found = []
    for atom, shifts in linked.items():
        if atom in known or not proton or max(shifts) - min(shifts) > SAME["1H"]:
            continue
        peak, solvent = min(proton, key=lambda x: abs(x[0] - shifts[0]))
        if abs(peak - shifts[0]) <= LINKED["shift"]:
            found.append((atom, "1H", peak, solvent))
    return found
