"""Match picked peaks with atoms by how likely each pairing is, given what CSP5 expects.

Every atom has an expected shift with its own uncertainty, so a pairing is judged by probability instead of ppm: 1 ppm
off counts for much where the network is sure, and for little where it is not. The numbers of hydrogens from DEPT and
HSQC, and the 1H shifts from HSQC, count in the same way (multiplicity.py).

Unlike automatic.py this also matches atoms whose surroundings the lookup table does not know. A match is held back if
another pairing is nearly as likely, if the whole spectrum lies beside the expected shifts, if the table knows the
surroundings and disagrees, or if two samples of a compound contradict each other. It carries the measured peak, never
the expected shift.
"""

from __future__ import annotations

from collections import defaultdict
from statistics import median
from typing import NamedTuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from app.modules.hose.automatic import LINKED, through_hsqc
from app.modules.hose.csp5 import Expected
from app.modules.hose.links import Links, aligned
from app.modules.hose.multiplicity import Evidence, evidence
from app.modules.hose.structures import Numbered
from app.modules.hose.table import NUCLEI, Table
from app.modules.quickcheck.compare import FITS, compare, merge_peaks, predicted_signals

MARGIN = 3.0  # -log likelihood by which the chosen pairing must be better than any other
UNPAIRED = 9.0  # cost of a signal without a peak
LEAST_SPREAD = {"13C": 0.35, "1H": 0.04}  # ppm; added to the network's own, as spectra are never calibrated exactly
TAILS = 4  # degrees of freedom of Student's t, as large errors are more frequent than in a normal distribution
SAME = {"13C": 0.3, "1H": 0.03}  # ppm; peaks this close may be exchanged without harm
SPLIT = 0.12  # ppm between the hydrogens of a CH2, above which one peak cannot stand for both
OFFSET = {"13C": 0.8, "1H": 0.08}  # ppm; median distance of a spectrum from the expected shifts
ENOUGH = 4  # signals to judge a whole spectrum by
SPHERES = 4  # from here on the table's word counts
TABLE_SPREAD = {"13C": {4: 1.3, 5: 0.8, 6: 0.6}, "1H": {4: 0.14, 5: 0.09, 6: 0.07}}  # ppm; typical error by spheres
FAR = 3.0  # times that error
DIFFERS = {"13C": 0.5, "1H": 0.05}  # ppm from the middle of all samples of the compound in the solvent
NOT_LINKED = 5.0  # for a 1H peak that is not where the HSQC shows the hydrogens of the carbon
HSQC_MOST = 5.0  # an HSQC peak can belong to another carbon at the same shift
ROUNDS = 2  # with HMBC and COSY: atoms settled in the first round help to settle others in the second

CLOSE_CALL, SHIFTED, AGAINST_TABLE, AGAINST_SAMPLE = (
    "another pairing is nearly as likely", "the whole spectrum lies beside the expected shifts",
    "far from what the table has for the surroundings", "another sample of the compound differs")


class Match(NamedTuple):
    atom: int  # from 0
    nucleus: str
    shift: float  # the measured peak
    solvent: str
    margin: float
    doubt: str = ""  # the reason to hold it back


def surprise(off: np.ndarray | float, spread: np.ndarray | float) -> np.ndarray | float:
    """-log likelihood of being this far off, less that of no difference."""
    return (TAILS + 1) / 2 * np.log1p((off / spread) ** 2 / TAILS)


def pair(cost: np.ndarray) -> tuple[float, list[int | None]]:
    """The lowest sum of costs, and the peak of each signal."""
    signals, peaks = cost.shape
    spare = np.where(np.eye(signals, dtype=bool), UNPAIRED, 1e6)
    rows, columns = linear_sum_assignment(full := np.hstack([cost, spare]))
    return float(full[rows, columns].sum()), [int(c) if c < peaks else None for c in columns]


def margins(cost: np.ndarray, peaks: list[float], same: float) -> list[tuple[int, float] | None]:
    """For each signal its peak, and how much less likely everything gets if it must not have this or an equal peak."""
    if not cost.size:
        return [None] * len(cost)
    best, chosen = pair(cost)
    values, found = np.array(peaks), []
    for i, j in enumerate(chosen):
        if j is None:
            found.append(None)
            continue
        without = cost.copy()
        without[i, np.abs(values - values[j]) <= same] = 1e6
        margin = pair(without)[0] - best
        # a signal that got no peak may be the true owner of this one
        rivals = [cost[k, j] - cost[i, j] for k, other in enumerate(chosen) if other is None]
        found.append((j, max(0.0, min([margin, *rivals]))))
    return found


def carbon_evidence(hydrogens: int, seen: Evidence, proton: Expected | None) -> float:
    cost = seen.against[min(hydrogens, 3)]
    if hydrogens and seen.hydrogens and proton:
        spread = (proton.spread ** 2 + LEAST_SPREAD["1H"] ** 2) ** 0.5 + proton.split / 2
        cost += min(HSQC_MOST, *(float(surprise(h - proton.shift, spread)) for h in seen.hydrogens))
    return cost


class Side(NamedTuple):
    """One nucleus of a sample, ready for pairing."""
    signals: list
    groups: list[list[Expected]]  # what is expected for the atoms of each signal
    peaks: list[float]
    cost: np.ndarray  # signals by peaks, from the shifts alone
    shifted: bool
    solvent: str


def side(comparable, measured, nucleus: str, here: dict[int, Expected]) -> Side | None:
    """None if the spectrum does not fit the structure."""
    shifts = {a: {"shift": e.shift, "low": e.shift, "high": e.shift, "spheres": SPHERES} for a, e in here.items()}
    if nucleus == "1H":
        shifts = {hydrogen: shifts[carrier] for hydrogen, carrier in comparable.parents.items() if carrier in shifts}
    result = compare(predicted_signals(comparable, shifts, nucleus), [], measured, nucleus,
                     comparable.exchangeable() if nucleus == "1H" else 0)
    peaks = sorted(set(result.peaks))
    if result.verdict != FITS or not peaks:
        return None
    off = [s.observed - s.predicted for s in result.signals if s.observed is not None]
    groups = [[here[a - 1] for a in s.atoms if a - 1 in here] for s in result.signals]
    middle = np.array([np.mean([e.shift for e in group]) for group in groups])
    spread = np.hypot([np.mean([e.spread for e in group]) for group in groups], LEAST_SPREAD[nucleus])
    return Side(result.signals, groups, peaks, surprise(middle[:, None] - np.array(peaks), spread[:, None]),
                len(off) >= ENOUGH and abs(median(off)) > OFFSET[nucleus], measured.solvent)


def match_sample(structure: Numbered, codes: dict[int, tuple[str, str]], spectra: list[dict], correlations: list[dict],
                 table: Table, expected: dict[str, dict[int, Expected]]) -> list[Match]:
    """All pairings, those to hold back with the reason. `spectra` come from Scales.apply."""
    comparable = structure.for_comparison()
    merged = {n: merge_peaks(spectra, n) for n in NUCLEI}
    sides = {n: s for n in NUCLEI if merged[n].peaks and expected[n] and (s := side(comparable, merged[n], n, expected[n]))}
    correlations = aligned(correlations, {n: sides[n].peaks if n in sides else merged[n].peaks for n in NUCLEI})
    if carbon := sides.get("13C"):
        seen = evidence(carbon.peaks, spectra, correlations)
        carbon.cost[:] += [[carbon_evidence(s.hydrogens, seen[p], expected["1H"].get(s.atoms[0] - 1)) for p in carbon.peaks]
                           for s in carbon.signals]

    def matches(against: dict[str, np.ndarray]) -> tuple[list[Match], dict[int, list[float]]]:
        """Also the 1H shifts that the HSQC shows for each matched carbon."""
        found, linked = [], {}
        for nucleus, (signals, groups, peaks, cost, shifted, solvent) in sides.items():
            cost = cost + against.get(nucleus, 0.0)
            if nucleus == "1H":
                cost = cost + np.array([[NOT_LINKED if (there := linked.get(s.atoms[0] - 1)) and all(abs(p - h) > LINKED["cost"] for h in there)
                                         else 0.0 for p in peaks] for s in signals])
            for signal, group, best in zip(signals, groups, margins(cost, peaks, SAME[nucleus])):
                if best is None or nucleus == "1H" and max(e.split for e in group) > SPLIT:
                    continue
                atom, peak = signal.atoms[0] - 1, peaks[best[0]]
                known = table.predict(nucleus, codes[atom], without=structure.skeleton) if atom in codes else None
                differs = known and known.spheres >= SPHERES and abs(known.shift - peak) > FAR * TABLE_SPREAD[nucleus][known.spheres]
                doubt = CLOSE_CALL if best[1] < MARGIN else SHIFTED if shifted else AGAINST_TABLE if differs else ""
                found.append(Match(atom, nucleus, peak, solvent, round(best[1], 2), doubt))
                if nucleus == "13C" and not doubt and signal.hydrogens and seen[peak].hydrogens:
                    linked[atom] = seen[peak].hydrogens
        return found, linked

    found, linked = matches({})
    links = Links(structure, correlations, [*(sides["1H"].peaks if "1H" in sides else merged["1H"].peaks),
                                            *(h for e in seen.values() for h in e.hydrogens)] if carbon else merged["1H"].peaks,
                  carbon.peaks if carbon else [])
    for _ in range(ROUNDS if links.seen else 0):
        anchors = {n: {m.atom: [m.shift] for m in found if m.nucleus == n and not m.doubt} for n in NUCLEI}
        for atom, shifts in linked.items():
            anchors["1H"][atom] = [*anchors["1H"].get(atom, []), *shifts]
        found, linked = matches({n: links.against(n, [[a - 1 for a in s.atoms] for s in sides[n].signals], sides[n].peaks, anchors) for n in sides})
    known = {m.atom for m in found if m.nucleus == "1H" and not m.doubt}
    return found + [Match(*m, MARGIN) for m in through_hsqc(linked, known, spectra)]


def between_samples(shifts: list[dict]) -> list[dict]:
    """Take out what other samples of the same compound in the same solvent contradict; all of it if no majority agrees."""
    groups = defaultdict(list)
    for s in shifts:
        groups[s["compound_id"], s["nucleus"], s["atom"], s["solvent"]].append(s)
    kept = []
    for (_, nucleus, *_), same in groups.items():
        middle = median(s["shift"] for s in same)
        near = [s for s in same if abs(s["shift"] - middle) <= DIFFERS[nucleus]]
        kept += near if 2 * len(near) > len(same) else []
    return kept
