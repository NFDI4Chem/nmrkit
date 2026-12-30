"""Find samples of one paper whose spectra were probably exchanged.

Compounds of one paper are often so alike that each spectrum fits the other structure too, so the check of single samples
passes them. Two samples together say more: do both spectra fit better after exchanging the structures? What a prediction
gets wrong for a compound, and what a spectrum lacks, is the same before and after, so it cancels out.

The result is a list of pairs for people to look at. Nothing is changed.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from app.modules.quickcheck.compare import RELIABLE_SPHERES

FILE = "quickcheck/exchanged.csv"
COLUMNS = ["gain", "paper", *(f"{c}_{s}" for s in "ab" for c in ("sample", "compound", "name", "formula", "verdict", "stated", "exchanged"))]
UNIT = {"13C": 1.0, "1H": 0.1}  # ppm that cost one point
MOST = 4.0  # points for a signal without a peak nearby, or a peak without a signal
PEAK = 0.5  # what a peak counts beside a signal, as it can be an impurity
ENOUGH = 10.0  # points gained by the exchange. With 10, 68% of the exchanges with the most similar compound of a paper were found, see docs


@dataclass
class Record:
    """A sample with one compound: its own peaks, and the signals expected for the compound, as (shift, spheres)."""
    sample: str
    compound: str
    constitution: str
    name: str
    formula: str
    verdict: str
    peaks: dict[str, list[float]]
    signals: dict[str, list[tuple[float, int]]]


def record(report: dict, sample: dict) -> Record | None:
    """None if no signals are known for the compound."""
    peaks = {n: [p for p in sample[n]["peaks"] if p not in sample[n]["impurities"]] for n in ("13C", "1H") if sample.get(n) and sample[n]["score"] is not None}
    signals = {n: [(s["predicted"], s["spheres"]) for s in sample[n]["signals"]] for n in ("13C", "1H") if sample.get(n)}
    if not signals:
        return None
    return Record(sample["sample_id"], report["compound_id"], report["inchikey"][:14], report["name"], report["formula"], sample["verdict"], peaks, signals)


def cost(peaks: list[float], signals: list[tuple[float, int]], nucleus: str) -> float:
    """How badly peaks and expected signals agree. Signals known from few spheres count less."""
    if not peaks or not signals:
        return 0.0
    shifts, spheres = np.array(signals, dtype=float).T
    off = np.minimum(np.abs(np.array(peaks)[:, None] - shifts[None]) / UNIT[nucleus], MOST)
    weight = np.where(spheres >= RELIABLE_SPHERES, 1.0, np.where(spheres == 3, 0.7, 0.5))
    return float((off.min(0) * weight).sum() + PEAK * off.min(1).sum())


def complete(records: Iterable[Record]) -> list[Record]:
    """A compound's signals are only in the reports of samples that have the nucleus. Give them to all its samples, and keep those with 13C."""
    records, known = list(records), defaultdict(dict)
    for r in records:
        known[r.compound].update(r.signals)
    for r in records:
        r.signals = known[r.compound]
    return [r for r in records if r.peaks.get("13C") and r.signals.get("13C")]


def compared(a: Record, b: Record) -> tuple[float, float, float, float]:
    """Costs of a and b as stated, then of both with the structure of the other."""
    nuclei = [n for n in a.signals if a.signals[n] and b.signals.get(n)]
    return tuple(sum(cost(spectrum.peaks.get(n, []), structure.signals[n], n) for n in nuclei) for spectrum, structure in ((a, a), (b, b), (a, b), (b, a)))


def pairs(members: list[Record], wanted: Callable[[Record, Record], bool] = lambda a, b: True) -> list[tuple[float, Record, Record, tuple]]:
    """Pairs of one paper where each spectrum fits the other structure better, with the gain and the costs. A compound is only in its best pair."""
    gains = []
    for a, b in combinations(members, 2):
        if a.constitution != b.constitution and wanted(a, b):
            costs = compared(a, b)
            if costs[2] < costs[0] and costs[3] < costs[1] and (gain := costs[0] + costs[1] - costs[2] - costs[3]) > ENOUGH:
                gains.append((gain, a, b, costs))
    best, taken = [], set()
    for pair in sorted(gains, key=lambda g: -g[0]):
        compounds = {pair[1].compound, pair[2].compound}
        if not compounds & taken:
            taken |= compounds
            best.append(pair)
    return best


def find(records: Iterable[Record], papers: dict[str, str]) -> list[dict]:
    """The pairs of all papers as rows of the table, the clearest first. `papers` are by sample."""
    of_paper = defaultdict(list)
    for r in complete(records):
        if papers.get(r.sample):
            of_paper[papers[r.sample]].append(r)
    rows = []
    for paper, members in of_paper.items():
        for gain, a, b, costs in pairs(members):
            row = {"gain": round(gain, 1), "paper": paper}
            for letter, r, stated, exchanged in (("a", a, costs[0], costs[2]), ("b", b, costs[1], costs[3])):
                row |= {f"sample_{letter}": r.sample, f"compound_{letter}": r.compound, f"name_{letter}": r.name, f"formula_{letter}": r.formula,
                        f"verdict_{letter}": r.verdict, f"stated_{letter}": round(stated, 1), f"exchanged_{letter}": round(exchanged, 1)}
            rows.append(row)
    return sorted(rows, key=lambda r: -r["gain"])
