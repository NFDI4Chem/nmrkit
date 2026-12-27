"""Match picked peaks with atoms, where nobody has assigned them.

Uses the matching of the quick check, but with shifts from the lookup table, made without the compound's own
values. Such a match exists because the peak lies near the predicted shift, so it can hide what is unusual about
a compound. It is therefore kept apart from assignments made by people, and only used where little can go wrong:
the spectrum fits the structure, its ppm scale can be checked, the signal is close, and no other pairing of
peaks and signals is about as good.
"""

from __future__ import annotations

from collections import Counter

from app.modules.hose.structures import Numbered
from app.modules.hose.table import NUCLEI, Table
from app.modules.quickcheck.compare import FITS, Signal, compare, merge_peaks, predicted_signals

SPHERES_NEEDED = 4  # predictions from fewer spheres are too rough to match by
MARGIN = {"13C": 2.0, "1H": 0.2}  # ppm by which the chosen pairing must be better than any other; see evaluate.matching
SAME = {"13C": 0.3, "1H": 0.03}  # ppm; peaks this close may be exchanged without harm
NO_SOLVENT_CARBON = {"D2O", "H2O+D2O", "H2O"}  # nothing in the 13C spectrum shows where its scale should be


def is_clear(signal: Signal, others: list[Signal], unexplained: list[float], nucleus: str) -> bool:
    """Whether the peak belongs to this signal and not to another one, nor another peak to this signal."""
    def far(predicted: float, peak: float) -> float:
        return abs(predicted - peak)

    margin, same, own = MARGIN[nucleus], SAME[nucleus], far(signal.predicted, signal.observed)
    if any(far(signal.predicted, p) < own + margin and far(signal.observed, p) > same for p in unexplained):
        return False
    for other in others:
        if other is signal:
            continue
        if other.observed is None:
            if far(other.predicted, signal.observed) < own + margin:
                return False
        elif far(other.observed, signal.observed) > same:
            now = own + far(other.predicted, other.observed)
            if far(signal.predicted, other.observed) + far(other.predicted, signal.observed) < now + margin:
                return False
    return True


def match_sample(structure: Numbered, codes: dict[int, tuple[str, str]], spectra: list[dict], table: Table) -> list[tuple]:
    """(atom, nucleus, ppm, solvent) for each signal that can be matched with some confidence. Atoms count from 0."""
    comparable = structure.for_comparison()
    carriers = {atom for atom in comparable.parents.values()}
    found = []
    for nucleus in NUCLEI:
        measured, solvent, frequency = merge_peaks(spectra, nucleus)
        if not measured or (nucleus == "13C" and solvent in NO_SOLVENT_CARBON):
            continue
        shifts = {atom: {"shift": p.shift, "low": p.low, "high": p.high, "spheres": p.spheres}
                  for atom, pair in codes.items() if nucleus == "13C" or atom in carriers
                  if (p := table.predict(nucleus, pair, without=structure.skeleton))}
        if nucleus == "1H":
            shifts = {hydrogen: shifts[carrier] for hydrogen, carrier in comparable.parents.items() if carrier in shifts}
        result = compare(predicted_signals(comparable, shifts, nucleus), [], measured, solvent, nucleus, frequency,
                         comparable.exchangeable() if nucleus == "1H" else 0)
        if result.verdict != FITS:
            continue
        claimed = Counter(s.observed for s in result.signals if s.observed is not None)
        for s in result.signals:
            if s.status == "good" and s.spheres >= SPHERES_NEEDED and claimed[s.observed] == 1 \
                    and is_clear(s, result.signals, result.unexplained, nucleus):
                found.append((s.atoms[0] - 1, nucleus, s.observed, solvent))
    return found
