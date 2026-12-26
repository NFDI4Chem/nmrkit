"""Match picked peaks with atoms, where nobody has assigned them.

Uses the matching of the quick check, but with shifts from the lookup table, made without the compound's own
values. Such a match exists because the peak lies near the predicted shift, so it can hide what is unusual about
a compound. It is therefore kept apart from assignments made by people, and only used where little can go wrong:
the spectrum fits the structure, the signal is close, and no other signal claims the same peak.
"""

from __future__ import annotations

from collections import Counter

from app.modules.hose.structures import Numbered
from app.modules.hose.table import NUCLEI, Table
from app.modules.quickcheck.compare import FITS, compare, merge_peaks, predicted_signals

SPHERES_NEEDED = 4  # predictions from fewer spheres are too rough to match by


def match_sample(structure: Numbered, codes: dict[int, tuple[str, str]], spectra: list[dict], table: Table) -> list[tuple]:
    """(atom, nucleus, ppm, solvent) for each signal that can be matched with some confidence. Atoms count from 0."""
    comparable = structure.for_comparison()
    carriers = {atom for atom in comparable.parents.values()}
    found = []
    for nucleus in NUCLEI:
        measured, solvent, frequency = merge_peaks(spectra, nucleus)
        if not measured:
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
            if s.status == "good" and s.spheres >= SPHERES_NEEDED and claimed[s.observed] == 1:
                found.append((s.atoms[0] - 1, nucleus, s.observed, solvent))
    return found
