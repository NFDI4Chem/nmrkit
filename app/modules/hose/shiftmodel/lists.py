"""Peak lists of our own spectra, and how far predicted shifts are from such a list.

A list does not say which peak belongs to which atom. The cheapest pairing of signals and peaks is taken, the same way for
every predictor, so none of them has a say in which spectra are tested.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from app.modules.quickcheck.compare import REFERENCE, merge_peaks, set_scale
from app.modules.quickcheck.peaks import solvent_ranges

MISSING, EXTRA = {"13C": 2, "1H": 3}, {"13C": 5, "1H": 5}  # peaks fewer or more than signals that a tested list may have
CAP = {"13C": 10.0, "1H": 1.0}  # ppm; beyond it the peak of a signal is taken to be missing from the list
AGAIN = {"13C": 1.0, "1H": 0.1}  # ppm; what it costs to put a second signal under one peak


def own_list(spectra: list[dict], nucleus: str) -> tuple[list[float], str]:
    """The peaks of a sample without solvent and reference, on the TMS scale, and the solvent."""
    measured = merge_peaks(spectra, nucleus)
    peaks = [p for p in measured.peaks if abs(p) > REFERENCE[nucleus] and p not in measured.marked]
    if nucleus == "13C":
        found = set_scale(peaks, measured.solvent, measured.frequency, measured.added is None)[0]
    else:
        ranges = solvent_ranges(measured.solvent)[1][nucleus]
        found = [p for p in peaks if not any(a <= p <= b for a, b in ranges)]
    return sorted(found), measured.solvent


def is_tested(signals: int, peaks: int, nucleus: str) -> bool:
    """Whether a list has about as many peaks as the compound has signals."""
    return signals > 0 and peaks > 0 and signals - MISSING[nucleus] <= peaks <= signals + EXTRA[nucleus]


def distances(predicted: list[float], peaks: list[float], nucleus: str) -> np.ndarray:
    """How far each signal is from its peak in the cheapest pairing, at most CAP.

    Real lists lack weak carbons, show two carbons as one line and have lines of impurities. Pairing every signal with a peak
    of its own would then push many signals to a neighbour's peak, so a signal may share a peak or have none, at a price.
    """
    predicted, peaks = np.asarray(predicted, float), np.asarray(peaks, float)
    off = np.abs(predicted[:, None] - peaks[None])
    cost = np.concatenate([off, off + AGAIN[nucleus], np.full((len(predicted), len(predicted)), CAP[nucleus])], 1)
    rows, columns = linear_sum_assignment(cost)
    return np.minimum(cost[rows, columns], CAP[nucleus])


def paired(predicted: np.ndarray, peaks: np.ndarray, nucleus: str) -> tuple[np.ndarray, np.ndarray]:
    """Signals and their peaks; signals that have none are left out."""
    off = np.abs(predicted[:, None] - peaks[None])
    n, m = off.shape
    rows, columns = linear_sum_assignment(np.concatenate([off, off + AGAIN[nucleus], np.full((n, n), CAP[nucleus])], 1))
    kept = columns < 2 * m
    return rows[kept], peaks[columns[kept] % m]
