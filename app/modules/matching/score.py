"""How well a list of shifts of a known compound fits the peaks of a sample."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

CARBON = 0.12  # ppm between a printed 13C shift and its peak, in the same paper; lists of other laboratories get OTHER_CARBON
OTHER_CARBON = 0.25
PROTON, OTHER_PROTON = 0.03, 0.05
SCALE = 0.45  # ppm by which two 13C scales may differ: 77.0 or 77.16 for CDCl3, for example
NARROW = 0.1  # ppm within which the differences of one scale lie
PROTON_SCALES = (0.0, -0.02, 0.02, -0.04, 0.04)
FEWEST = 3  # shifts


class Carbon(NamedTuple):
    found: float  # share of the listed shifts that have a peak
    explained: float  # share of the sample's own peaks that the list explains
    deviation: float  # ppm, mean, once the scales agree
    listed: int  # different shifts in the list
    offset: float  # ppm between the scales

    @property
    def total(self) -> float:
        return self.found + self.explained - 2 * self.deviation


class Proton(NamedTuple):
    found: float
    explained: float
    listed: int


def carbon(listed: np.ndarray, own: np.ndarray, everything: np.ndarray, tolerance: float = CARBON) -> Carbon | None:
    """`everything` are all peaks: a signal may hide under the solvent. Only the `own` ones have to be explained."""
    listed = np.unique(np.round(listed, 2))
    if min(len(listed), len(own)) < FEWEST:
        return None
    apart = everything[:, None] - listed[None, :]
    near = np.sort(apart[np.abs(apart) < SCALE])
    if not len(near):
        return None
    upto = np.searchsorted(near, near + NARROW, side="right")
    first = int(np.argmax(upto - np.arange(len(near))))  # where most differences lie together
    offset = float(np.median(near[first:upto[first]]))
    nearest = np.abs(apart - offset).min(0)
    hit = nearest <= tolerance
    explained = np.abs(own[:, None] - offset - listed[None, :]).min(1) <= 1.5 * tolerance
    return Carbon(float(hit.mean()), float(explained.mean()), float(nearest[hit].mean()) if hit.any() else 9.0, len(listed), offset)


def proton(listed: np.ndarray, own: np.ndarray, everything: np.ndarray, tolerance: float = PROTON) -> Proton | None:
    """`listed` holds the two ends of each signal one after the other."""
    ends = np.sort(listed.reshape(-1, 2), axis=1)
    if min(len(ends), len(own)) < 2:
        return None

    def inside(peaks: np.ndarray, offset: float) -> np.ndarray:
        return (peaks[None, :] - offset >= ends[:, :1] - tolerance) & (peaks[None, :] - offset <= ends[:, 1:] + tolerance)

    fits = [Proton(float(inside(everything, o).any(1).mean()), float(inside(own, o).any(0).mean()), len(ends)) for o in PROTON_SCALES]
    return max(fits, key=lambda f: round(f.found + f.explained, 9))  # the first of equals, so the smallest move


def nearest_peaks(listed: np.ndarray, everything: np.ndarray, offset: float, tolerance: float) -> list[list[float | None]]:
    """Each listed shift with the peak that belongs to it, or None, from the highest shift down."""
    pairs = []
    for shift in sorted(listed.tolist(), reverse=True):
        peak = float(everything[np.abs(everything - offset - shift).argmin()])
        pairs.append([round(shift, 2), round(peak, 2) if abs(peak - offset - shift) <= tolerance else None])
    return pairs
