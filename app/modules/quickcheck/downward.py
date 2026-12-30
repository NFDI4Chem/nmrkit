"""Lines of a 13C spectrum that point down and that the peak picking may overlook.

APT and DEPTQ show carbons with an even number of hydrogens, and those with an odd number, on opposite sides of zero, and
the CH2 of a DEPT-135 point down. Older bags hold the upward lines only, so half of the carbons would seem to be missing.
Many of these spectra carry the name of an ordinary pulse program, so the lines themselves have to tell.
"""

from __future__ import annotations

import re

import numpy as np

NOISE = 10  # a line has to be this much higher than the noise
SHARE = 0.2  # and this part of the weaker upward lines; the strongest ones may be the solvent
WIDTH = 0.15  # ppm at which a line has fallen to less than half; waves of the baseline are broader
SAME = 0.5  # ppm around an upward line, where a downward one comes from a wrong phase
WIGGLES = 1.0  # ppm around a strong line, whose feet swing below zero
LEAST = 0.05  # part of the median picked line; smaller ones are artefacts, seen in very clean spectra
TINY = 0.03  # part of the strongest line of the compound; nmr-cli drops upward lines below it, but keeps downward ones
MOST = 40  # so many lines are noise or a wavy baseline
CLEAR = 20  # times the noise; without a telling pulse program, two lines have to be this strong
NAMED = re.compile(r"jmod|apt|deptq|dept(sp)?135", re.IGNORECASE)
CH_ONLY = re.compile(r"dept(sp)?90", re.IGNORECASE)  # what points down there is left over


def without_tiny(lines: list[tuple[float, float | None]], marked: set[float] = frozenset()) -> list[tuple[float, float | None]]:
    """Leaves out downward lines that are tiny against the strongest line of the compound. `lines` are shifts with heights,
    `marked` the shifts of the solvent."""
    strongest = max((abs(h) for shift, h in lines if h is not None and shift not in marked), default=0)
    return [(shift, h) for shift, h in lines if h is None or h >= 0 or shift in marked or -h >= TINY * strongest]


def processed(real: bytes, procs: str) -> tuple[np.ndarray, np.ndarray] | None:
    """The shifts and the heights of a spectrum processed by TopSpin. The heights are scaled as nmr-cli does."""
    values = {k: v.strip() for k, v in re.findall(r"##\$(\w+)= ?([^\n]*)", procs)}
    order = "<" if values.get("BYTORDP", "0") == "0" else ">"
    try:
        heights = np.frombuffer(real, order + ("i4" if values.get("DTYPP", "0") == "0" else "f8")).astype(float) * 2.0 ** float(values.get("NC_proc", 0))
        width = float(values["SW_p"]) / float(values["SF"])
        return float(values["OFFSET"]) - np.arange(len(heights)) * width / len(heights), heights
    except (KeyError, ValueError, ZeroDivisionError):
        return None


def extremes(shifts: np.ndarray, heights: np.ndarray, most: int = 300) -> list[tuple[float, float, int]]:
    """The upward lines, strongest first, as (shift, height, index)."""
    top = np.where((heights[1:-1] >= heights[:-2]) & (heights[1:-1] > heights[2:]) & (heights[1:-1] > 0))[0] + 1
    lines: list[tuple[float, float, int]] = []
    for k in top[np.argsort(-heights[top])]:
        if all(abs(shifts[k] - shift) > WIDTH for shift, *_ in lines):
            lines.append((float(shifts[k]), float(heights[k]), int(k)))
        if len(lines) == most:
            break
    return lines


def noise_of(heights: np.ndarray) -> float:
    parts = heights[: len(heights) // 64 * 64].reshape(64, -1)
    return float(np.median(np.median(np.abs(parts - np.median(parts, axis=1)[:, None]), axis=1)) * 1.4826)


def is_sharp(shifts: np.ndarray, heights: np.ndarray, k: int) -> bool:
    step = max(1, round(WIDTH / abs(shifts[1] - shifts[0])))
    sides = heights[max(0, k - 2 * step): max(1, k - step)], heights[k + step: k + 2 * step]
    return all(len(side) and np.median(side) < heights[k] / 2 for side in sides)


def downward_lines(shifts: np.ndarray, heights: np.ndarray, pulse_sequence: str = "", picked: list[float] = ()) -> list[tuple[float, float]]:
    """Sharp lines below zero that are neither noise nor part of an upward line, as (shift, height).

    `picked` are the shifts of the upward lines that were picked.
    """
    if CH_ONLY.search(pulse_sequence) or len(heights) < 1024 or not (noise := noise_of(heights)):
        return []
    limit = NOISE * noise
    up = extremes(shifts, np.where(heights > limit, heights, 0))
    down = extremes(shifts, np.where(heights < -limit, -heights, 0))
    limit = max(limit, SHARE * float(np.percentile([h for _, h, _ in up], 25)) if up else 0)
    found = []
    for shift, height, k in down:
        near = any(abs(shift - other) < SAME and strong > height / 4 or abs(shift - other) < WIGGLES and strong > 4 * height
                   for other, strong, _ in up)
        if height > limit and is_sharp(shifts, -heights, k) and not near:
            found.append((round(shift, 3), -height))
    clear = NAMED.search(pulse_sequence) or sum(-h > CLEAR * noise for _, h in found) >= 2
    if not clear or len(found) > MOST:
        return []
    strengths = [strength for p in picked if (strength := max((h for shift, h, _ in up if abs(shift - p) < WIDTH), default=0))]
    least = LEAST * float(np.median(strengths)) if strengths else 0
    return [(shift, height) for shift, height in found if -height > least]
