"""Find shifts that contradict what else is known about the same surroundings.

Such values are kept in `shifts` with a flag and listed in contradictions.csv, but do not enter the lookup table. The
limits come from signals that were measured twice: where a value is this far from the table, the other measurement of
the same compound disagrees with it too in most cases, while at smaller distances it often confirms it.
"""

from __future__ import annotations

from app.modules.hose.codes import KINDS, hybridisation
from app.modules.hose.table import Prediction, Table

SPHERES = 4  # that must agree before a shift can contradict another
LIMIT = {"13C": 15.0, "1H": 2.0}  # ppm
RANGE = {"sp3": (-30.0, 130.0), "sp2": (60.0, 240.0), "aromatic": (60.0, 200.0), "sp": (0.0, 210.0)}  # ppm, 99.8% of all carbons
SURROUNDINGS, HYBRIDISATION = "differs from the same surroundings", "unusual for its hybridisation"
ENOUGH = 3  # constitutions behind a prediction from fewer spheres that decides between two values


def agree(p: Prediction, nucleus: str) -> bool:
    """Whether the other compounds are of one mind."""
    return p.high - p.low <= LIMIT[nucleus] if p.compounds < ENOUGH + 1 else p.q3 - p.q1 <= LIMIT[nucleus] / 2


def flag(nucleus: str, codes: tuple[str, str], skeleton: str, shift: float, table: Table) -> tuple[str, float | None]:
    """The reason to doubt a shift, or an empty text, and the shift that was expected."""
    p = table.predict(nucleus, codes, without=skeleton)
    if not p or abs(p.shift - shift) < LIMIT[nucleus]:
        return "", None
    if p.spheres >= SPHERES and agree(p, nucleus):
        if p.compounds == 1:  # one word against the other: less similar compounds decide
            wider = next((w for n in range(SPHERES - 1, 0, -1) if (w := table.predict(nucleus, codes, without=skeleton, at_most=n))
                          and w.compounds >= ENOUGH), None)
            if wider and abs(wider.shift - shift) < abs(wider.shift - p.shift):
                return "", None
        return SURROUNDINGS, p.shift
    if nucleus == "13C":
        low, high = RANGE[hybridisation(codes[KINDS.index("2D")])]
        if not low <= shift <= high and low <= p.shift <= high:
            return HYBRIDISATION, p.shift
    return "", None


def flags(signals: list[tuple], table: Table) -> list[tuple[str, float | None]]:
    """For signals as (origin, skeleton, codes, nucleus, shift). The table must hold them all."""
    return [flag(nucleus, codes, skeleton, shift, table) for _, skeleton, codes, nucleus, shift in signals]
