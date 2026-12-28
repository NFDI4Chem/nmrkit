"""The lookup table from HOSE code to measured shifts, and predictions from it.

As in nmrshiftdb2 and Sherlock, a prediction takes the code with the most spheres that the table knows.
Every constitution counts once per code, with the median of its values, so that a compound measured
many times does not outweigh others, and so that a compound can be left out when its own shifts are predicted.
"""

from __future__ import annotations

import bisect
import sqlite3
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from statistics import median

from app.modules.hose.codes import KINDS, SPHERES, cut, hybridisation

NUCLEI = ("13C", "1H")
COLUMNS = ("nucleus", "kind", "spheres", "code", "basis", "compounds", "shift", "low", "q1", "q3", "high", "hybridisation")
SCHEMA = f"""create table lookup (nucleus text, kind text, spheres integer, code text, basis text, compounds integer,
    shift real, low real, q1 real, q3 real, high real, hybridisation text, primary key ({', '.join(COLUMNS[:5])})) without rowid"""


def quantile(values: list[float], share: float) -> float:
    """Between the two nearest values of a sorted list."""
    place = share * (len(values) - 1)
    low = int(place)
    return values[low] + (values[min(low + 1, len(values) - 1)] - values[low]) * (place - low)


@dataclass
class Prediction:
    shift: float
    low: float
    high: float
    spheres: int
    kind: str
    compounds: int  # different constitutions behind the shift
    q1: float
    q3: float
    origin: str = "measured"  # or coconut: from shifts that were predicted themselves
    within: float | None = None  # ppm; 90% of such predictions are not further off, see ranges.py
    # Compounds behind a measured shift in our dataset and in nmrshiftdb2, which can both have the same one.
    origins: dict[str, int] = field(default_factory=dict, compare=False)


class Table:
    """Collects shifts per code. `add` everything, then `close`, then `predict`."""

    def __init__(self) -> None:
        self._raw: dict = defaultdict(lambda: defaultdict(list))
        self._values: dict[tuple, tuple[list[float], dict[str, float]]] = {}

    def add(self, nucleus: str, codes: tuple[str, str], skeleton: str, shift: float) -> None:
        for kind, code in zip(KINDS, codes):
            self._raw[nucleus, kind, code][skeleton].append(shift)

    def close(self) -> None:
        joined: dict = defaultdict(lambda: defaultdict(list))
        for (nucleus, kind, code), by_skeleton in self._raw.items():
            for spheres in range(1, SPHERES + 1):
                target = joined[nucleus, kind, spheres, cut(code, spheres)]
                for skeleton, values in by_skeleton.items():
                    target[skeleton] += values
        self._raw.clear()
        for key, by_skeleton in joined.items():
            own = {skeleton: median(values) for skeleton, values in by_skeleton.items()}
            self._values[key] = (sorted(own.values()), own)

    def __len__(self) -> int:
        return len(self._values)

    def known(self) -> set[tuple[str, int, str]]:
        """(kind, spheres, code) of all codes."""
        return {key[1:] for key in self._values}

    def values(self, nucleus: str, kind: str, spheres: int, code: str, without: str = "") -> list[float]:
        """The sorted shifts of a code, without those of one constitution."""
        values, own = self._values.get((nucleus, kind, spheres, code), ([], {}))
        if without in own:
            n = bisect.bisect_left(values, own[without])
            return values[:n] + values[n + 1:]
        return values

    def predict(self, nucleus: str, codes: tuple[str, str], without: str = "", kinds: tuple[str, ...] = KINDS,
                at_most: int = SPHERES) -> Prediction | None:
        """The most spheres first, and for as many spheres 3D before 2D."""
        for spheres in range(at_most, 0, -1):
            for kind in kinds:
                if values := self.values(nucleus, kind, spheres, cut(codes[KINDS.index(kind)], spheres), without):
                    return Prediction(round(median_of(values), 3), values[0], values[-1], spheres, kind, len(values),
                                      quantile(values, 0.25), quantile(values, 0.75))
        return None

    def rows(self, basis: str) -> Iterable[tuple]:
        for (nucleus, kind, spheres, code), (values, _) in self._values.items():
            yield (nucleus, kind, spheres, code, basis, len(values), round(median_of(values), 3), values[0],
                   round(quantile(values, 0.25), 3), round(quantile(values, 0.75), 3), values[-1], hybridisation(code))


def median_of(values: list[float]) -> float:
    return quantile(values, 0.5)  # the list is sorted already


def of(signals: Iterable[tuple]) -> Table:
    """The table of (origin, skeleton, codes, nucleus, ppm)."""
    new = Table()
    for _, skeleton, codes, nucleus, ppm in signals:
        new.add(nucleus, codes, skeleton, ppm)
    new.close()
    return new


class StoredTable:
    """The table in the file that `hose build` writes. `basis` is all, dataset or nmrshiftdb2."""

    def __init__(self, db: sqlite3.Connection, basis: str = "all") -> None:
        from app.modules.hose import ranges  # which needs this module

        self.db, self.basis = db, basis
        self.ranges = ranges.read(db) if basis == "all" else {}  # they were measured for the whole table

    def predict(self, nucleus: str, codes: tuple[str, str]) -> Prediction | None:
        from app.modules.hose import ranges

        for spheres in range(SPHERES, 0, -1):
            for kind, code in zip(KINDS, codes):
                row = self.db.execute("select shift, low, high, compounds, q1, q3 from lookup where nucleus = ? and kind = ? "
                                      "and spheres = ? and code = ? and basis = ?",
                                      (nucleus, kind, spheres, cut(code, spheres), self.basis)).fetchone()
                if row:
                    return ranges.with_range(self.ranges, nucleus, Prediction(*row[:3], spheres, kind, *row[3:],
                                                                              origins=self._origins(nucleus, kind, spheres, cut(code, spheres))))
        return None

    def _origins(self, *key) -> dict[str, int]:
        return dict(self.db.execute("select basis, compounds from lookup where nucleus = ? and kind = ? and spheres = ? and code = ? "
                                    "and basis in ('dataset', 'nmrshiftdb2')", key))
