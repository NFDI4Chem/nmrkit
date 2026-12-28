"""How far a prediction may be off: the range that holds the true shift in about 90% of cases.

The quartiles of a code say how its known shifts are spread, not how good a prediction is: two compounds can agree by
chance. So the range comes from experience. Known shifts are predicted without their own constitution, and the
predictions are sorted into classes by nucleus, spheres, number of compounds and spread. The range of a class is the
distance from the true shift that 90% of its predictions stay within.
"""

from __future__ import annotations

import math
from bisect import bisect
from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import replace
from itertools import product

from app.modules.hose.codes import SPHERES
from app.modules.hose.table import NUCLEI, Prediction

SHARE = 0.9
COMPOUNDS = (2, 3, 6, 21)  # where the next class starts
SPREADS = {"13C": (0.3, 1.0, 2.5, 6.0), "1H": (0.02, 0.05, 0.12, 0.3)}  # ppm between the quartiles
ENOUGH = 100  # predictions for a class of its own; smaller ones take the range of a wider class
SCHEMA = """create table ranges (origin text, nucleus text, spheres integer, compounds integer, spread integer, within real,
    primary key (origin, nucleus, spheres, compounds, spread)) without rowid"""


def place(nucleus: str, p: Prediction) -> tuple[str, str, int, int, int]:
    return p.origin, nucleus, p.spheres, bisect(COMPOUNDS, p.compounds), bisect(SPREADS[nucleus], p.q3 - p.q1)


def wider(key: tuple) -> Iterator[tuple]:
    """The class itself, then the classes that hold it."""
    origin, nucleus, spheres, compounds, spread = key
    yield from (key, (origin, nucleus, spheres, None, spread), (origin, nucleus, spheres, None, None), (origin, nucleus, None, None, None))


def calibrate(known: Iterable[tuple[str, Prediction, float]]) -> dict[tuple, float]:
    """The distance for each class, from (nucleus, prediction, true shift)."""
    off = defaultdict(list)
    for nucleus, p, ppm in known:
        for key in wider(place(nucleus, p)):
            off[key].append(abs(p.shift - ppm))
    within = {}
    for key, values in off.items():
        if len(values) >= ENOUGH or key[2] is None:
            values.sort()
            within[key] = round(values[min(math.ceil((len(values) + 1) * SHARE), len(values)) - 1], 3)
    result = {}
    for key in product({k[0] for k in off}, NUCLEI, range(1, SPHERES + 1), range(len(COMPOUNDS) + 1), range(max(map(len, SPREADS.values())) + 1)):
        if found := next((within[k] for k in wider(key) if k in within), None):
            result[key] = found
    return result


def covered(ranges: dict[tuple, float], known: Iterable[tuple[str, Prediction, float]]) -> float | None:
    """The share of true shifts inside the range."""
    inside = [abs(p.shift - ppm) <= ranges[key] for nucleus, p, ppm in known if (key := place(nucleus, p)) in ranges]
    return round(sum(inside) / len(inside), 3) if inside else None


def with_range(ranges: dict[tuple, float], nucleus: str, p: Prediction | None) -> Prediction | None:
    return replace(p, within=ranges.get(place(nucleus, p))) if p else None


def write(db, ranges: dict[tuple, float]) -> None:
    db.execute(SCHEMA)
    db.executemany("insert into ranges values (?, ?, ?, ?, ?, ?)", [(*key, within) for key, within in ranges.items()])


def read(db) -> dict[tuple, float]:
    """Empty for files from before there were ranges."""
    if not db.execute("select 1 from sqlite_master where name = 'ranges'").fetchone():
        return {}
    return {tuple(row[:5]): row[5] for row in db.execute("select * from ranges")}
