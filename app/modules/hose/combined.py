"""Predictions from the lookup table joined with those of the neural network CSP5, for the quick check of the dataset.

`hose predict` and the prediction page take the shift of the network alone and only the range from here, see predict.py.

The table knows measured compounds with the same surroundings; CSP5 has an opinion on all others. Their errors differ, so
a weighted mean of both is closer to the true shift than either. How much CSP5 counts depends on how many spheres the
table knows. The weights, and the range of the joined shift, are learned from shifts that authors assigned, without those
of the test group and with each constitution left out of the table. Where the two are far apart, the shift is doubtful.

The network's shifts are not stored in the lookup table; only the weights are.
"""

from __future__ import annotations

import json
import math
import sqlite3
from bisect import bisect
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean

from app.modules.dataset.common import UsageError
from app.modules.hose import csp5
from app.modules.hose.codes import SPHERES
from app.modules.hose.ranges import SHARE
from app.modules.hose.table import Prediction

FAR = {"13C": 2.0, "1H": 0.2}  # ppm between table and CSP5, from where the shift is doubtful
GAPS = {"13C": (0.5, 1.0, 2.0, 5.0), "1H": (0.05, 0.1, 0.2, 0.5)}  # where the next class of ranges starts
ENOUGH = 30  # known shifts to learn a weight from; with fewer CSP5 decides alone
STEPS = 10
SCHEMA = """create table csp5_weights (nucleus text, spheres integer, weight real, primary key (nucleus, spheres)) without rowid;
create table csp5_ranges (nucleus text, gap integer, within real, primary key (nucleus, gap)) without rowid;"""


def mix(p: Prediction, expected: float, weight: float) -> float:
    return (1 - weight) * p.shift + weight * expected


@dataclass
class Weights:
    """How much CSP5 counts, by (nucleus, spheres), and the range, by (nucleus, class of the distance between both)."""
    weights: dict[tuple[str, int], float] = field(default_factory=dict)
    ranges: dict[tuple[str, int], float] = field(default_factory=dict)

    def shift(self, nucleus: str, p: Prediction, expected: float) -> float:
        return mix(p, expected, self.weights.get((nucleus, p.spheres), 1.0))

    def within(self, nucleus: str, p: Prediction, expected: float) -> float | None:
        return self.ranges.get((nucleus, bisect(GAPS[nucleus], abs(p.shift - expected))))

    def learn(self, nucleus: str, known: Iterable[tuple[Prediction, float, float]]) -> None:
        """From (prediction of the table, shift that CSP5 expects, true shift)."""
        known = list(known)
        for spheres in range(1, SPHERES + 1):
            some = [k for k in known if k[0].spheres == spheres]
            if len(some) >= ENOUGH:
                self.weights[nucleus, spheres] = min((n / STEPS for n in range(STEPS + 1)),
                                                     key=lambda w: mean(abs(mix(p, e, w) - ppm) for p, e, ppm in some))
        off = defaultdict(list)
        for p, expected, ppm in known:
            off[bisect(GAPS[nucleus], abs(p.shift - expected))].append(abs(self.shift(nucleus, p, expected) - ppm))
        for gap, values in off.items():
            if len(values) >= ENOUGH:
                values.sort()
                self.ranges[nucleus, gap] = round(values[min(math.ceil((len(values) + 1) * SHARE), len(values)) - 1], 3)

    def write(self, db: sqlite3.Connection) -> None:
        db.executescript(SCHEMA)
        db.executemany("insert into csp5_weights values (?, ?, ?)", [(*key, w) for key, w in self.weights.items()])
        db.executemany("insert into csp5_ranges values (?, ?, ?)", [(*key, w) for key, w in self.ranges.items()])

    @classmethod
    def read(cls, db: sqlite3.Connection) -> Weights | None:
        """None for a file without weights."""
        if not db.execute("select 1 from sqlite_master where name = 'csp5_weights'").fetchone():
            return None
        return cls(*({(n, key): value for n, key, value in db.execute(f"select * from {name}")} for name in ("csp5_weights", "csp5_ranges")))


def stored(corpus: sqlite3.Connection, path: Path, nucleus: str) -> dict[tuple[str, int, str], float]:
    """What CSP5 expects for the shifts that authors assigned, by (compound, atom, solvent), from the file that `hose build --csp5` keeps."""
    kept, found = sqlite3.connect(f"file:{path}?mode=ro", uri=True), {}
    signals = defaultdict(list)
    for compound, atom, solvent, smiles in corpus.execute("select distinct compound_id, atom, solvent, smiles from shifts join compounds using (compound_id) "
                                                          "where origin = 'author' and nucleus = ?", (nucleus,)):
        signals[smiles, solvent].append((compound, atom))
    for (smiles, solvent), atoms in signals.items():
        row = kept.execute("select found from predictions where smiles = ? and solvent = ? order by version desc",
                           (smiles, csp5.solvent_name(solvent or ""))).fetchone()
        expected = json.loads(row[0]) if row else {"error": "not predicted"}
        if "error" not in expected:
            values = csp5.joined(expected)[nucleus]
            found.update({(compound, atom, solvent): values[atom].shift for compound, atom in atoms if atom in values})
    kept.close()
    return found


def expected(smiles: str, solvent: str = "") -> dict[str, dict[int, float]]:
    """What the networks expect for a structure, by nucleus and atom; empty if they cannot read it."""
    try:
        from app.modules.hose.averaged import expected as ask

        return ask(smiles, solvent)
    except ImportError as e:
        raise UsageError(f"CSP5 needs the package {e.name}: pip install csp5") from e
