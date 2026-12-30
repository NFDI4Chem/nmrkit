"""Shifts that the tables and CSP5 expect for each compound of the dataset, without anything the compound itself taught them.

The cumulative table holds the compound's own spectra. Compared with it, every spectrum would fit its structure. So the
expected shifts are worked out anew from the sources of the table. Left out are, from every source,

  - the shifts of the compound's own constitution, and
  - those of all constitutions that a paper with this compound describes, as NMRexp may have read the same paper.

CSP5 cannot unlearn a compound: nmrshiftdb2 and NMRexp, which it was trained on, hold some of ours.
"""

from __future__ import annotations

import sqlite3
from bisect import bisect_left
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

import numpy as np

from app.modules.hose import ranges
from app.modules.hose.codes import KINDS, SPHERES, cut
from app.modules.hose.cumulative import CALCULATED_BELOW, CUT, MEASURED_ENOUGH, NOTHING, Sources, choose, connected, load
from app.modules.hose.table import NUCLEI, Prediction

DATABASE = "left-out.sqlt"
SCHEMA = """create table expected (compound_id text, nucleus text, atom integer, shift real, low real, high real, spheres integer, kind text,
    compounds integer, q1 real, q3 real, origin text, within real, code text, primary key (compound_id, nucleus, atom)) without rowid;
create table made_from (mark text);"""


def without(values: list[float], own: list[float]) -> Callable[[float], float] | None:
    """Quantiles of the sorted `values` after taking out the sorted `own`, which are among them. None if nothing is left."""
    places: list[int] = []
    for value in own:
        places.append(max(bisect_left(values, value), places[-1] + 1 if places else 0))
    left = len(values) - len(places)

    def nth(n: int) -> float:
        for place in places:
            n += place <= n
        return values[n]

    def quantile(share: float) -> float:
        low, part = divmod(share * (left - 1), 1)
        return nth(int(low)) if not part else nth(int(low)) * (1 - part) + nth(int(low) + 1) * part

    return quantile if left else None


def longest(db, source: str, tests: str, kind: str, origin: str) -> dict[int, Prediction]:
    """For each row (n, skeleton, code) of `tests` what the longest known code says. `source` is SQL for (skeleton, code, shift)."""
    db.execute(f"create or replace temp table rest as from {tests}")
    found: dict[int, Prediction] = {}
    for spheres in range(SPHERES, 0, -1):
        short = CUT.format(spheres)
        db.execute(f"create or replace temp table w as select dense_rank() over (order by skeleton, {short}) g, n, skeleton, {short} code from rest")
        members, groups, own = defaultdict(list), defaultdict(set), defaultdict(list)
        for g, n, code in db.execute("select g, n, code from w").fetchall():
            members[g].append(n)
            groups[code].add(g)
        db.execute(f"""create or replace temp table own as select {short} code, skeleton other, median(shift)::double shift from {source}
                       where {short} in (select code from w) group by all""")
        for g, shift in db.execute("select g, shift from (select distinct g, skeleton, code from w) join related using (skeleton) "
                                   "join own using (code, other) order by g, shift").fetchall():
            own[g].append(shift)
        result = db.execute("select code, list(shift order by shift) from own group by code")
        done = []
        while row := result.fetchone():
            for g in groups[row[0]]:
                if quantile := without(row[1], own.get(g, [])):
                    p = Prediction(quantile(0.5), quantile(0), quantile(1), spheres, kind, len(row[1]) - len(own.get(g, [])),
                                   quantile(0.25), quantile(0.75), origin=origin)
                    found.update((n, p) for n in members[g])
                    done += members[g]
        db.register("done", {"n": np.array(done, dtype=np.int64)})
        db.execute("delete from rest where n in (select n from done)")
        db.unregister("done")
    return found


def made_from(path: Path) -> str | None:
    """The mark of the file; None if there is no such file or it has none."""
    if not path.is_file():
        return None
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as db:
        known = db.execute("select 1 from sqlite_master where name = 'made_from'").fetchone()
        return db.execute("select mark from made_from").fetchone()[0] if known else None


def related(papers: Iterable[set[str]], constitutions: Iterable[str]) -> Iterator[tuple[str, str]]:
    """Which constitutions may not say anything about each constitution: itself, and those of its papers."""
    together = defaultdict(set)
    for members in papers:
        for one in members:
            together[one] |= members
    for one in constitutions:
        yield from ((one, other) for other in together[one] | {one})


def predict(corpus: Path, sources: Sources, folder: Path, papers: Iterable[set[str]], limits: dict, mark: str = "") -> None:
    """Writes the file with the shifts expected by the tables, for every carbon and every carbon with hydrogens.

    `limits` are the ranges of the cumulative table, learned without the fixed test group. `mark` says what the file was made from."""
    path = folder / (DATABASE + ".part")
    path.unlink(missing_ok=True)
    result = sqlite3.connect(path)
    result.executescript(SCHEMA)
    result.execute("insert into made_from values (?)", (mark,))
    with sqlite3.connect(f"file:{corpus}?mode=ro", uri=True) as stored:
        atoms = stored.execute("select compound_id, atom, skeleton, hydrogens, code_3d, code_2d from atoms join compounds using (compound_id)").fetchall()
        shifts = stored.execute("select nucleus, skeleton, code_3d, code_2d, shift from shifts where flag = ''").fetchall()
    db = connected(folder)
    load(db, folder, "s", "nucleus varchar, skeleton varchar, code_3d varchar, code_2d varchar, shift double",
         ((nucleus, skeleton, stereo, flat, ppm) for nucleus, skeleton, stereo, flat, ppm in shifts))
    load(db, folder, "related", "skeleton varchar, other varchar", related(papers, {a[2] for a in atoms}))
    for nucleus in NUCLEI:
        numbers: dict[tuple, int] = {}
        for _, _, skeleton, hydrogens, stereo, flat in atoms:
            if nucleus == "13C" or hydrogens:
                numbers.setdefault((skeleton, stereo, flat), len(numbers))
        load(db, folder, "t", "n int, skeleton varchar, code_3d varchar, code_2d varchar", ((n, skeleton, stereo, flat) for (skeleton, stereo, flat), n in numbers.items()))
        flat = longest(db, f"(select skeleton, code_2d code, shift from s where nucleus = '{nucleus}' union all from {sources.signals('nmrexp', nucleus)})",
                       "(select n, skeleton, code_2d code from t)", "2D", "measured")
        stereo = longest(db, f"(select skeleton, code_3d code, shift from s where nucleus = '{nucleus}')", "(select n, skeleton, code_3d code from t)", "3D", "measured")
        measured = {n: a if (a := stereo.get(n)) and (not (b := flat.get(n)) or a.spheres >= b.spheres) else flat.get(n) for n in numbers.values()}
        others = []
        for origin, below in (("dft8k", CALCULATED_BELOW), ("coconut", MEASURED_ENOUGH)):
            source = sources.signals(origin, nucleus)
            load(db, folder, "poor", "n int", ((n,) for n, p in measured.items() if not p or p.spheres < below))
            others.append(longest(db, source, "(select n, skeleton, code_2d code from t semi join poor using (n))", "2D", origin) if source != NOTHING else {})
            db.execute("drop table poor")
        best = {n: ranges.with_range(limits, nucleus, choose(p, *(o.get(n) for o in others))) for n, p in measured.items()}
        result.executemany(f"insert into expected values ({', '.join('?' * 14)})", (
            (cid, nucleus, atom, p.shift, p.low, p.high, p.spheres, p.kind, p.compounds, p.q1, p.q3, p.origin, p.within, cut(pair[KINDS.index(p.kind)], p.spheres))
            for cid, atom, skeleton, hydrogens, *pair in atoms if (nucleus == "13C" or hydrogens) and (p := best[numbers[(skeleton, *pair)]])))
        db.execute("drop table t")
        result.commit()
        print(f"{nucleus}: shifts expected for {len(numbers)} surroundings", flush=True)
    result.close()
    path.replace(folder / DATABASE)
