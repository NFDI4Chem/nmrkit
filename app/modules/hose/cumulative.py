"""One table of all shifts per HOSE code: nmrshiftdb2 and the dataset, both measured, and COCONUT, predicted.

A row has the numbers of each origin side by side, so measured and predicted shifts are never averaged together.
Measured shifts decide where they describe the surroundings well. The COCONUT shifts only help where the measured
ones know less than MEASURED_ENOUGH spheres and COCONUT knows more: then their error is smaller, see docs.
"""

from __future__ import annotations

import bisect
import gzip
import json
import os
import shutil
import sqlite3
import statistics
from collections.abc import Iterator
from pathlib import Path

from app.modules.dataset.common import UsageError
from app.modules.dataset.storage import connect
from app.modules.hose import coconut, evaluate, ranges
from app.modules.hose.codes import KINDS, SPHERES, cut, hybridisation
from app.modules.hose.table import Prediction, Table, median_of, quantile

CUMULATIVE = "cumulative"
DATABASE = "cumulative.sqlt"
MEASURED_ENOUGH = 4
ORIGINS = ("dataset", "nmrshiftdb2")  # of the measured shifts
RANGE = ("compounds", "shift", "low", "q1", "q3", "high")
COLUMNS = ("nucleus", "kind", "spheres", "code", "nmrshiftdb2_compounds", "nmrshiftdb2_shift", "dataset_compounds", "dataset_shift",
           *(f"measured_{c}" for c in RANGE), *(f"coconut_{c}" for c in RANGE), "hybridisation")
SCHEMA = f"""create table {CUMULATIVE} (nucleus text, kind text, spheres integer, code text,
    {', '.join(f"{c} {'integer' if c.endswith('compounds') else 'real'}" for c in COLUMNS[4:-1])}, hybridisation text,
    primary key ({', '.join(COLUMNS[:4])})) without rowid"""
CUT = "array_to_string(list_slice(string_split(code, '/'), 1, {}), '/')"  # as codes.cut does with a code of six spheres


def choose(measured: Prediction | None, predicted: Prediction | None) -> Prediction | None:
    if predicted and (not measured or measured.spheres < min(MEASURED_ENOUGH, predicted.spheres)):
        return predicted
    return measured


class CumulativeTable:
    """Predicts from the cumulative table in the file that `hose cumulative` writes."""

    basis = CUMULATIVE

    def __init__(self, db: sqlite3.Connection) -> None:
        self.db, self.ranges = db, ranges.read(db)

    def longest(self, origin: str, nucleus: str, codes: tuple[str, str]) -> Prediction | None:
        columns = ", ".join([*(f"{origin}_{c}" for c in ("shift", "low", "high", "compounds", "q1", "q3")), *(f"{o}_compounds" for o in ORIGINS)])
        for spheres in range(SPHERES, 0, -1):
            for kind, code in zip(KINDS, codes):
                row = self.db.execute(f"select {columns} from {CUMULATIVE} where nucleus = ? and kind = ? and spheres = ? and code = ? "
                                      f"and {origin}_compounds > 0", (nucleus, kind, spheres, cut(code, spheres))).fetchone()
                if row:
                    known = {o: n for o, n in zip(ORIGINS, row[6:]) if n} if origin == "measured" else {}
                    return Prediction(*row[:3], spheres, kind, *row[3:6], origin=origin, origins=known)
        return None

    def predict(self, nucleus: str, codes: tuple[str, str]) -> Prediction | None:
        measured = self.longest("measured", nucleus, codes)
        if measured and measured.spheres >= MEASURED_ENOUGH:
            return ranges.with_range(self.ranges, nucleus, measured)
        return ranges.with_range(self.ranges, nucleus, choose(measured, self.longest("coconut", nucleus, codes)))


def rows(corpus: Path, signals: Path, folder: Path) -> Iterator[tuple]:
    """The table's rows in the order of its key. Values count once per constitution, as in the measured table."""
    import duckdb

    db = duckdb.connect()
    db.execute(f"set temp_directory = '{folder / 'temporary'}'")
    db.execute("create table m (nucleus varchar, kind varchar, spheres int, code varchar, basis varchar, compounds int, "
               "shift double, low double, q1 double, q3 double, high double)")
    text = folder / "measured.tsv"
    with sqlite3.connect(f"file:{corpus}?mode=ro", uri=True) as stored, open(text, "w") as out:
        out.writelines("\t".join(map(str, row)) + "\n" for row in stored.execute(
            "select nucleus, kind, spheres, code, basis, compounds, shift, low, q1, q3, high from lookup"))
    db.execute(f"copy m from '{text}' (delim '\t', header false, quote '', escape '')")
    text.unlink()
    for nucleus in ("13C", "1H"):
        for kind in sorted(KINDS):
            for spheres in range(1, SPHERES + 1):
                with_coconut = nucleus == "13C" and kind == "2D"
                source = f"read_parquet('{signals}')" if with_coconut else f"(select * from read_parquet('{signals}') limit 0)"
                result = db.execute(f"""
                    with own as (select {CUT.format(spheres)} code, skeleton, median(shift)::double shift from {source} group by all),
                    c as (select code, count(*) n, median(shift) shift, min(shift) low, quantile_cont(shift, 0.25) q1,
                          quantile_cont(shift, 0.75) q3, max(shift) high from own group by code),
                    k as (select * from m where nucleus = '{nucleus}' and kind = '{kind}' and spheres = {spheres}),
                    a as (select * from k where basis = 'all')
                    select '{nucleus}', '{kind}', {spheres}, coalesce(a.code, c.code) as code,
                        coalesce(n.compounds, 0), n.shift, coalesce(d.compounds, 0), d.shift,
                        coalesce(a.compounds, 0), a.shift, a.low, a.q1, a.q3, a.high,
                        coalesce(c.n, 0), round(c.shift, 2), round(c.low, 2), round(c.q1, 2), round(c.q3, 2), round(c.high, 2)
                    from a full join c on a.code = c.code
                    left join (select * from k where basis = 'nmrshiftdb2') n on n.code = a.code
                    left join (select * from k where basis = 'dataset') d on d.code = a.code order by 4""")
                while batch := result.fetchmany(100_000):
                    yield from ((*row, hybridisation(row[3])) for row in batch)


def without_own(tests: list[tuple], signals: Path, folder: Path, least: int = 3) -> list[Prediction | None]:
    """What COCONUT says to each (origin, skeleton, codes, nucleus, shift), without values of the same constitution."""
    import duckdb

    db = duckdb.connect()
    db.execute(f"set temp_directory = '{folder / 'temporary'}'")
    text = folder / "tests.tsv"
    with open(text, "w") as out:
        out.writelines(f"{n}\t{t[1]}\t{t[2][KINDS.index('2D')]}\n" for n, t in enumerate(tests))
    db.execute("create table t (n int, skeleton varchar, code varchar)")
    db.execute(f"copy t from '{text}' (delim '\t', header false, quote '', escape '')")
    text.unlink()
    found: list[Prediction | None] = [None] * len(tests)
    for spheres in range(least, SPHERES + 1):  # the longest is written last
        db.execute(f"create or replace table w as select n, skeleton, {CUT.format(spheres)} code from t")
        db.execute(f"""create or replace table own as select {CUT.format(spheres)} code, skeleton, median(shift) shift from read_parquet('{signals}')
                       where {CUT.format(spheres)} in (select code from w) group by all""")
        mine = {n: shift for n, shift in db.execute("select n, shift from w join own using (code, skeleton)").fetchall()}
        result = db.execute("select ns, shifts from (select code, list(n) ns from w group by code) "
                            "join (select code, list(shift order by shift) shifts from own group by code) using (code)")
        while row := result.fetchone():
            for n in row[0]:
                values = row[1]
                if n in mine:
                    place = bisect.bisect_left(values, mine[n])
                    values = values[:place] + values[place + 1:]
                if values:
                    found[n] = Prediction(median_of(values), values[0], values[-1], spheres, "2D", len(values), quantile(values, 0.25),
                                          quantile(values, 0.75), origin="coconut")
    return found


def compare(corpus: Path, signals: Path, folder: Path) -> tuple[list[dict], dict]:
    """13C errors with and without COCONUT, for signals whose own constitution is left out everywhere, and the ranges.

    Tested on the fixed test group if the corpus has one; then the measured shifts have nothing of its papers either.
    """
    with sqlite3.connect(f"file:{corpus}?mode=ro", uri=True) as db:
        found = [((o, s, (a, b), "13C", ppm), flag, test) for o, s, a, b, ppm, flag, test in
                 db.execute("select origin, skeleton, code_3d, code_2d, shift, flag, test from shifts where nucleus = '13C'")]
        within = {key: ppm for key, ppm in ranges.read(db).items() if key[1] != "13C"}
    fixed = any(test for *_, test in found)
    known = [signal for signal, _, test in found if test == "tested" or not fixed]  # also those that contradict others
    sure = [signal for signal, flag, test in found if not flag and not test]
    measured = Table()
    for _, skeleton, pair, nucleus, ppm in sure:
        measured.add(nucleus, pair, skeleton, ppm)
    measured.close()
    seen = {s for (o, s, *_), _, _ in found if o == "nmrshiftdb2"}

    def predicted(tests: list[tuple]) -> tuple[list, list, list]:
        first = [measured.predict("13C", t[2], without=t[1]) for t in tests]
        second = without_own(tests, signals, folder)
        return first, second, [choose(a, b) for a, b in zip(first, second)]

    teaching = evaluate.sample([s for s in sure if s[0] == "nmrshiftdb2"]) + [s for s in sure if s[0] == "author"]
    within |= {key: ppm for key, ppm in ranges.calibrate(("13C", p, t[4]) for p, t in zip(predicted(teaching)[2], teaching) if p).items() if key[1] == "13C"}
    by_author = [k for k in known if k[0] == "author"]
    result = []
    for name, tests in (("nmrshiftdb2", evaluate.sample([k for k in known if k[0] == "nmrshiftdb2"])), ("dataset, assigned by authors", by_author),
                        ("the same, compounds that nmrshiftdb2 does not have", [k for k in by_author if k[1] not in seen])):
        if not tests:
            continue
        first, second, both = predicted(tests)
        helped = [bool(p and p.origin == "coconut" and m) for p, m in zip(both, first)]
        for table, given in (("measured", first), ("COCONUT only", second), (CUMULATIVE, both),
                             ("measured, where COCONUT is used", [p if h else None for p, h in zip(first, helped)]),
                             ("COCONUT, where it is used", [p if h else None for p, h in zip(second, helped)])):
            off = [abs(p.shift - t[4]) for p, t in zip(given, tests) if p]
            if off:
                result.append({"tested_on": name, "table": table, "signals": len(tests), "predicted": round(len(off) / len(tests), 4),
                               "mean_error": round(statistics.mean(off), 3), "median_error": round(statistics.median(off), 3),
                               "above_10_ppm": round(sum(o > 10 for o in off) / len(off), 4),
                               **({"inside_range": ranges.covered(within, [("13C", p, t[4]) for p, t in zip(given, tests) if p])} if table == CUMULATIVE else {})})
    return result, within


def cumulative(a, rules, s3=None) -> int:
    root = Path(a.root)
    corpus = root / "corpus.sqlt"
    if not corpus.is_file():
        raise UsageError(f"{corpus} is missing: run hose build first, or unpack hose/corpus.sqlt.gz from the bucket there")
    if a.upload and not a.bucket:
        raise UsageError("--upload needs --bucket")
    signals = coconut.read(a.coconut or coconut.coconut_file(), root / "coconut-codes.parquet", a.jobs)
    part = root / (DATABASE + ".part")
    part.unlink(missing_ok=True)
    db = sqlite3.connect(part)
    db.execute("pragma journal_mode = off")
    db.execute("pragma synchronous = off")
    db.execute(SCHEMA)
    db.executemany(f"insert into {CUMULATIVE} values ({', '.join('?' * len(COLUMNS))})", rows(corpus, signals, root))
    db.execute("create table about (key text primary key, value text)")
    counts = db.execute(f"select count(*), sum(measured_compounds > 0), sum(coconut_compounds > 0), "
                        f"sum(measured_compounds > 0 and coconut_compounds > 0) from {CUMULATIVE}").fetchone()
    errors, within = compare(corpus, signals, root)
    ranges.write(db, within)
    summary = {"rows": counts[0], "measured": counts[1], "coconut": counts[2], "in_both": counts[3], "prediction": errors,
               "coconut_source": coconut.URL, "measured_enough": MEASURED_ENOUGH}
    db.executemany("insert into about values (?, ?)", [(k, json.dumps(v)) for k, v in summary.items()])
    db.commit()
    db.close()
    part.replace(root / DATABASE)
    (root / "cumulative.json").write_text(json.dumps(summary, indent=1))
    print("{} codes: {} with measured shifts, {} with COCONUT shifts, {} with both".format(*counts))
    for r in summary["prediction"]:
        print(f"{r['tested_on']:52}{r['table']:34}{r['predicted']:7.1%} predicted, mean error {r['mean_error']:.2f}, median {r['median_error']:.2f} ppm"
              + (f", {r['inside_range']:.0%} inside the range" if r.get("inside_range") is not None else ""))
    if a.upload:
        s3 = s3 or connect()
        packed = root / (DATABASE + ".gz")
        with open(root / DATABASE, "rb") as source, gzip.open(packed, "wb", 5) as target:
            shutil.copyfileobj(source, target, 1 << 20)
        s3.upload_file(os.fspath(packed), a.bucket, f"hose/{DATABASE}.gz")
        for path in (root / "cumulative.json", signals):
            s3.upload_file(os.fspath(path), a.bucket, f"hose/{path.name}")
        print(f"uploaded to {a.bucket}/hose/", flush=True)
    return 0
