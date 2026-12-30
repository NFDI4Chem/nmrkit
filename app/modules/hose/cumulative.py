"""One table of all shifts per HOSE code: nmrshiftdb2, the dataset and NMRexp, all measured, DFT8K, calculated, and COCONUT, predicted.

A row has the numbers of each origin side by side. Only measured shifts are joined, in the columns measured_*; calculated
and predicted ones are never averaged with them. NMRexp and DFT8K are optional, see external.py.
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
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path

from app.modules.dataset.common import UsageError
from app.modules.dataset.storage import connect
from app.modules.hose import coconut, combined, evaluate, external, multiplets, page, ranges
from app.modules.hose.codes import KINDS, SPHERES, cut, hybridisation
from app.modules.hose.table import NUCLEI, Prediction, Table, median_of, quantile

CUMULATIVE = "cumulative"
WITH_CSP5 = "cumulative with CSP5"
DATABASE = "cumulative.sqlt"
MEASURED_ENOUGH = 4
ORIGINS = ("dataset", "nmrshiftdb2", "nmrexp")  # of the measured shifts
CALCULATED_BELOW = 3  # spheres; DFT shifts count only where next to nothing is measured
RANGE = ("compounds", "shift", "low", "q1", "q3", "high")
COLUMNS = ("nucleus", "kind", "spheres", "code", "nmrshiftdb2_compounds", "nmrshiftdb2_shift", "dataset_compounds", "dataset_shift",
           "nmrexp_compounds", "nmrexp_shift", *(f"measured_{c}" for c in RANGE), *(f"dft8k_{c}" for c in RANGE), *(f"coconut_{c}" for c in RANGE),
           "hybridisation", "multiplet_compounds", "multiplets")
TEXTS = ("nucleus", "kind", "code", "hybridisation", "multiplets")
SCHEMA = f"""create table {CUMULATIVE} ({', '.join(f"{c} {'text' if c in TEXTS else 'integer' if c == 'spheres' or c.endswith('compounds') else 'real'}" for c in COLUMNS)},
    primary key ({', '.join(COLUMNS[:4])})) without rowid"""
CUT = "array_to_string(list_slice(string_split(code, '/'), 1, {}), '/')"  # as codes.cut does with a code of six spheres


NO_MULTIPLETS = "(select '' as code, 0 as n, '' as found limit 0)"
NOTHING = "(select '' as skeleton, '' as code, 0.0::float as shift limit 0)"


@dataclass
class Sources:
    """The Parquet files with skeleton, code, shift and, but for COCONUT, nucleus."""
    coconut: Path
    nmrexp: Path | None = None
    dft8k: Path | None = None
    split: bool = False  # nmrexp has the splitting of its 1H signals

    def signals(self, origin: str, nucleus: str) -> str:
        """SQL for (skeleton, code, shift) of an origin; no rows if there is none."""
        path = getattr(self, origin)
        if path is None or origin == "coconut" and nucleus != "13C":
            return NOTHING
        only = "" if origin == "coconut" else f" where nucleus = '{nucleus}'"
        return f"(select skeleton, code, shift from read_parquet('{path}'){only})"

    def multiplets(self, nucleus: str, spheres: int) -> str:
        """SQL for the splitting of the 1H signals of each code; no rows if NMRexp was read without it."""
        if nucleus != "1H" or self.nmrexp is None or not self.split:
            return NO_MULTIPLETS
        return multiplets.by_code(f"read_parquet('{self.nmrexp}')", CUT.format(spheres))


def choose(measured: Prediction | None, calculated: Prediction | None, predicted: Prediction | None) -> Prediction | None:
    """Measured shifts if they know enough. Of the others the one that knows more, if it also knows more than the measured ones."""
    best = measured
    for other, enough in ((calculated, CALCULATED_BELOW), (predicted, MEASURED_ENOUGH)):
        if other and (not best or best.spheres < min(enough, other.spheres)):
            best = other
    return best


class CumulativeTable:
    """Predicts from the cumulative table in the file that `hose cumulative` writes."""

    basis = CUMULATIVE

    def __init__(self, db: sqlite3.Connection) -> None:
        self.db, self.ranges = db, ranges.read(db)
        columns = {row[1] for row in db.execute(f"pragma table_info({CUMULATIVE})")}
        self.origins = {o for o in ("dft8k", "coconut") if f"{o}_shift" in columns}  # older files have no dft8k
        self.split = "multiplets" in columns
        self.measured = [o for o in ORIGINS if f"{o}_shift" in columns]

    def longest(self, origin: str, nucleus: str, codes: tuple[str, str]) -> Prediction | None:
        columns = ", ".join([*(f"{origin}_{c}" for c in ("shift", "low", "high", "compounds", "q1", "q3")), *(f"{o}_compounds" for o in self.measured)])
        for spheres in range(SPHERES, 0, -1):
            for kind, code in zip(KINDS, codes):
                row = self.db.execute(f"select {columns} from {CUMULATIVE} where nucleus = ? and kind = ? and spheres = ? and code = ? "
                                      f"and {origin}_compounds > 0", (nucleus, kind, spheres, cut(code, spheres))).fetchone()
                if row:
                    known = {o: n for o, n in zip(self.measured, row[6:]) if n} if origin == "measured" else {}
                    return Prediction(*row[:3], spheres, kind, *row[3:6], origin=origin, origins=known)
        return None

    def multiplet(self, codes: tuple[str, str]) -> multiplets.Multiplet | None:
        """How the 1H signal is probably split, from the longest code with a known pattern. None in files made without."""
        for spheres in range(SPHERES, multiplets.LEAST_SPHERES - 1, -1) if self.split else ():
            row = self.db.execute(f"select multiplet_compounds, multiplets from {CUMULATIVE} where nucleus = '1H' and kind = '2D' and spheres = ? and code = ?",
                                  (spheres, cut(codes[KINDS.index("2D")], spheres))).fetchone()
            if row and (found := multiplets.best(*row, spheres)):
                return found
        return None

    def predict(self, nucleus: str, codes: tuple[str, str]) -> Prediction | None:
        measured = self.longest("measured", nucleus, codes)
        if measured and measured.spheres >= MEASURED_ENOUGH:
            return ranges.with_range(self.ranges, nucleus, measured)
        others = [self.longest(origin, nucleus, codes) for origin in ("dft8k", "coconut") if origin in self.origins]
        return ranges.with_range(self.ranges, nucleus, choose(measured, *([None] * (2 - len(others)) + others)))


def connected(folder: Path):
    import duckdb

    db = duckdb.connect()
    db.execute(f"set temp_directory = '{folder / 'temporary'}'")
    db.execute("set memory_limit = '9GB'")
    return db


def load(db, folder: Path, name: str, columns: str, lines: Iterator[tuple]) -> None:
    """A table in DuckDB from rows of Python values, by way of a text file."""
    text = folder / f"{name}.tsv"
    with open(text, "w") as out:
        out.writelines("\t".join(map(str, row)) + "\n" for row in lines)
    db.execute(f"create table {name} ({columns})")
    db.execute(f"copy {name} from '{text}' (delim '\t', header false, quote '', escape '')")
    text.unlink()


def by_code(source: str, spheres: int) -> str:
    """SQL: the numbers for each code of a source. Values count once per constitution, as in the measured table."""
    return f"""(select code, count(*) n, median(shift) shift, min(shift) low, quantile_cont(shift, 0.25) q1, quantile_cont(shift, 0.75) q3, max(shift) high
        from (select {CUT.format(spheres)} code, skeleton, median(shift)::double shift from {source} group by all) group by code)"""


def rows(corpus: Path, sources: Sources, folder: Path) -> Iterator[tuple]:
    """The table's rows in the order of its key."""
    db = connected(folder)
    with sqlite3.connect(f"file:{corpus}?mode=ro", uri=True) as stored:
        load(db, folder, "m", "nucleus varchar, kind varchar, spheres int, code varchar, basis varchar, n int, shift double, low double, q1 double, "
             "q3 double, high double", stored.execute("select nucleus, kind, spheres, code, basis, compounds, shift, low, q1, q3, high from lookup"))
        if sources.nmrexp:
            load(db, folder, "s", "nucleus varchar, skeleton varchar, code varchar, shift double",
                 stored.execute("select nucleus, skeleton, code_2d, shift from shifts where flag = ''"))

    def numbers(name: str, digits: int = 3) -> str:
        return ", ".join([f"coalesce({name}.n, 0)", *(f"round({name}.{c}, {digits})" for c in RANGE[1:])])

    for nucleus in NUCLEI:
        for kind in sorted(KINDS):
            flat = kind == "2D"  # the other sources have no 3D codes
            nmrexp, dft8k, predicted = (sources.signals(o, nucleus) if flat else NOTHING for o in ("nmrexp", "dft8k", "coconut"))
            for spheres in range(1, SPHERES + 1):
                known = f"(select * from m where nucleus = '{nucleus}' and kind = '{kind}' and spheres = {spheres} and basis = '{{}}')"
                measured = known.format("all")
                if flat and sources.nmrexp:
                    measured = by_code(f"(select skeleton, code, shift from s where nucleus = '{nucleus}' union all from {nmrexp})", spheres)
                # One after the other: together they need more memory and disk than most computers have.
                for name, source in (("a", measured), ("x", by_code(nmrexp, spheres)), ("f", by_code(dft8k, spheres)), ("c", by_code(predicted, spheres)),
                                     ("j", sources.multiplets(nucleus, spheres) if flat else NO_MULTIPLETS)):
                    db.execute(f"create or replace table {name} as from {source}")
                result = db.execute(f"""
                    with codes as (select code from a union select code from f union select code from c)
                    select '{nucleus}', '{kind}', {spheres}, codes.code,
                        coalesce(n.n, 0), n.shift, coalesce(d.n, 0), d.shift, coalesce(x.n, 0), round(x.shift, 3),
                        {numbers('a')}, {numbers('f')}, {numbers('c', 2)}, coalesce(j.n, 0), j.found
                    from codes left join a using (code) left join x using (code) left join f using (code) left join c using (code) left join j using (code)
                    left join {known.format('nmrshiftdb2')} n using (code) left join {known.format('dataset')} d using (code) order by 4""")
                while batch := result.fetchmany(100_000):
                    yield from ((*row[:-2], hybridisation(row[3]), *row[-2:]) for row in batch)


def without_own(db, tests: list[tuple], source: str, folder: Path, origin: str, least: int = 1) -> list[Prediction | None]:
    """What the 2D codes of a source say to each (origin, skeleton, codes, nucleus, shift), without values of the same constitution.

    `source` is SQL for (skeleton, code, shift) of the nucleus of the tests.
    """
    db.execute("drop table if exists t")
    load(db, folder, "t", "n int, skeleton varchar, code varchar", ((n, t[1], t[2][KINDS.index("2D")]) for n, t in enumerate(tests)))
    found: list[Prediction | None] = [None] * len(tests)
    for spheres in range(least, SPHERES + 1):  # the longest is written last
        db.execute(f"create or replace table w as select n, skeleton, {CUT.format(spheres)} code from t")
        db.execute(f"""create or replace table own as select {CUT.format(spheres)} code, skeleton, median(shift) shift from {source}
                       where {CUT.format(spheres)} in (select code from w) group by all""")
        mine = dict(db.execute("select n, shift from w join own using (code, skeleton)").fetchall())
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
                                          quantile(values, 0.75), origin=origin)
    return found


def compare(corpus: Path, sources: Sources, folder: Path) -> tuple[list[dict], dict, combined.Weights]:
    """Errors with and without the other sources, for signals whose own constitution is left out everywhere, the ranges, and the weights of CSP5.

    Tested on the fixed test group if the corpus has one; then the measured shifts have nothing of its papers either.
    """
    result, within, weights = [], {}, combined.Weights()
    for nucleus in NUCLEI:
        errors, found = compare_nucleus(corpus, sources, folder, nucleus, weights)
        result += errors
        within |= found
    return result, within, weights


def compare_nucleus(corpus: Path, sources: Sources, folder: Path, nucleus: str, weights: combined.Weights) -> tuple[list[dict], dict]:
    with sqlite3.connect(f"file:{corpus}?mode=ro", uri=True) as stored:
        found = [((o, s, (a, b), nucleus, ppm, key), flag, test) for o, s, a, b, ppm, flag, test, *key in
                 stored.execute("select origin, skeleton, code_3d, code_2d, shift, flag, test, compound_id, atom, solvent from shifts where nucleus = ?", (nucleus,))]
        network = combined.stored(stored, folder / "csp5.sqlt", nucleus) if (folder / "csp5.sqlt").exists() else {}
    fixed = any(test for *_, test in found)
    known = [signal for signal, _, test in found if test == "tested" or not fixed]  # also those that contradict others
    sure = [signal for signal, flag, test in found if not flag and not test]
    if not sure or not known:
        return [], {}
    held_out = {signal[1] for signal, _, test in found if test == "tested"}
    seen = {s for (o, s, *_), _, _ in found if o == "nmrshiftdb2"}
    measured = Table()
    for _, skeleton, pair, _, ppm, _ in sure:
        measured.add(nucleus, pair, skeleton, ppm)
    measured.close()
    db = connected(folder)
    load(db, folder, "s", "skeleton varchar, code varchar, shift double", ((s[1], s[2][KINDS.index("2D")], s[4]) for s in sure))
    load(db, folder, "h", "skeleton varchar", ((s,) for s in held_out))
    nmrexp = f"(from {sources.signals('nmrexp', nucleus)} where skeleton not in (from h))"

    def predicted(tests: list[tuple]) -> dict[str, list]:
        """By table: the measured shifts of the corpus alone, with those of NMRexp, and with everything."""
        first = joined = [measured.predict(nucleus, t[2], without=t[1]) for t in tests]
        if sources.nmrexp:
            flat = without_own(db, tests, f"(select skeleton, code, shift from s union all from {nmrexp})", folder, "measured")
            stereo = [measured.predict(nucleus, t[2], without=t[1], kinds=("3D",)) for t in tests]
            joined = [a if a and (not b or a.spheres >= b.spheres) else b for a, b in zip(stereo, flat)]
        others = [without_own(db, tests, sources.signals(o, nucleus), folder, o) if getattr(sources, o) and (o != "coconut" or nucleus == "13C")
                  else [None] * len(tests) for o in ("dft8k", "coconut")]
        together = {"measured": first, "measured with NMRexp": joined, "DFT8K added": [choose(a, b, None) for a, b in zip(joined, others[0])],
                    "COCONUT only": others[1], CUMULATIVE: [choose(*three) for three in zip(joined, *others)]}
        unused = [name for name, given in (("measured with NMRexp", sources.nmrexp), ("DFT8K added", sources.dft8k and nucleus == "1H"),
                                           ("COCONUT only", nucleus == "13C")) if not given]
        return {name: values for name, values in together.items() if name not in unused}

    teaching = evaluate.sample([s for s in sure if s[0] == "nmrshiftdb2"]) + [s for s in sure if s[0] == "author"]
    taught = predicted(teaching)[CUMULATIVE]
    within = ranges.calibrate((nucleus, p, t[4]) for p, t in zip(taught, teaching) if p)
    weights.learn(nucleus, [(p, network[key], t[4]) for p, t in zip(taught, teaching) if p and t[0] == "author" and (key := tuple(t[5])) in network])
    within = {key: ppm for key, ppm in within.items() if key[1] == nucleus}
    sets: dict[str, list[tuple]] = defaultdict(list)
    for signal in known:
        if signal[0] == "nmrshiftdb2":
            sets["nmrshiftdb2"].append(signal)
        elif signal[0] == "author":
            sets["dataset, assigned by authors"].append(signal)
            if signal[1] not in seen:
                sets["the same, compounds that nmrshiftdb2 does not have"].append(signal)
        elif fixed:
            sets["dataset, matched by program"].append(signal)
    result = []
    for name, tests in sets.items():
        tests = evaluate.sample(tests)
        by_table = predicted(tests)
        if network and tests[0][0] == "author":
            by_table[WITH_CSP5] = [replace(p, shift=weights.shift(nucleus, p, e), within=weights.within(nucleus, p, e))
                                   if p and (e := network.get(tuple(t[5]))) is not None else p for p, t in zip(by_table[CUMULATIVE], tests)]
        for table, given in by_table.items():
            pairs = [(p, t[4]) for p, t in zip(given, tests) if p]
            if not pairs:
                continue
            off = [abs(p.shift - ppm) for p, ppm in pairs]
            result.append({"tested_on": name, "nucleus": nucleus, "table": table, "signals": len(tests), "predicted": round(len(off) / len(tests), 4),
                           "mean_error": round(statistics.mean(off), 3), "median_error": round(statistics.median(off), 3),
                           "with_4_spheres": round(sum(p.spheres >= 4 for p, _ in pairs) / len(tests), 3),
                           **({"by_spheres": by_spheres([(p.spheres, o) for o, (p, _) in zip(off, pairs)])} if table in (CUMULATIVE, WITH_CSP5) else {}),
                           **({"inside_range": ranges.covered(within, [(nucleus, p, ppm) for p, ppm in pairs])} if table == CUMULATIVE else {}),
                           **({"inside_range": round(sum(o <= p.within for o, (p, _) in zip(off, pairs) if p.within) / max(1, sum(p.within is not None for p, _ in pairs)), 3)}
                              if table == WITH_CSP5 else {})})
    return result, within


def by_spheres(found: list[tuple[int, float]]) -> list[dict]:
    """How many of the tested shifts were predicted from codes of each length, and how far off they were."""
    off = defaultdict(list)
    for spheres, error in found:
        off[spheres].append(error)
    return [{"spheres": n, "signals": len(off[n]), "mean_error": round(statistics.mean(off[n]), 3), "median_error": round(statistics.median(off[n]), 3)}
            for n in sorted(off)]


def coverage(db) -> list[dict]:
    """Codes of each nucleus and length: with measured shifts, and those that only have calculated or predicted ones."""
    names = ("nucleus", "kind", "spheres", "codes", "measured", "calculated_only", "predicted_only")
    return [dict(zip(names, row)) for row in db.execute(f"""
        select nucleus, kind, spheres, count(*), sum(measured_compounds > 0), sum(measured_compounds = 0 and dft8k_compounds > 0),
            sum(measured_compounds = 0 and dft8k_compounds = 0 and coconut_compounds > 0) from {CUMULATIVE} group by nucleus, kind, spheres""")]


def contents(corpus: Path, sources: Sources) -> list[dict]:
    """The shifts and constitutions that each source gives to the table; those left out as contradictions are not counted."""
    import duckdb

    with sqlite3.connect(f"file:{corpus}?mode=ro", uri=True) as stored:
        shifts = {(o, n): c for o, n, c in stored.execute("select origin, nucleus, count(*) from shifts where flag = '' group by origin, nucleus")}
        known = dict(stored.execute("select origin, count(distinct skeleton) from shifts where flag = '' group by origin"))
    for origin in ("nmrexp", "dft8k", "coconut"):
        if path := getattr(sources, origin):
            read = f"read_parquet('{path}')"
            if origin == "coconut":
                shifts[origin, "13C"] = duckdb.execute(f"select count(*) from {read}").fetchone()[0]
            else:
                shifts |= {(origin, n): c for n, c in duckdb.execute(f"select nucleus, count(*) from {read} group by nucleus").fetchall()}
            known[origin] = duckdb.execute(f"select count(distinct skeleton) from {read}").fetchone()[0]
    return [{"origin": origin, "constitutions": count, "13C": shifts.get((origin, "13C"), 0), "1H": shifts.get((origin, "1H"), 0)}
            for origin, count in known.items()]


def cumulative(a, rules, s3=None) -> int:
    root = Path(a.root)
    corpus = root / "corpus.sqlt"
    if not corpus.is_file():
        raise UsageError(f"{corpus} is missing: run hose build first, or unpack hose/corpus.sqlt.gz from the bucket there")
    if a.upload and not a.bucket:
        raise UsageError("--upload needs --bucket")
    if a.nmrexp_lists and not a.nmrexp:
        raise UsageError("--nmrexp-lists needs --nmrexp, which says what atoms the signals belong to")
    split = multiplets.read(a.nmrexp_lists, a.nmrexp, root / "nmrexp-multiplets.parquet") if a.nmrexp_lists else None
    sources = Sources(coconut.read(a.coconut or coconut.coconut_file(), root / "coconut-codes.parquet", a.jobs),
                      *(external.read(files, root / f"{name}-codes.parquet", a.jobs, split if name == external.NMREXP else None) if files else None
                        for name, files in ((external.NMREXP, a.nmrexp), (external.DFT8K, a.dft8k))), split=bool(split))
    part = root / (DATABASE + ".part")
    part.unlink(missing_ok=True)
    db = sqlite3.connect(part)
    db.execute("pragma journal_mode = off")
    db.execute("pragma synchronous = off")
    db.execute(SCHEMA)
    db.executemany(f"insert into {CUMULATIVE} values ({', '.join('?' * len(COLUMNS))})", rows(corpus, sources, root))
    db.execute("create table about (key text primary key, value text)")
    counts = db.execute(f"select count(*), sum(measured_compounds > 0), sum(coconut_compounds > 0), "
                        f"sum(measured_compounds > 0 and coconut_compounds > 0) from {CUMULATIVE}").fetchone()
    with_multiplets = db.execute(f"select count(*) from {CUMULATIVE} where multiplet_compounds > 0").fetchone()[0]
    found = {"coverage": coverage(db), "sources": contents(corpus, sources), "example": page.example(db)}
    if split:
        found["multiplets"] = {"codes": with_multiplets, "example": page.example_multiplets(db),
                               "test": multiplets.judge(connected(root), f"read_parquet('{sources.nmrexp}')", CUT, SPHERES)}
    errors, within, weights = compare(corpus, sources, root)
    ranges.write(db, within)
    if weights.weights:
        weights.write(db)
    summary = {"rows": counts[0], "measured": counts[1], "coconut": counts[2], "in_both": counts[3], **found, "prediction": errors,
               "coconut_source": coconut.URL, "nmrexp_and_dft8k_source": external.SOURCE if a.nmrexp or a.dft8k else "", "measured_enough": MEASURED_ENOUGH}
    db.executemany("insert into about values (?, ?)", [(k, json.dumps(v)) for k, v in summary.items()])
    db.commit()
    db.close()
    part.replace(root / DATABASE)
    (root / "cumulative.json").write_text(json.dumps(summary, indent=1))
    print("{} codes: {} with measured shifts, {} with COCONUT shifts, {} with both".format(*counts) + (f", {with_multiplets} with multiplets" if split else ""))
    for r in summary["prediction"]:
        print(f"{r['tested_on']:52}{r['nucleus']:5}{r['table']:22}{r['predicted']:7.1%} predicted, mean error {r['mean_error']:.2f}, median {r['median_error']:.2f} ppm"
              + (f", {r['inside_range']:.0%} inside the range" if r.get("inside_range") is not None else ""))
    built = root / "summary.json"  # of hose build
    described = built.is_file() and errors
    if described:
        (root / page.PAGE).write_text(page.write(json.loads(built.read_text()), summary), encoding="utf-8")
    if a.upload:
        s3 = s3 or connect()
        packed = root / (DATABASE + ".gz")
        with open(root / DATABASE, "rb") as source, gzip.open(packed, "wb", 5) as target:
            shutil.copyfileobj(source, target, 1 << 20)
        s3.upload_file(os.fspath(packed), a.bucket, f"hose/{DATABASE}.gz")
        for path in filter(None, (root / "cumulative.json", sources.coconut, sources.nmrexp, sources.dft8k)):
            s3.upload_file(os.fspath(path), a.bucket, f"hose/{path.name}")
        if described:
            s3.upload_file(os.fspath(root / page.PAGE), a.bucket, f"hose/{page.PAGE}")
        print(f"uploaded to {a.bucket}/hose/", flush=True)
    return 0
