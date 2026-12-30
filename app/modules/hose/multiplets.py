"""How 1H signals are split, for the lookup table: the pattern (d, dd, t ...) and its J couplings.

The peak lists of NMRexp state both for most signals. `hose nmrexp` matched those lists with atoms by the shifts alone,
so the splitting has not decided which atom a signal belongs to. It is stored as text, such as "dd 8.1 2.0":
the couplings from large to small, and the letters in the order of their couplings. Signals called "m" tell nothing and are left out.
"""

from __future__ import annotations

import ast
import json
import os
import re
import statistics
from pathlib import Path
from typing import NamedTuple

from app.modules.dataset.common import UsageError

COLUMNS = {"nmrexp_id", "NMR_type", "NMR_processed"}
NAMES = {"singlet": "s", "doublet": "d", "triplet": "t", "quartet": "q", "quintet": "quint", "quin": "quint", "pentet": "quint", "pent": "quint", "p": "quint",
         "sextet": "sext", "sex": "sext", "hex": "sext", "septet": "sept", "sep": "sept", "heptet": "sept", "hept": "sept", "hep": "sept", "h": "sept"}
PART = re.compile("|".join(sorted({*NAMES, *NAMES.values()}, key=len, reverse=True)))
VAGUE = re.compile(r"\b(?:broad|br|apparent|app|of)\b\.?|[^a-z]")
LONGEST = 5  # couplings of one signal
LARGEST = 400.0  # Hz; a larger one was misread, or is not between hydrogens
SAME = 0.0015  # ppm; the matched shift is the rounded middle of the signal
PATTERNS = 3  # kept for each code
LEAST_SPHERES = 2  # a code of one sphere does not show the neighbours' hydrogens
FOUND = 50_000  # lists read at a time
TESTED = 4000  # constitutions that judge the patterns


class Multiplet(NamedTuple):
    pattern: str
    share: float  # of the constitutions that have this pattern
    couplings: list[float]  # Hz
    compounds: int
    spheres: int


def letters(name: object) -> list[str]:
    """The parts of a pattern: dt gives d and t, br s gives s. Empty for m and for what cannot be read."""
    text = re.sub(r"^br?|(?<=let)s", "", VAGUE.sub("", str(name).lower()))  # brs, and doublet of doublets
    found = PART.findall(text)
    if not found or len(found) > LONGEST or "".join(found) != text:
        return []
    found = [NAMES.get(part, part) for part in found]
    return found if found == ["s"] or "s" not in found else []


def describe(name: object, couplings: object) -> str:
    """Pattern and couplings as one text. Couplings that do not go with the letters one by one are left out."""
    if not (parts := letters(name)):
        return ""
    try:
        values = [float(re.sub(r"(?i)\s*hz$", "", str(j).strip())) for j in couplings or ()]
    except (TypeError, ValueError):
        values = []
    if parts == ["s"] or len(values) != len(parts) or not all(0 < v < LARGEST for v in values):
        return "".join(parts)
    pairs = sorted(zip(values, parts), key=lambda pair: -pair[0])
    return " ".join(["".join(part for _, part in pairs), *(f"{value:g}" for value, _ in pairs)])


def signals(text: str) -> list[tuple[float, str]]:
    """Shift and splitting of the signals in NMRexp's NMR_processed column."""
    try:
        return [((float(x[3]) + float(x[4])) / 2, describe(x[0], x[1])) for x in ast.literal_eval(text)]
    except (ValueError, TypeError, IndexError, SyntaxError):
        return []


def of_atoms(text: str, shifts: list[tuple[int, float]]) -> list[tuple[int, str]]:
    """The splitting of each matched atom, unless two different signals of the list lie at its shift."""
    listed, found = signals(text), []
    for atom, shift in shifts:
        if len(there := {s for ppm, s in listed if abs(ppm - shift) <= SAME}) == 1 and (one := there.pop()):
            found.append((atom, one))
    return found


def read(lists: Path, shifts: list[Path], target: Path) -> Path:
    """Write entry, atom and splitting of every matched 1H signal to a Parquet file, kept while the sources stay the same."""
    import duckdb

    if target.exists() and target.stat().st_mtime >= max(p.stat().st_mtime for p in (lists, *shifts)):
        return target
    db, names = duckdb.connect(), [os.fspath(p) for p in shifts]
    there = {row[0] for row in db.execute("describe select * from read_parquet(?)", [os.fspath(lists)]).fetchall()}
    if missing := COLUMNS - there:
        raise UsageError(f"{lists} has no column {', '.join(sorted(missing))}")
    rows = db.execute("""select entry, any_value(NMR_processed), list(atom), list(shift) from read_parquet(?) join read_parquet(?) on nmrexp_id = entry
        where nucleus = '1H' and NMR_type = '1H NMR' group by entry""", [names, os.fspath(lists)])
    text, part = Path(f"{target}.tsv"), Path(f"{target}.part")
    with open(text, "w") as out:
        while batch := rows.fetchmany(FOUND):
            for entry, processed, atoms, values in batch:
                out.writelines(f"{entry}\t{atom}\t{one}\n" for atom, one in of_atoms(processed, list(zip(atoms, values))))
    duckdb.connect().execute(f"""copy (from read_csv('{text}', delim = '\t', header = false, quote = '', escape = '',
        columns = {{'entry': 'varchar', 'atom': 'bigint', 'multiplet': 'varchar'}})) to '{part}' (format parquet, compression zstd)""")
    text.unlink()
    part.replace(target)
    return target


def by_code(source: str, cut: str) -> str:
    """SQL: for each code the number of constitutions with a known pattern, and the commonest patterns as JSON.

    `source` is SQL for (skeleton, code, multiplet), `cut` shortens the code. The JSON lists [pattern, constitutions, median couplings ...].
    """
    couplings = ", ".join(f"median(j{n}) j{n}" for n in range(1, LONGEST + 1))
    parts = ", ".join(f"try_cast(split_part(multiplet, ' ', {n + 1}) as double) j{n}" for n in range(1, LONGEST + 1))
    values = " || ".join(f"coalesce(',' || round(j{n}, 1), '')" for n in range(1, LONGEST + 1))
    return f"""(with given as (select {cut} code, skeleton, split_part(multiplet, ' ', 1) pattern, {parts} from {source} where multiplet <> ''),
        each as (select code, skeleton, pattern, {couplings} from given group by all),
        counted as (select code, pattern, count(*) n, {couplings} from each group by all)
        select code, m.n, p.found from (select code, count(distinct skeleton) n from each group by code) m join
            (select code, '[' || string_agg('["' || pattern || '",' || n || {values} || ']', ',' order by n desc, pattern) || ']' found from
                (from counted qualify row_number() over (partition by code order by n desc, pattern) <= {PATTERNS}) group by code) p using (code))"""


def best(compounds: int | None, found: str | None, spheres: int) -> Multiplet | None:
    """The commonest pattern of a row of the table."""
    if not compounds or not found or spheres < LEAST_SPHERES:
        return None
    pattern, count, *couplings = json.loads(found)[0]
    return Multiplet(pattern, round(min(1.0, count / compounds), 2), couplings, compounds, spheres)


def judge(db, source: str, cut: str, spheres: int, tested: int = TESTED) -> dict:
    """How often the commonest pattern is right, and how far off its couplings are, for constitutions left out of the counts.

    `db` is a DuckDB connection, `cut` a template that shortens a code to a number of spheres. Compounds of the same paper stay in.
    """
    db.execute(f"create or replace table judged as select distinct skeleton from {source} where multiplet <> '' order by hash(skeleton), skeleton limit {tested}")
    db.execute(f"create or replace table asked as select row_number() over () id, code, multiplet from {source} where multiplet <> '' and skeleton in (from judged)")
    signals = dict(db.execute("select id, multiplet from asked").fetchall())
    given: dict[int, Multiplet] = {}
    for n in range(LEAST_SPHERES, spheres + 1):  # the longest is written last
        short = cut.format(n)
        db.execute(f"create or replace table short as select id, {short} code from asked")
        known = f"(select skeleton, code, multiplet from {source} where multiplet <> '' and skeleton not in (from judged) and {short} in (select code from short))"
        for one, count, found in db.execute(f"select id, n, found from short join {by_code(known, short)} using (code)").fetchall():
            given[one] = best(count, found, n)
    right, off = 0, []
    for one, found in given.items():
        pattern, *couplings = signals[one].split(" ")
        right += found.pattern == pattern
        if found.pattern == pattern and couplings and found.couplings:
            off += [abs(float(a) - b) for a, b in zip(couplings, found.couplings)]
    return {"signals": len(signals), "predicted": len(given), "right": right, "couplings": len(off),
            "median_error": round(statistics.median(off), 2) if off else None, "mean_error": round(statistics.mean(off), 2) if off else None}
