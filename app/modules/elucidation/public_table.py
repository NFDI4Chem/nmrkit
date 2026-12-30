"""The shift table for a public server: as `hose cumulative` makes it, without the shifts of listed compounds.

    python -m app.modules.elucidation.public_table WORK --without compounds.txt --out public.sqlt

WORK is the folder of `hose cumulative` with corpus.sqlt, cumulative.sqlt and the files *-codes.parquet. The list has one
compound id per line. Our own shifts of these compounds are left out, also when another compound has the same constitution.
What nmrshiftdb2, NMRexp and COCONUT say stays. Only 13C, which is all that the connector predicts.
"""

from __future__ import annotations

import argparse
import itertools
import shutil
import sqlite3
import statistics
import tempfile
from pathlib import Path

from app.modules.dataset.common import UsageError
from app.modules.hose import cumulative, ranges, table
from app.modules.hose.codes import SPHERES, cut

REFERENCE = "nmrshiftdb2"


def filtered(corpus: Path, without: set[str], out: Path) -> tuple[int, int]:
    """The parts of corpus.sqlt that `cumulative.rows` reads, without the listed compounds; how many shifts stay and go."""
    with sqlite3.connect(f"file:{corpus}?mode=ro", uri=True) as db:
        unknown = without - {row[0] for row in db.execute("select compound_id from compounds")}
        if unknown:
            raise UsageError(f"{len(unknown)} of the {len(without)} compounds are not in {corpus.name}, such as {min(unknown)}")
        every = db.execute("select origin, compound_id, skeleton, code_3d, code_2d, nucleus, shift from shifts where nucleus = '13C' and flag = ''").fetchall()
    kept = [s for s in every if s[0] == REFERENCE or s[1] not in without]
    with sqlite3.connect(out) as db:
        db.execute(table.SCHEMA)
        db.execute("create table shifts (nucleus text, skeleton text, code_2d text, shift real, flag text)")
        db.executemany("insert into shifts values (?, ?, ?, ?, '')", ((s[5], s[2], s[4], s[6]) for s in kept))
        for basis, chosen in (("all", lambda o: True), (REFERENCE, lambda o: o == REFERENCE), ("dataset", lambda o: o != REFERENCE)):
            content = table.of((s[0], s[2], (s[3], s[4]), s[5], s[6]) for s in kept if chosen(s[0]))
            db.executemany(f"insert into lookup values ({', '.join('?' * len(table.COLUMNS))})", content.rows(basis))
    return len(kept), len(every) - len(kept)


def left_over(corpus: Path, without: set[str], made: Path) -> tuple[int, int]:
    """Counted apart from the building: the codes of the shifts left out, and for how many of them our compounds or their middle shift differ from what the others give."""
    with sqlite3.connect(f"file:{corpus}?mode=ro", uri=True) as db:
        every = db.execute("select compound_id, skeleton, code_3d, code_2d, shift from shifts where nucleus = '13C' and flag = '' and origin <> ?", (REFERENCE,)).fetchall()
    theirs = {(kind, n, cut(code, n)) for c, _, solid, flat, _ in every if c in without for kind, code in (("3D", solid), ("2D", flat)) for n in range(1, SPHERES + 1)}
    others: dict[tuple, dict] = {key: {} for key in theirs}
    for c, skeleton, solid, flat, shift in every:
        if c not in without:
            for kind, code in (("3D", solid), ("2D", flat)):
                for n in range(1, SPHERES + 1):
                    if (key := (kind, n, cut(code, n))) in others:
                        others[key].setdefault(skeleton, []).append(shift)
    wrong = 0
    with sqlite3.connect(f"file:{made}?mode=ro", uri=True) as db:
        for key, skeletons in others.items():
            found = db.execute(f"select dataset_compounds, dataset_shift from {cumulative.CUMULATIVE} where nucleus = '13C' and kind = ? and spheres = ? and code = ?", key).fetchone()
            middle = statistics.median(map(statistics.median, skeletons.values())) if skeletons else 0
            wrong += (found[0] if found else 0) != len(skeletons) or abs(((found[1] if found else 0) or 0) - middle) > 0.002
    return len(theirs), wrong


def build(work: Path, without: set[str], out: Path) -> dict:
    corpus = work / "corpus.sqlt"
    parts = {name: work / f"{name}-codes.parquet" for name in ("coconut", "nmrexp", "dft8k")}
    for file in (corpus, work / cumulative.DATABASE, parts["coconut"]):
        if not file.is_file():
            raise UsageError(f"{file} is missing")
    sources = cumulative.Sources(parts["coconut"], *(p if p.is_file() else None for p in (parts["nmrexp"], parts["dft8k"])))
    folder = Path(tempfile.mkdtemp(prefix="public-", dir=work))
    part = out.with_name(out.name + ".part")
    part.unlink(missing_ok=True)
    try:
        kept, gone = filtered(corpus, without, folder / "corpus.sqlt")
        with sqlite3.connect(part) as db:
            db.execute("pragma journal_mode = off")
            db.execute("pragma synchronous = off")
            db.execute(cumulative.SCHEMA)
            rows = itertools.takewhile(lambda row: row[0] == "13C", cumulative.rows(folder / "corpus.sqlt", sources, folder))
            db.executemany(f"insert into {cumulative.CUMULATIVE} values ({', '.join('?' * len(cumulative.COLUMNS))})", rows)
            with sqlite3.connect(f"file:{work / cumulative.DATABASE}?mode=ro", uri=True) as whole:
                ranges.write(db, ranges.read(whole))
            db.execute("create table about (key text primary key, value text)")
            db.execute("insert into about values ('public', ?)", (f"without {len(without)} compounds",))
        codes, wrong = left_over(corpus, without, part)
        if wrong:
            raise RuntimeError(f"{wrong} of {codes} codes still count the compounds that should be left out")
        part.replace(out)
    finally:
        shutil.rmtree(folder, ignore_errors=True)
        part.unlink(missing_ok=True)
    return {"compounds_left_out": len(without), "shifts_left_out": gone, "own_and_nmrshiftdb2_shifts": kept, "codes_checked": codes}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("work", type=Path)
    parser.add_argument("--without", type=Path, required=True, help="text file with one compound id per line")
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    try:
        print(build(a.work, set(a.without.read_text().split()), a.out))
    except UsageError as e:
        parser.error(str(e))


if __name__ == "__main__":
    main()
