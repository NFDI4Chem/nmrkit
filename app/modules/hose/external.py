"""Assigned shifts that others published as data to train on, as further origins of the cumulative lookup table.

  nmrexp  peak lists read from the text of papers (measured); a program matched them with the atoms by what CSP5 expects
  dft8k   1H shifts calculated with DFT for molecules of nmrshiftdb2, never measured

Both come from the data of CSP5 (doi 10.5281/zenodo.23668018, MIT; NMRexp itself is CC BY 4.0). Its third set, Exp22K, is
nmrshiftdb2 and so in the measured table already. The files have one row per signal, with the atom numbers of
structures.number: entry, smiles, skeleton, atom, nucleus, shift, and margin (how clearly a match beats the others). Only 2D codes are made, as for COCONUT.
"""

from __future__ import annotations

import multiprocessing
import os
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from app.modules.dataset.common import UsageError
from app.modules.hose import codes
from app.modules.quickcheck.predictor import programs

SOURCE = "https://doi.org/10.5281/zenodo.23668018"
NMREXP, DFT8K = "nmrexp", "dft8k"
COLUMNS = {"entry", "smiles", "skeleton", "atom", "nucleus", "shift", "margin"}
BATCH = 500  # molecules


def _many(batch: list[tuple]) -> list[tuple[str, str, str, float, float, str]]:
    found = []
    for skeleton, smiles, atoms, nuclei, shifts, margins, splittings in batch:
        try:
            made = codes.flat_codes(smiles, sorted(set(atoms)))
        except Exception:  # Java exceptions cannot travel between processes; a few structures have no codes
            continue
        found += [(skeleton, made[atom], nucleus, round(ppm, 3), round(margin, 2), splitting)
                  for atom, nucleus, ppm, margin, splitting in zip(atoms, nuclei, shifts, margins, splittings)]
    return found


def has_multiplets(codes: Path) -> bool:
    """Whether a file of read() was made with multiplets."""
    import duckdb

    read = f"read_parquet('{codes}')"
    there = {row[0] for row in duckdb.execute(f"describe select * from {read}").fetchall()}
    return "multiplet" in there and bool(duckdb.execute(f"select exists(select 1 from {read} where multiplet <> '')").fetchall()[0][0])


def read(sources: list[Path], target: Path, jobs: int, multiplets: Path | None = None) -> Path:
    """Write skeleton, 2D code with six spheres, nucleus, shift, margin and multiplet of every signal to a Parquet file, kept while the sources stay the same.

    `multiplets` is the file of multiplets.read; without it the column is empty.
    """
    import duckdb

    if target.exists() and target.stat().st_mtime >= max(s.stat().st_mtime for s in [*sources, *([multiplets] if multiplets else [])]) \
            and bool(multiplets) == has_multiplets(target):
        return target
    db, names = duckdb.connect(), [os.fspath(s) for s in sources]
    there = {row[0] for row in db.execute("describe select * from read_parquet(?)", [names]).fetchall()}
    if missing := COLUMNS - there:
        raise UsageError(f"{names[0]} has no column {', '.join(sorted(missing))}")
    given = f"read_parquet('{multiplets}')" if multiplets else "(select '' as entry, 0 as atom, '' as multiplet limit 0)"
    rows = db.execute(f"""select any_value(skeleton), any_value(smiles), list(s.atom), list(nucleus), list(shift), list(coalesce(margin, 0)), list(coalesce(multiplet, ''))
        from read_parquet(?) s left join {given} m on s.entry = m.entry and s.atom = m.atom and nucleus = '1H'
        where nucleus in ('13C', '1H') group by s.entry""", [names])

    def batches() -> Iterator[list[tuple]]:
        while batch := rows.fetchmany(BATCH):
            yield batch

    files = [os.fspath(p) for p in programs("13C")]
    text, part = Path(f"{target}.tsv"), Path(f"{target}.part")
    with ProcessPoolExecutor(max(1, jobs), mp_context=multiprocessing.get_context("spawn"),
                             initializer=codes._start, initargs=(files,)) as pool, open(text, "w") as out:
        waiting, coming = [], batches()
        while True:
            while len(waiting) < 4 * jobs and (batch := next(coming, None)):
                waiting.append(pool.submit(_many, batch))
            if not waiting:
                break
            out.writelines("\t".join(map(str, row)) + "\n" for row in waiting.pop(0).result())
    duckdb.connect().execute(f"""copy (from read_csv('{text}', delim = '\t', header = false, quote = '', escape = '',
        columns = {{'skeleton': 'varchar', 'code': 'varchar', 'nucleus': 'varchar', 'shift': 'float', 'margin': 'float', 'multiplet': 'varchar'}}, nullstr = '\\N')) to '{part}' (format parquet, compression zstd)""")
    text.unlink()
    part.replace(target)
    return target
