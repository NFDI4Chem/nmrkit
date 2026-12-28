"""Assigned shifts that others published as data to train on, as further origins of the cumulative lookup table.

  nmrexp  peak lists read from the text of papers (measured); a program matched them with the atoms by what CSP5 expects
  dft8k   1H shifts calculated with DFT for molecules of nmrshiftdb2, never measured

Both come from the data of CSP5 (doi 10.5281/zenodo.23668018, MIT; NMRexp itself is CC BY 4.0). Its third set, Exp22K, is
nmrshiftdb2 and so in the measured table already. The files have one row per signal, with the atom numbers of
structures.number: entry, smiles, skeleton, atom, nucleus, shift. Only 2D codes are made, as for COCONUT.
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

NMREXP, DFT8K = "nmrexp", "dft8k"
COLUMNS = {"entry", "smiles", "skeleton", "atom", "nucleus", "shift"}
BATCH = 500  # molecules


def _many(batch: list[tuple]) -> list[tuple[str, str, str, float]]:
    found = []
    for skeleton, smiles, atoms, nuclei, shifts in batch:
        try:
            made = codes.flat_codes(smiles, sorted(set(atoms)))
        except Exception:  # Java exceptions cannot travel between processes; a few structures have no codes
            continue
        found += [(skeleton, made[atom], nucleus, round(ppm, 3)) for atom, nucleus, ppm in zip(atoms, nuclei, shifts)]
    return found


def read(source: Path, target: Path, jobs: int) -> Path:
    """Write skeleton, 2D code with six spheres, nucleus and shift of every signal to a Parquet file, kept while the source stays the same."""
    import duckdb

    if target.exists() and target.stat().st_mtime >= source.stat().st_mtime:
        return target
    db = duckdb.connect()
    there = {row[0] for row in db.execute("describe select * from read_parquet(?)", [os.fspath(source)]).fetchall()}
    if missing := COLUMNS - there:
        raise UsageError(f"{source} has no column {', '.join(sorted(missing))}")
    rows = db.execute("select any_value(skeleton), any_value(smiles), list(atom), list(nucleus), list(shift) from read_parquet(?) "
                      "where nucleus in ('13C', '1H') group by entry", [os.fspath(source)])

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
        columns = {{'skeleton': 'varchar', 'code': 'varchar', 'nucleus': 'varchar', 'shift': 'float'}})) to '{part}' (format parquet, compression zstd)""")
    text.unlink()
    part.replace(target)
    return target
