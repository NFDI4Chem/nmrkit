"""Predicted 13C shifts of the natural products in COCONUT, as a further source of the cumulative lookup table.

The shifts (Steinbeck, doi 10.5281/zenodo.24872451, CC BY 4.0) were predicted with shiftpred, a neural network
trained on the measured spectra of nmrshiftdb2 and NMRexp. They are never mixed with measured values.

Only 2D codes are made: 3D codes of a million compounds take days, and the shifts of stereoisomers in this source
were not evaluated.
"""

from __future__ import annotations

import multiprocessing
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import median

from rdkit import Chem

from app.modules.hose import codes
from app.modules.hose.structures import number
from app.modules.quickcheck.predictor import programs
from app.modules.quickcheck.structure import amides

URL = "https://zenodo.org/api/records/24927199/files/coconut-2026-12-shiftpred-1.2.0.parquet/content"
SHA256 = "003f497261d01ff29c929df2e24ff230774725cb856d2b40fe208ae1b3929ba3"
BATCH = 500  # compounds


def coconut_file() -> Path:
    import pystow

    return pystow.ensure("nmrkit", "coconut", url=URL, name="coconut-2026-12-shiftpred-1.2.0.parquet",
                         download_kwargs={"hexdigests": {"sha256": SHA256}})


def signals(smiles: str, shifts: list[tuple[int, float]]) -> list[tuple[str, float]]:
    """(2D code, shift) for each group of equivalent carbons. `shifts` has atom numbers of the SMILES, from 0.

    Nothing if the structure is written as an imidic acid: the shifts were predicted for that, not for the amide.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or Chem.MolToSmiles(amides(mol)) != Chem.MolToSmiles(mol):
        return []
    numbered = number(mol)
    if not numbered:
        return []
    structure, atoms = numbered
    groups = defaultdict(list)
    for atom, ppm in shifts:
        if atom in atoms:
            groups[structure.groups[atoms[atom]]].append(ppm)
    chosen = {structure.groups.index(g): median(values) for g, values in groups.items()}
    made = codes.flat_codes(structure.smiles, list(chosen))
    return [(made[atom], round(ppm, 2)) for atom, ppm in chosen.items()]


def _many(batch: list[tuple[str, str, list[int], list[float]]]) -> list[tuple[str, str, float]]:
    found = []
    for skeleton, smiles, atoms, shifts in batch:
        try:
            found += [(skeleton, code, ppm) for code, ppm in signals(smiles, [(a - 1, p) for a, p in zip(atoms, shifts)])]
        except Exception:  # Java exceptions cannot travel between processes; a few structures have no codes
            continue
    return found


def read(source: Path, target: Path, jobs: int) -> Path:
    """Write skeleton, 2D code with six spheres and shift of every signal to a Parquet file. Kept for the next build."""
    if target.exists():
        return target
    import duckdb

    db = duckdb.connect()
    db.execute("set preserve_insertion_order = false")
    rows = db.execute("select left(any_value(inchikey), 14), any_value(smiles), list(atom_index), list(shift) from read_parquet(?) "
                      "where status <> 'unknown environment' group by coconut_id", [os.fspath(source)])

    def batches():
        while batch := rows.fetchmany(BATCH):
            yield batch

    files = [os.fspath(p) for p in programs("13C")]
    text, part, done = Path(f"{target}.tsv"), Path(f"{target}.part"), 0
    with ProcessPoolExecutor(max(1, jobs), mp_context=multiprocessing.get_context("spawn"),
                             initializer=codes._start, initargs=(files,)) as pool, open(text, "w") as out:
        waiting, coming = [], batches()
        while True:
            while len(waiting) < 4 * jobs and (batch := next(coming, None)):
                waiting.append(pool.submit(_many, batch))
            if not waiting:
                break
            out.writelines(f"{skeleton}\t{code}\t{ppm}\n" for skeleton, code, ppm in waiting.pop(0).result())
            done += BATCH
            if done % 100_000 == 0:
                print(f"  {done} COCONUT entries", flush=True)
    db.execute(f"""copy (from read_csv('{text}', delim = '\t', header = false, quote = '', escape = '',
                   columns = {{'skeleton': 'varchar', 'code': 'varchar', 'shift': 'float'}}))
                   to '{part}' (format parquet, compression zstd)""")
    text.unlink()
    part.replace(target)
    return target
