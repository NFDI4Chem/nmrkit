"""Shifts that the neural network CSP5 expects for a structure, to match measured peaks with atoms.

CSP5 (Rowlands, Lewis, Howe and Goodman, Digital Discovery 2026, doi 10.1039/D6DD00524A, MIT licence) learned 13C and
1H shifts from assigned spectra and from peak lists in papers. It works on a 3D structure, so unlike the lookup table it
also has an opinion on surroundings that nobody measured, and it says how sure it is. It runs on this computer.

Its shifts are expectations, not data: they never enter the lookup table or the dataset.
"""

from __future__ import annotations

import json
import os
import sqlite3
from collections.abc import Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from multiprocessing import get_context
from pathlib import Path
from statistics import mean
from typing import NamedTuple

from app.modules.hose.solvents import standard
from app.modules.hose.table import NUCLEI

MODELS = {"13C": "CSP5q-13C", "1H": "CSP5q-1H"}  # those that give an uncertainty
MAX_ATOMS = 100  # heavy atoms; larger ones take long and are seldom right
CHUNK = 16
SMALL_CHUNK = 4  # fits the processor's cache better
KEEP_MEMORY = {"MALLOC_MMAP_THRESHOLD_": "4000000000", "MALLOC_TRIM_THRESHOLD_": "8000000000", "MALLOC_TOP_PAD_": "200000000"}
SECONDS = 20  # for the 3D structure of one compound
SOLVENTS = {  # as nmr-cli and the review write them, to the names CSP5 knows
    "cdcl3": "cdcl3", "chloroform": "cdcl3", "dmso": "dmso-d6", "dmso-d6": "dmso-d6", "dmso-d6, c2d6so": "dmso-d6", "meod": "cd3od",
    "cd3od": "cd3od", "methanol": "cd3od", "acetone": "acetone-d6", "acetone-d6": "acetone-d6", "(cd3)2co": "acetone-d6",
    "d2o": "d2o", "h2o+d2o": "d2o", "h2o": "d2o", "cd2cl2": "cd2cl2", "c6d6": "c6d6", "cd3cn": "cd3cn", "thf": "thf-d8",
    "thf-d8": "thf-d8", "thf-d8, c4d4o": "thf-d8", "tol": "toluene-d8", "toluene-d8": "toluene-d8", "dmf": "dmf-d7", "dmf-d7": "dmf-d7"}
UNKNOWN = "unknown"


class Expected(NamedTuple):
    shift: float
    spread: float  # standard deviation that the network expects
    split: float = 0.0  # ppm between the hydrogens of one carbon


def solvent_name(solvent: str) -> str:
    return SOLVENTS.get(standard(solvent).lower(), UNKNOWN)


def _with_geometry(smiles: str, conformers: int = 1):
    """The molecule with one conformer; with more than one, CSP5's records of them (`mol`, `energy`)."""
    from csp5._runtime import cascade_core
    from rdkit import Chem

    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    found = cascade_core.embed_mol_conformers_canonical(mol, max_embed_tries=6, num_conformers=conformers, prune_rms_thresh=0.0,
                                                        ff_max_iters=200, time_budget_s=SECONDS)
    return found[0]["mol"] if conformers == 1 else found


def _signals(frame, mols: dict, nucleus: str) -> Iterator[tuple[str, int, float, float]]:
    """(SMILES, atom, shift, spread); a hydrogen has the number of the atom that carries it."""
    if "shift_std_ppm" not in frame:  # none of them has such atoms
        return
    for smiles, atom, shift, spread in frame[["smiles", "atom_index", "shift_ppm", "shift_std_ppm"]].itertuples(index=False):
        if nucleus == "1H":
            carriers = mols[smiles].GetAtomWithIdx(int(atom)).GetNeighbors()
            if not carriers:
                continue
            atom = carriers[0].GetIdx()
        yield smiles, int(atom), round(float(shift), 3), round(float(spread), 3)


def _predict(batch: list[tuple[str, list[str]]]) -> list[tuple[str, str, str]]:
    """(SMILES, solvent, JSON) for some structures, each in the solvents it was measured in."""
    import csp5
    import torch
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    torch.set_num_threads(1)  # the processes share the cores already
    mols, results = {}, {}
    for smiles, solvents in batch:
        try:
            mols[smiles] = _with_geometry(smiles)
            results.update({(smiles, solvent): {n: {} for n in NUCLEI} for solvent in solvents})
        except Exception as e:  # RDKit and CSP5 raise many kinds; one bad structure must not stop the others
            results.update({(smiles, solvent): {"error": f"{type(e).__name__}: {str(e)[:100]}"} for solvent in solvents})
    for solvent in sorted({s for _, solvents in batch for s in solvents}):
        chosen = [smiles for smiles, solvents in batch if solvent in solvents and smiles in mols]
        for nucleus in NUCLEI if chosen else ():
            frame = csp5.predict_mols([mols[s] for s in chosen], smiles=chosen, nucleus=nucleus, model_name=MODELS[nucleus],
                                      solvent=solvent, batch_size=SMALL_CHUNK).predictions
            for smiles, atom, shift, spread in _signals(frame, mols, nucleus):
                results[smiles, solvent][nucleus].setdefault(atom, []).append([shift, spread])
    return [(smiles, solvent, json.dumps(found)) for (smiles, solvent), found in results.items()]


def expect(wanted: Iterable[tuple[str, str, str]]) -> dict[tuple[str, str, str], dict[int, Expected]]:
    """What CSP5 expects for (SMILES, solvent, nucleus), without keeping it. In this process."""
    import csp5
    import torch

    torch.set_num_threads(1)
    mols, found, groups = {}, {}, {}
    for smiles, solvent, nucleus in sorted(set(wanted)):
        groups.setdefault((solvent, nucleus), []).append(smiles)
        try:
            mols[smiles] = mols.get(smiles) or _with_geometry(smiles)
        except Exception:  # RDKit and CSP5 raise many kinds; one bad structure must not stop the others
            mols[smiles] = None
    for (solvent, nucleus), many in groups.items():
        chosen = [s for s in many if mols[s]]
        if not chosen:
            continue
        frame = csp5.predict_mols([mols[s] for s in chosen], smiles=chosen, nucleus=nucleus, model_name=MODELS[nucleus],
                                  solvent=solvent, batch_size=SMALL_CHUNK).predictions
        values: dict[str, dict] = {}
        for smiles, atom, shift, spread in _signals(frame, mols, nucleus):
            values.setdefault(smiles, {}).setdefault(atom, []).append([shift, spread])
        found.update({(smiles, solvent, nucleus): joined({nucleus: v})[nucleus] for smiles, v in values.items()})
    return found


@contextmanager
def fast_memory() -> Iterator[None]:
    """Processes started in here keep freed memory, which makes CSP5 about twice as fast on Linux."""
    before = {name: os.environ.get(name) for name in KEEP_MEMORY}
    os.environ.update(KEEP_MEMORY)
    try:
        yield
    finally:
        for name, value in before.items():
            os.environ.pop(name) if value is None else os.environ.update({name: value})


def joined(found: dict) -> dict[str, dict[int, Expected]]:
    """One expectation for each atom; for 1H for each atom that carries hydrogens."""
    return {nucleus: {int(atom): Expected(mean(v[0] for v in values), mean(v[1] for v in values),
                                          max(v[0] for v in values) - min(v[0] for v in values))
                      for atom, values in found.get(nucleus, {}).items()} for nucleus in NUCLEI}


class Predictions:
    """What CSP5 expects, by SMILES and solvent. Kept on disk, as 30,000 compounds take about an hour on 4 cores."""

    def __init__(self, path: Path) -> None:
        self.db = sqlite3.connect(path)
        self.db.execute("create table if not exists predictions (smiles text, solvent text, version text, found text, "
                        "primary key (smiles, solvent, version))")

    @staticmethod
    def version() -> str:
        from importlib.metadata import version

        return f"csp5 {version('csp5')}"

    def add(self, wanted: Iterable[tuple[str, str]], jobs: int) -> None:
        """Predict what is not there yet."""
        version = self.version()
        known = set(self.db.execute("select smiles, solvent from predictions where version = ?", (version,)))
        missing: dict[str, list[str]] = {}
        for smiles, solvent in sorted(set(wanted) - known):
            missing.setdefault(smiles, []).append(solvent)
        todo = sorted(missing.items(), key=lambda x: len(x[0]))  # structures of like size share a batch
        if not todo:
            return
        print(f"CSP5 shifts of {len(todo)} structures", flush=True)
        with fast_memory(), ProcessPoolExecutor(max(1, jobs), mp_context=get_context("spawn")) as pool:
            for n, rows in enumerate(pool.map(_predict, (todo[i:i + CHUNK] for i in range(0, len(todo), CHUNK))), 1):
                self.db.executemany("insert or replace into predictions values (?, ?, ?, ?)",
                                    [(smiles, solvent, version, found) for smiles, solvent, found in rows])
                self.db.commit()
                if n % 100 == 0:
                    print(f"  {n * CHUNK}", flush=True)

    def get(self, smiles: str, solvent: str) -> dict[str, dict[int, Expected]] | None:
        row = self.db.execute("select found from predictions where smiles = ? and solvent = ? and version = ?",
                              (smiles, solvent, self.version())).fetchone()
        found = json.loads(row[0]) if row else {"error": "not predicted"}
        return None if "error" in found else joined(found)
