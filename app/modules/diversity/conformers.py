"""3D structures of compounds: several conformers each, minimised with a force field.

RDKit's distance geometry (ETKDG version 3) proposes the conformers, and MMFF94 minimises each of them; UFF does it
for structures that MMFF94 has no parameters for. These are calculated shapes in vacuum, not measured ones: which conformer
is lowest is uncertain by 1 to 2 kcal/mol, more for flexible molecules and for those with many hydrogen bonds.

What the source leaves open is guessed once per compound and reported: a stereocentre or double bond without a
stated geometry gets the one of the first conformer. Planar chirality (paracyclophanes, metallocenes) is not
in a SMILES, so its hand is always a guess.
"""

from __future__ import annotations

import json
import multiprocessing
import sqlite3
import time
import traceback
from collections.abc import Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdDistGeom, rdForceFieldHelpers

RDLogger.DisableLog("rdApp.*")
VERSION = "1"  # raise it when this file gives other conformers
SEED = 7
CONFORMERS = ((40, 20), (70, 10), (100, 5))  # how many to try for up to so many heavy atoms; large ones take minutes each
STEPS = 2000  # of the minimiser
MAX_ATOMS = CONFORMERS[-1][0]
SECONDS = 10  # to propose one conformer
SAME_ENERGY, SAME_DISTANCE = 0.05, 0.1  # kcal/mol and Å: closer conformers are one
KEEP_WITHIN = 5.0  # kcal/mol above the lowest


def open_stereo(mol: Chem.Mol) -> int:
    """Stereocentres and double bonds whose geometry the structure leaves open."""
    return sum(s.specified == Chem.StereoSpecified.Unspecified for s in Chem.FindPotentialStereo(mol))


def _embed(mol: Chem.Mol, count: int) -> bool:
    settings = rdDistGeom.ETKDGv3()
    settings.randomSeed, settings.timeout, settings.pruneRmsThresh = SEED, SECONDS, 0.3
    settings.useSmallRingTorsions = True
    if rdDistGeom.EmbedMultipleConfs(mol, 1, settings):
        rdDistGeom.EmbedMultipleConfs(mol, count, settings)
    if not mol.GetNumConformers():
        # strained rings, as in cyclophanes, are not as flat as ETKDG expects; the force field decides alone there
        settings.useBasicKnowledge = settings.useExpTorsionAnglePrefs = False
        settings.useRandomCoords = settings.ignoreSmoothingFailures = True
        rdDistGeom.EmbedMultipleConfs(mol, count, settings)
    return mol.GetNumConformers() > 0


def conformers(smiles: str) -> dict:
    """{"mol": molecule with hydrogens and its conformers by energy, "energies", "field", "guessed", ...} or {"error": reason}."""
    started = time.monotonic()
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return {"error": "unreadable structure"}
    parts = Chem.GetMolFrags(mol)
    if len(parts) > 1:  # salts, solvates: the largest part, whose atoms keep their old numbers in "atoms"
        part = max(parts, key=len)
        mol = Chem.GetMolFrags(mol, asMols=True)[parts.index(part)]
    if mol.GetNumHeavyAtoms() > MAX_ATOMS:
        return {"error": f"more than {MAX_ATOMS} heavy atoms"}
    count = next(n for atoms, n in CONFORMERS if mol.GetNumHeavyAtoms() <= atoms)
    guessed = open_stereo(mol)
    mol = Chem.AddHs(mol)
    if guessed:  # settle on one isomer first, otherwise every conformer could be another one
        if not _embed(mol, 1):
            return {"error": "no conformer found"}
        Chem.AssignStereochemistryFrom3D(mol)
    if not _embed(mol, count):
        return {"error": "no conformer found"}
    proposed = mol
    mol = Chem.Mol(proposed)
    mol.RemoveAllConformers()
    for c in proposed.GetConformers():  # after a failed first attempt the ids do not start at 0, which the minimiser needs
        mol.AddConformer(Chem.Conformer(c), assignId=True)
    ids = range(mol.GetNumConformers())
    field = "MMFF94" if rdForceFieldHelpers.MMFFHasAllMoleculeParams(mol) else "UFF"
    if field == "MMFF94":
        results = rdForceFieldHelpers.MMFFOptimizeMoleculeConfs(mol, maxIters=STEPS)
    elif rdForceFieldHelpers.UFFHasAllMoleculeParams(mol):
        results = rdForceFieldHelpers.UFFOptimizeMoleculeConfs(mol, maxIters=STEPS)
    else:
        return {"error": "no force field parameters"}
    scored = sorted((energy, n, state) for n, (state, energy) in zip(ids, results) if state >= 0)
    if not scored:
        return {"error": "minimising failed"}
    lowest = scored[0][0]
    kept = [(e - lowest, n, state) for e, n, state in scored if e - lowest <= KEEP_WITHIN]
    ordered = Chem.Mol(mol)
    ordered.RemoveAllConformers()
    for _, n, _ in kept:
        ordered.AddConformer(Chem.Conformer(mol.GetConformer(n)), assignId=True)
    AllChem.AlignMolConformers(ordered)
    return {"mol": ordered, "energies": [round(e, 3) for e, _, _ in kept], "field": field, "guessed": guessed,
            "converged": kept[0][2] == 0, "tried": len(ids), "atoms": list(max(parts, key=len)), "seconds": round(time.monotonic() - started, 2)}


def distinct(found: dict) -> dict:
    """Without conformers that were found more than once. Mirror images count as the same, since their shifts are."""
    mol = found["mol"]
    heavy = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
    kept: list[tuple[float, np.ndarray]] = []
    ids = []
    for n, energy in enumerate(found["energies"]):
        places = mol.GetConformer(n).GetPositions()[heavy]
        shape = np.sort(np.linalg.norm(places[:, None] - places[None], axis=2), axis=None)
        if not any(energy - e < SAME_ENERGY and np.abs(shape - s).max() < SAME_DISTANCE for e, s in kept):
            kept.append((energy, shape))
            ids.append(n)
    if len(ids) == len(found["energies"]):
        return found
    new = Chem.Mol(mol)
    new.RemoveAllConformers()
    for n in ids:
        new.AddConformer(Chem.Conformer(mol.GetConformer(n)), assignId=True)
    return {**found, "mol": new, "energies": [found["energies"][n] for n in ids]}


def _one(job: tuple[str, str]) -> tuple[str, dict]:
    key, smiles = job
    Chem.SetDefaultPickleProperties(Chem.PropertyPickleOptions.NoProps)
    try:
        found = conformers(smiles)
    except (RuntimeError, ValueError) as e:
        line = traceback.extract_tb(e.__traceback__)[-1].line
        return key, {"error": f"{type(e).__name__}: {str(e)[:100]} ({line})"}
    if "mol" in found:
        found["mol"] = found["mol"].ToBinary()
    return key, found


class Store:
    """The conformers by SMILES, kept on disk, because making them takes most of the time."""

    def __init__(self, path: Path) -> None:
        self.db = sqlite3.connect(path)
        self.db.execute("create table if not exists conformers (smiles text, version text, mol blob, about text, primary key (smiles, version))")

    def fill(self, structures: Iterable[str], jobs: int) -> None:
        known = {s for s, in self.db.execute("select smiles from conformers where version = ?", (VERSION,))}
        missing = [s for s in dict.fromkeys(structures) if s not in known]
        started = time.monotonic()
        for n, (smiles, found) in enumerate(many([(s, s) for s in missing], jobs) if missing else [], 1):
            mol = found.pop("mol", None)
            self.db.execute("insert or replace into conformers values (?, ?, ?, ?)", (smiles, VERSION, mol, json.dumps(found)))
            if n % 50 == 0 or n == len(missing):
                self.db.commit()
                print(f"conformers of {n} of {len(missing)} structures, {time.monotonic() - started:.0f} s", flush=True)
        self.db.commit()

    def get(self, smiles: str) -> dict | None:
        """As `conformers` returns it."""
        row = self.db.execute("select mol, about from conformers where smiles = ? and version = ?", (smiles, VERSION)).fetchone()
        if not row:
            return None
        return distinct({**json.loads(row[1]), "mol": Chem.Mol(row[0])}) if row[0] else json.loads(row[1])


def many(structures: Iterable[tuple[str, str]], jobs: int) -> Iterator[tuple[str, dict]]:
    """(key, SMILES) to (key, result), in any order; molecules come as RDKit binaries. The smallest are done first."""
    todo = sorted(structures, key=lambda j: len(j[1]))
    with ProcessPoolExecutor(max(1, jobs), mp_context=multiprocessing.get_context("spawn")) as pool:
        yield from pool.map(_one, todo, chunksize=8)
