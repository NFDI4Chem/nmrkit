"""3D structures for training, made the way CSP5 makes them, in arrays that a graphics card can be fed from.

A folder of numbered parts, so that many processes or cluster jobs can share the work and a stopped one goes on.
"""

from __future__ import annotations

import os
import time
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist

PART = 2000  # structures
KEPT = 5  # conformers of lowest energy, if more than one is made
WARMTH = 0.593  # kcal/mol; RT at 25 °C
CLOSEST = 0.9  # Å; RDKit puts atoms of some iodine compounds on top of each other, and CSP5 then gives no numbers


def shape(smiles: str, conformers: int = 1) -> tuple[np.ndarray, ...] | None:
    """Elements, positions in Å, and the atom that carries each hydrogen (-1 for others).

    With more than one conformer: positions of the KEPT lowest ones (atoms, conformers, 3), and their shares by the energy of the force field.
    """
    from rdkit import RDLogger

    from app.modules.hose.csp5 import _with_geometry

    RDLogger.DisableLog("rdApp.*")
    try:
        found = [{"mol": _with_geometry(smiles)}] if conformers == 1 else _with_geometry(smiles, conformers)
    except Exception:  # RDKit and CSP5 raise many kinds; one bad structure must not stop the others
        return None
    mol = found[0]["mol"]
    parents = [a.GetNeighbors()[0].GetIdx() if a.GetAtomicNum() == 1 and a.GetNeighbors() else -1 for a in mol.GetAtoms()]
    elements, parents = np.array([a.GetAtomicNum() for a in mol.GetAtoms()], np.uint8), np.array(parents, np.int16)
    places = [f["mol"].GetConformer().GetPositions().astype(np.float32) for f in found]
    if conformers == 1:
        return elements, places[0], parents
    energies = np.array([f["energy"] if f["energy"] is not None else 0.0 for f in found])
    usable = [n for n in np.argsort(energies, kind="stable") if pdist(places[n]).min(initial=np.inf) >= CLOSEST][:KEPT]
    if not usable:
        return None
    shares = np.zeros(KEPT, np.float32)
    shares[:len(usable)] = np.exp((energies[usable[0]] - energies[usable]) / WARMTH)
    usable += usable[:1] * (KEPT - len(usable))
    return elements, np.stack([places[n] for n in usable], 1), parents, shares / shares.sum()


def packed(smiles: list[str], shapes: list) -> dict[str, np.ndarray]:
    """The structures that could be made, one after the other."""
    kept = [(s, x) for s, x in zip(smiles, shapes) if x]
    sizes = [len(x[0]) for _, x in kept]
    return dict(smiles=np.array([s for s, _ in kept], dtype=str), ends=np.cumsum(sizes, dtype=np.int64),
                elements=np.concatenate([x[0] for _, x in kept]), positions=np.concatenate([x[1] for _, x in kept]),
                parents=np.concatenate([x[2] for _, x in kept]), **({"shares": np.stack([x[3] for _, x in kept])} if kept and len(kept[0][1]) > 3 else {}))


def save(file: Path, smiles: list[str], shapes: list) -> None:
    unfinished = file.with_suffix(".unfinished.npz")
    np.savez(unfinished, **packed(smiles, shapes))
    os.replace(unfinished, file)


def fill(structures: Iterable[str], folder: Path, jobs: int, part: int = 0, parts: int = 1, seconds: float = float("inf"), conformers: int = 1) -> bool:
    """Make what is missing, at most for `seconds`. True once all is there. `part` of `parts` is what this job is to make."""
    folder.mkdir(parents=True, exist_ok=True)
    wanted = sorted(set(structures))
    np.random.default_rng(7).shuffle(wanted)
    files = {folder / f"{n:05d}.npz": wanted[n * PART:(n + 1) * PART] for n in range(-(-len(wanted) // PART)) if n % parts == part}
    todo = {f: many for f, many in files.items() if not f.exists()}
    started = time.monotonic()
    with ProcessPoolExecutor(jobs, mp_context=get_context("spawn")) as pool:
        for n, (file, many) in enumerate(todo.items(), 1):
            save(file, many, list(pool.map(partial(shape, conformers=conformers), many, chunksize=16)))
            print(f"3D structures: part {n} of {len(todo)}, {time.monotonic() - started:.0f} s", flush=True)
            if time.monotonic() - started > seconds:
                return n == len(todo)
    return True


class Shapes:
    def __init__(self, source: Path | dict) -> None:
        """From a folder, or from what `packed` gives."""
        parts = [source] if isinstance(source, dict) else [np.load(f) for f in sorted(source.glob("[0-9]*.npz")) if "unfinished" not in f.name]
        self.elements, self.positions, self.parents = (np.concatenate([p[k] for p in parts]) for k in ("elements", "positions", "parents"))
        self.shares = np.concatenate([p["shares"] if "shares" in p else np.ones((len(p["ends"]), 1), np.float32) for p in parts])
        if self.positions.ndim == 2:
            self.positions = self.positions[:, None]
        sizes = np.concatenate([np.diff(p["ends"], prepend=0) for p in parts])
        self.ends = np.cumsum(sizes)
        self.place = {s: n for n, s in enumerate(np.concatenate([p["smiles"] for p in parts]).tolist()) if self.sound(n)}
        if len(self.place) < len(sizes):
            print(f"3D structures: {len(sizes) - len(self.place)} of {len(sizes)} left out, two atoms closer than {CLOSEST} Å", flush=True)

    def sound(self, n: int) -> bool:
        first, last = self.range(n)
        return pdist(self.positions[first:last, 0]).min(initial=np.inf) >= CLOSEST

    def range(self, n: int) -> tuple[int, int]:
        return (int(self.ends[n - 1]) if n else 0), int(self.ends[n])
