"""The shifts that neural networks expect for a structure, averaged over its conformers.

CSP5 gives the 13C shifts. For 1H our own network is used if its file is there: CSP5 trained further on our spectra and on the
lists of NMRexp that its authors left out (shiftmodel/). On 8,400 compounds of papers newer than all training data, averaging
lowered the mean error by 3% for both nuclei, and our network by another 2% for 1H. For 13C it gained too little to replace CSP5.

Ten 3D structures are made; the five lowest in energy count by their Boltzmann shares at 25 °C.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from app.modules.hose.csp5 import solvent_name
from app.modules.hose.table import NUCLEI

CONFORMERS = 10
CSP5, OWN = "CSP5", "our own"


def own_file(nucleus: str) -> Path | None:
    """SHIFT_MODEL_1H, or shift-model-1H.pt in the cache of nmrkit."""
    cache = Path(os.environ.get("NMRKIT_CACHE") or Path.home() / ".cache" / "nmrkit")
    file = Path(os.environ.get(f"SHIFT_MODEL_{nucleus}") or cache / f"shift-model-{nucleus}.pt")
    return file if nucleus == "1H" and file.is_file() else None


def networks() -> dict[str, str]:
    return {nucleus: OWN if own_file(nucleus) else CSP5 for nucleus in NUCLEI}


@lru_cache(maxsize=4)
def _model(nucleus: str, file: Path | None, changed: float):
    from app.modules.hose.shiftmodel.training import Plan, load, network

    if file:
        return load(file, "cpu")
    plan = Plan(nucleus, "csp5", 0, 0, 0.0)
    return network(plan), plan


def expected(smiles: str, solvent: str = "") -> dict[str, dict[int, float]]:
    """By nucleus and atom, for 1H the atom that carries the hydrogens. `smiles` as `number` gives it. Empty if there is no 3D structure."""
    import numpy as np
    import pandas as pd
    import torch

    from app.modules.hose.shiftmodel.entries import VOCABULARY, signals, structures
    from app.modules.hose.shiftmodel.geometry import Shapes, packed, shape
    from app.modules.hose.shiftmodel.training import Data, average_over_conformers

    torch.set_num_threads(1)
    structure, made = structures([smiles]).get(smiles), shape(smiles, CONFORMERS)
    if not structure or not made:
        return {}
    shapes, found = Shapes(packed([smiles], [made])), {}
    for nucleus in NUCLEI:
        groups = signals(structure, nucleus)
        if not groups or smiles not in shapes.place:
            continue
        table = pd.DataFrame([{"nucleus": nucleus, "smiles": smiles, "skeleton": "", "origin": "", "solvent": VOCABULARY.index(solvent_name(solvent)),
                               "assigned": False, "shifts": [], "atoms": groups}])
        file = own_file(nucleus)
        model, plan = _model(nucleus, file, file.stat().st_mtime if file else 0.0)
        for shifts in average_over_conformers(model, Data(table, shapes, nucleus), np.arange(1), plan, "cpu").values():
            found[nucleus] = {atom: float(shift) for group, shift in zip(groups, shifts) for atom in group}
    return found
