"""Compounds as points in a space of many dimensions: fingerprints, a flat map of them, and similarity between classes."""

from __future__ import annotations

import numpy as np
from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, rdDepictor, rdFingerprintGenerator, rdMolDescriptors
from rdkit.DataStructs import ConvertToNumpyArray

BITS = 2048
NEIGHBOURS = 15  # of the map
PART = 1000


def fingerprints(mols: list[Chem.Mol]) -> np.ndarray:
    """Morgan fingerprints of radius 2: which pieces of up to five atoms across a molecule contains."""
    make = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=BITS)
    rows = np.zeros((len(mols), BITS), np.uint8)
    for n, mol in enumerate(mols):
        ConvertToNumpyArray(make.GetFingerprint(mol), rows[n])
    return rows


def tanimoto(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = a.astype(np.float32), b.astype(np.float32)
    both = a @ b.T
    return both / np.maximum(a.sum(1)[:, None] + b.sum(1)[None] - both, 1)


def closest(a: np.ndarray, b: np.ndarray, a_names: list[str], b_names: list[str]) -> np.ndarray:
    """For each of `a` its similarity to the closest of `b` with another name (constitution)."""
    best = np.zeros(len(a), np.float32)
    numbers = np.unique([*a_names, *b_names], return_inverse=True)[1]
    ours, theirs = numbers[:len(a)], numbers[len(a):]
    for start in range(0, len(a), PART):
        values = tanimoto(a[start:start + PART], b)
        values[ours[start:start + PART, None] == theirs[None]] = 0
        best[start:start + PART] = values.max(1)
    return best


def between_classes(prints: np.ndarray, skeletons: list[str], classes: np.ndarray, count: int) -> np.ndarray:
    """Mean similarity of the compounds of one class (row) to their closest compound in another (column)."""
    best = np.full((len(prints), count), np.nan, np.float32)
    numbers = np.unique(skeletons, return_inverse=True)[1]
    members = [np.flatnonzero(classes == c) for c in range(count)]
    for start in range(0, len(prints), PART):
        values = tanimoto(prints[start:start + PART], prints)
        values[numbers[start:start + PART, None] == numbers[None]] = -1  # neither itself nor its stereoisomers
        for c, there in enumerate(members):
            if len(there):
                top = values[:, there].max(1)
                best[start:start + PART, c] = np.where(top < 0, np.nan, top)
    result = np.full((count, count), np.nan)
    for c, there in enumerate(members):
        for d in range(count):
            values = best[there, d]
            if (~np.isnan(values)).any():
                result[c, d] = np.nanmean(values)
    return result


def flat_map(prints: np.ndarray, seed: int = 0) -> np.ndarray:
    """UMAP: similar compounds lie close together. Distances between far groups, and the axes, mean nothing."""
    import umap

    points = umap.UMAP(n_neighbors=NEIGHBOURS, min_dist=0.15, metric="jaccard", random_state=seed, low_memory=True).fit_transform(prints.astype(bool))
    return spread(points)


def spread(points: np.ndarray) -> np.ndarray:
    """Give the crowded middle more room and the scattered small groups less, so that both can be seen at once.

    Only the distance from the middle changes: order and direction stay, half of the points fill the inner half.
    """
    away = points - np.nanmedian(points, 0)
    distance = np.linalg.norm(away, axis=1, keepdims=True)
    return np.nan_to_num(0.5 + 0.5 * away / np.maximum(distance + np.nanmedian(distance), 1e-9), nan=0.5)


PROPERTIES = {
    "Molecular mass": lambda m: round(Descriptors.MolWt(m)),
    "logP (calculated)": lambda m: round(Crippen.MolLogP(m), 1),
    "Share of sp3 carbons": lambda m: round(rdMolDescriptors.CalcFractionCSP3(m), 2),
    "Polar surface (Å²)": lambda m: round(rdMolDescriptors.CalcTPSA(m)),
    "Rings": rdMolDescriptors.CalcNumRings,
    "Rotatable bonds": rdMolDescriptors.CalcNumRotatableBonds,
    "Stereocentres": lambda m: rdMolDescriptors.CalcNumAtomStereoCenters(m),
}


def properties(mol: Chem.Mol) -> list[float]:
    values = [f(mol) for f in PROPERTIES.values()]
    return [v if np.isfinite(v) else 0 for v in values]


def drawing(mol: Chem.Mol, marked: int | None = None) -> str:
    """A structure as a short text that the page can draw: "element,x,y,charge;...|a-b-order;...|marked atom"."""
    drawn = Chem.Mol(mol)
    Chem.Kekulize(drawn, clearAromaticFlags=True)
    rdDepictor.Compute2DCoords(drawn)
    places = drawn.GetConformer().GetPositions()
    atoms = []
    for a in drawn.GetAtoms():
        x, y, _ = places[a.GetIdx()]
        hydrogens = a.GetTotalNumHs()
        name = "" if a.GetAtomicNum() == 6 and a.GetDegree() else a.GetSymbol() + ("H" + (str(hydrogens) if hydrogens > 1 else "") if hydrogens else "")
        charge = a.GetFormalCharge()
        atoms.append(f"{name}{'+' * max(charge, 0)}{'-' * max(-charge, 0)},{round(x * 10)},{round(-y * 10)}")
    bonds = [f"{b.GetBeginAtomIdx()}-{b.GetEndAtomIdx()}-{int(b.GetBondTypeAsDouble())}" for b in drawn.GetBonds()]
    return f"{';'.join(atoms)}|{';'.join(bonds)}|{'' if marked is None else marked}"
