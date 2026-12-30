"""What the calculated 3D structures add: the shape of the molecules, and the real space around each carbon.

The surroundings of a carbon are described by how many atoms of each kind lie at which distance, up to 6 Å, in the
conformer of lowest energy. Unlike a HOSE code this also sees atoms that are close in space but far apart along the bonds.
"""

from __future__ import annotations

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.rdchem import Mol

RADII = np.arange(1.0, 6.01, 0.5)
WIDTH = 0.35
KINDS = ({1}, {6}, {7, 8, 9})  # H, C, N/O/F; everything else is the fourth kind
CROWDED = 4.0  # Å
FAR = 4  # bonds: from here on two atoms are neighbours in space only


def shape(mol: Mol) -> tuple[float, float]:
    """Normalised principal moments of inertia: (0, 1) is a rod, (0.5, 0.5) a disc, (1, 1) a sphere."""
    return round(rdMolDescriptors.CalcNPR1(mol, 0), 3), round(rdMolDescriptors.CalcNPR2(mol, 0), 3)


def around(mol: Mol, conformer: int = 0) -> dict[int, tuple[np.ndarray, int]]:
    """For every carbon: its description, and the heavy atoms within 4 Å that are at least four bonds away."""
    places = mol.GetConformer(conformer).GetPositions()
    numbers = [a.GetAtomicNum() for a in mol.GetAtoms()]
    kind = np.array([next((k for k, numbers_ in enumerate(KINDS) if n in numbers_), len(KINDS)) for n in numbers])
    heavy = np.array(numbers) > 1
    distances = np.linalg.norm(places[:, None] - places[None], axis=2)
    bonds = Chem.GetDistanceMatrix(mol)
    found = {}
    for atom in np.flatnonzero(np.array(numbers) == 6):
        r = distances[atom]
        near = (r > 0.1) & (r < RADII[-1] + 1)
        waves = np.exp(-((r[near][:, None] - RADII[None]) ** 2) / (2 * WIDTH ** 2)) / RADII[None]
        description = np.zeros((len(KINDS) + 1, len(RADII)), np.float32)
        np.add.at(description, kind[near], waves)
        found[int(atom)] = (description.ravel(), int(((r < CROWDED) & heavy & (bonds[atom] >= FAR)).sum()))
    return found


def shift_against_geometry(atoms: list[tuple[str, str, float, np.ndarray]], bins: int = 5, most: int = 40) -> list[dict]:
    """Pairs of atoms from different constitutions with the same code: does a different geometry come with a different shift?

    `atoms`: (code, skeleton, ppm, description). The pairs are put in equal groups by the distance of their descriptions.
    """
    by_code: dict[str, dict[str, tuple]] = {}
    for code, skeleton, ppm, description in atoms:
        by_code.setdefault(code, {}).setdefault(skeleton, (ppm, description))
    distance, difference = [], []
    for holders in by_code.values():
        members = list(holders.values())[:most]  # frequent surroundings must not decide alone
        for i, (ppm, one) in enumerate(members):
            for other_ppm, other in members[i + 1:]:
                distance.append(float(np.linalg.norm(one - other)))
                difference.append(abs(ppm - other_ppm))
    if len(distance) < bins * 20:
        return []
    order = np.argsort(distance)
    return [{"pairs": len(part), "distance": round(float(np.median(np.array(distance)[part])), 2),
             "median": round(float(np.median(np.array(difference)[part])), 2), "q3": round(float(np.percentile(np.array(difference)[part], 75)), 2)}
            for part in np.array_split(order, bins)]
