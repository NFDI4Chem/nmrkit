"""A structure as numbers: its atoms, hydrogens included, and the pairs of atoms that see each other.

Pairs up to BONDS bonds apart are always there. With a 3D structure come the pairs closer than REACH, and the distance of
every pair. The distances of atoms two and three bonds apart also fix the angles and the torsions between them.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from rdkit import Chem

BONDS = 3
REACH = 5.0  # Å
FAR = BONDS + 1  # stands for "more bonds apart"
ELEMENTS = (1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 34, 35, 53)
HYBRIDS = (Chem.HybridizationType.SP, Chem.HybridizationType.SP2, Chem.HybridizationType.SP3)
RINGS = (3, 4, 5, 6, 7)
BOND_TYPES = (Chem.BondType.SINGLE, Chem.BondType.DOUBLE, Chem.BondType.TRIPLE, Chem.BondType.AROMATIC)
# element or other, neighbours 0 to 4, charge -, +, hydrogens 0 to 3, hybridisation, aromatic, rings
NODE = len(ELEMENTS) + 1 + 5 + 2 + 4 + len(HYBRIDS) + 1 + len(RINGS)


class Graph(NamedTuple):
    atoms: np.ndarray  # atoms x NODE, 0 or 1
    pairs: np.ndarray  # 2 x pairs: the atom that is told, the atom that it is told about
    apart: np.ndarray  # bonds between them, FAR if more than BONDS
    bond: np.ndarray  # 1 + index in BOND_TYPES, 0 if not bonded
    distance: np.ndarray  # Å
    group: np.ndarray  # for each atom the first of the heavy atoms that are equivalent to it
    parent: np.ndarray  # for each hydrogen the atom that carries it, otherwise -1


def _atom(a: Chem.Atom, rings: Chem.RingInfo) -> np.ndarray:
    row = np.zeros(NODE, np.uint8)
    n = 0
    number = a.GetAtomicNum()
    row[ELEMENTS.index(number) if number in ELEMENTS else len(ELEMENTS)] = 1
    n += len(ELEMENTS) + 1
    row[n + min(a.GetDegree(), 4)] = 1
    n += 5
    row[n], row[n + 1] = a.GetFormalCharge() < 0, a.GetFormalCharge() > 0
    n += 2
    row[n + min(a.GetTotalNumHs(includeNeighbors=True), 3)] = 1
    n += 4
    if a.GetHybridization() in HYBRIDS:
        row[n + HYBRIDS.index(a.GetHybridization())] = 1
    n += len(HYBRIDS)
    row[n] = a.GetIsAromatic()
    n += 1
    for k, size in enumerate(RINGS):
        row[n + k] = rings.IsAtomInRingOfSize(a.GetIdx(), size)
    return row


def graph(mol: Chem.Mol) -> Graph:
    """`mol` has its hydrogens, after the heavy atoms, and one conformer."""
    rings = mol.GetRingInfo()
    atoms = np.stack([_atom(a, rings) for a in mol.GetAtoms()])
    apart = np.minimum(Chem.GetDistanceMatrix(mol), FAR).astype(np.uint8)
    places = mol.GetConformer().GetPositions()
    distance = np.linalg.norm(places[:, None] - places[None], axis=2)
    bond = np.zeros_like(apart)
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        bond[i, j] = bond[j, i] = 1 + BOND_TYPES.index(b.GetBondType()) if b.GetBondType() in BOND_TYPES else 1
    seen = (apart <= BONDS) | (distance < REACH)
    np.fill_diagonal(seen, False)
    i, j = np.nonzero(seen)

    flat = Chem.RemoveHs(Chem.Mol(mol), sanitize=False)
    Chem.RemoveStereochemistry(flat)
    first: dict[int, int] = {}
    group = np.arange(len(atoms))
    if flat.GetNumAtoms() == mol.GetNumHeavyAtoms():  # otherwise a hydrogen stayed, and the numbers may not fit
        for n, rank in enumerate(Chem.CanonicalRankAtoms(flat, breakTies=False)):
            group[n] = first.setdefault(rank, n)
    parent = np.array([a.GetNeighbors()[0].GetIdx() if a.GetAtomicNum() == 1 and a.GetDegree() else -1 for a in mol.GetAtoms()])
    return Graph(atoms, np.stack([i, j]).astype(np.int16), apart[i, j], bond[i, j], distance[i, j].astype(np.float32),
                 group.astype(np.int16), parent.astype(np.int16))
