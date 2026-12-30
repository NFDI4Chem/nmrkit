"""How different the compounds are from each other, and the surroundings of their atoms.

Compounds: Morgan fingerprints (radius 2, 2048 bits), grouped with Butina's method, and Murcko scaffolds.
Atoms: the HOSE codes of the carbons. A compound is worth more to the dataset if its atoms are in surroundings
that no other compound has.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from math import log2

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

from app.modules.hose.codes import KINDS, SPHERES, cut

SIMILAR = 0.6  # Tanimoto; from here on two compounds are in one group
SAMPLED_PAIRS = 200_000


def scaffold(mol: Chem.Mol) -> str:
    try:
        flat = Chem.Mol(mol)
        Chem.RemoveStereochemistry(flat)
        return Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(flat))
    except (RuntimeError, ValueError):
        return ""


def compounds(mols: list[Chem.Mol]) -> tuple[list[dict], float]:
    """Per compound its group, its most similar compound and scaffold; and the mean similarity of any two."""
    make = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    prints = [make.GetFingerprint(m) for m in mols]
    neighbours, nearest = [], []
    for n, one in enumerate(prints):
        values = np.array(DataStructs.BulkTanimotoSimilarity(one, prints))
        values[n] = -1
        best = int(values.argmax())
        nearest.append((best, float(values[best])))
        neighbours.append(np.flatnonzero(values >= SIMILAR))
    group = [-1] * len(prints)
    free = np.ones(len(prints), bool)
    for number, n in enumerate(sorted(range(len(prints)), key=lambda n: -len(neighbours[n]))):  # Butina: largest first
        if free[n]:
            members = [n, *(m for m in neighbours[n] if free[m])]
            for m in members:
                group[m], free[m] = number, False
    sizes = Counter(group)
    names = {g: rank for rank, (g, _) in enumerate(sizes.most_common(), 1)}
    rng = np.random.default_rng(0)
    pairs = rng.integers(0, len(prints), (min(SAMPLED_PAIRS, len(prints) ** 2), 2))
    mean = float(np.mean([DataStructs.TanimotoSimilarity(prints[a], prints[b]) for a, b in pairs if a != b] or [0]))
    return [{"group": names[group[n]], "group_size": sizes[group[n]], "nearest": nearest[n][0] if len(prints) > 1 else None,
             "nearest_similarity": round(max(nearest[n][1], 0), 3), "scaffold": scaffold(mols[n])} for n in range(len(mols))], mean


def environments(codes: dict[str, dict[int, tuple[str, str]]], skeletons: dict[str, str], known: set | None = None) -> list[dict]:
    """For each number of spheres: how many different surroundings, and how evenly the atoms spread over them.

    `known` are (kind, spheres, code) of a reference; then the share of surroundings it does not have is given too.
    """
    result = []
    for kind_number, kind in enumerate(KINDS):
        for spheres in range(1, SPHERES + 1):
            atoms, holders = Counter(), defaultdict(set)
            for cid, found in codes.items():
                for pair in found.values():
                    code = cut(pair[kind_number], spheres)
                    atoms[code] += 1
                    holders[code].add(skeletons[cid])
            total = sum(atoms.values())
            entropy = -sum(c / total * log2(c / total) for c in atoms.values()) if total else 0.0
            result.append({"kind": kind, "spheres": spheres, "atoms": total, "codes": len(atoms),
                           "in_one_compound": sum(len(h) == 1 for h in holders.values()),
                           "evenness": round(entropy / log2(len(atoms)), 3) if len(atoms) > 1 else 0.0,
                           "effective_codes": round(2 ** entropy),
                           **({"not_in_reference": sum((kind, spheres, c) not in known for c in atoms)} if known is not None else {})})
    return result


def own_environments(codes: dict[str, dict[int, tuple[str, str]]], skeletons: dict[str, str], spheres: int = 3) -> dict[str, tuple[int, int]]:
    """Per compound: different 3D surroundings of its carbons, and how many of them no other constitution has."""
    holders = defaultdict(set)
    mine = {cid: {cut(pair[0], spheres) for pair in found.values()} for cid, found in codes.items()}
    for cid, found in mine.items():
        for code in found:
            holders[code].add(skeletons[cid])
    return {cid: (len(found), sum(len(holders[c]) == 1 for c in found)) for cid, found in mine.items()}


def growth(codes: dict[str, dict[int, tuple[str, str]]], spheres: int = 3, points: int = 20) -> list[tuple[int, int]]:
    """Different 3D surroundings against the number of compounds, added in random order."""
    order = np.random.default_rng(0).permutation(sorted(codes))
    seen, curve = set(), [(0, 0)]
    stops = {round(len(order) * n / points) for n in range(1, points + 1)}
    for n, cid in enumerate(order, 1):
        seen |= {cut(pair[0], spheres) for pair in codes[cid].values()}
        if n in stops:
            curve.append((n, len(seen)))
    return curve
