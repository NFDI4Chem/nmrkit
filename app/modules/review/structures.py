"""What can be wrong with a structure before any spectrum is looked at."""

from __future__ import annotations

import re
from collections import Counter

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

ALKANES = {"C", "CC", "CCC"}  # gases: a drawing's stray label, never part of an NMR sample
METALS = {*range(3, 5), *range(11, 14), *range(19, 32), *range(37, 51), *range(55, 84), *range(87, 104)}
SHIFT_CLASSES = [("aldehyde or ketone", Chem.MolFromSmarts("[CX3;$(C(=O)([#6,#1])[#6,#1])]=O"), 185.0),
                 ("carboxyl", Chem.MolFromSmarts("[CX3](=O)[O,N]"), 155.0)]


class Structure:
    def __init__(self, smiles: str):
        self.mol = Chem.MolFromSmiles(smiles) if smiles else None
        atoms = list(self.mol.GetAtoms()) if self.mol else []
        self.elements = Counter(a.GetSymbol() for a in atoms)
        self.hydrogens = sum(a.GetTotalNumHs() for a in atoms) + self.elements.get("H", 0)
        ranks = Chem.CanonicalRankAtoms(self.mol, breakTies=False) if self.mol else []
        self.carbons = len({r for r, a in zip(ranks, atoms) if a.GetSymbol() == "C"})  # that can differ in shift
        self.protonated_carbons = len({r for r, a in zip(ranks, atoms) if a.GetSymbol() == "C" and a.GetTotalNumHs()})

    def lowest_window(self) -> tuple[str, float] | None:
        """The carbon that needs the widest 13C window, and the shift the window has to reach at the very least."""
        return next(((name, ppm) for name, pattern, ppm in SHIFT_CLASSES if self.mol.HasSubstructMatch(pattern)), None) if self.mol else None


def element_counts(formula: str) -> Counter:
    """Elements of a formula such as C13H14N2O6S2.K or 4C3H7O.Ti, without charges and isotopes."""
    total: Counter = Counter()
    for part in re.split(r"[.;·]", formula):
        factor, rest = re.match(r"\s*(\d*)(.*)", part).groups()
        for element, count in re.findall(r"([A-Z][a-z]?)(\d*)", rest):
            total["H" if element == "D" else element] += int(count or 1) * int(factor or 1)
    return total


def structure_problems(smiles: str, formula: str) -> list[tuple[str, str]]:
    """(rule, what was seen)."""
    s = Structure(smiles)
    if s.mol is None:
        return []
    found = []
    parts = [Chem.MolToSmiles(p) for p in Chem.GetMolFrags(s.mol, asMols=True, sanitizeFrags=False)]
    stray = Counter(p for p in parts if p in ALKANES or p == "[O]")
    if len(parts) > sum(stray.values()) > 0:
        found.append(("stray-fragment", "separate pieces in the drawing: " + ", ".join(f"{n} x {p}" for p, n in stray.items())))
    atoms = list(s.mol.GetAtoms())
    radicals = Counter(a.GetSymbol() for a in atoms if a.GetNumRadicalElectrons())
    if radicals and not any(a.GetAtomicNum() in METALS for a in atoms):
        found.append(("open-valence", "atoms with a missing bond or hydrogen: " + ", ".join(f"{n} x {e}" for e, n in radicals.items())))
    given = element_counts(formula)
    heavy = Counter(s.elements)
    heavy.pop("H", None)
    if given and any(given[e] != heavy[e] for e in (set(given) | set(heavy)) - {"H"}):
        found.append(("formula", f"the formula says {formula}, the structure has " + "".join(f"{e}{n}" for e, n in sorted(heavy.items()))))
    return found
