"""Which peak belongs to which atom, read from the solutions of LSD, the structure generator that AILSA uses.

LSD numbers the atoms of every solution as in its input, where AILSA notes the 13C shift of each carbon. AILSA's record says
which of these atoms is which in the drawing, but only if it ranked atom by atom. Where it compared the shifts without the
atoms, or could not match them, the solutions that are the proposed structure still tell. If AILSA chose one of them by its
shifts, that one counts. If not, the structure can be there more than once, with the peaks placed differently; then only the
atoms count that have the same peak in all of them.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

SHIX = re.compile(r"^\s*SHIX\s+(\d+)\s+(-?\d+(?:\.\d+)?)", re.I | re.M)
MULT = re.compile(r"^\s*MULT\s+(\d+)\s+C\s+\d\s+\d[^;\n]*;\s*(-?\d+(?:\.\d+)?)", re.I | re.M)
COUNT = re.compile(r"(\d+) (\d+)\s*$")

Atom = tuple[str, int, tuple[int, ...]]  # element, hydrogens, neighbours counted from 0


def carbon_shifts(lsd: str) -> dict[int, float]:
    """The 13C shift of each atom number in the input, read like AILSA reads it."""
    return {int(n): float(shift) for n, shift in SHIX.findall(lsd) or MULT.findall(lsd)}


def solutions(path: Path) -> Iterator[list[Atom]]:
    """After a line with the number of atoms and of the solution, one line per atom: `1  C 4 1 2 2  0   9 2   8 1   0 0   0 0`,
    with the element, its valence, hydrogens and charge, then pairs of a neighbour and the bond order."""
    left, atoms = 0, []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if not left:
                begins = COUNT.match(line)
                left, atoms = int(begins[1]) if begins else 0, []
                continue
            word = line.split()
            atoms.append((word[1].rstrip("0123456789"), int(word[3]), tuple(int(n) - 1 for n in word[7::2] if n != "0")))
            left -= 1
            if not left:
                yield atoms


def surroundings(atoms: list[Atom]) -> list:
    """The same for every numbering of a structure, and quick to compare."""
    return sorted((element, hydrogens, sorted(atoms[n][:2] for n in near)) for element, hydrogens, near in atoms)


def skeleton(atoms: list[Atom]):
    """The atoms with their hydrogens, and which are bonded. Bond orders are left out, as they differ between drawings of one structure."""
    from rdkit import Chem

    mol = Chem.RWMol()
    for element, hydrogens, _ in atoms:
        atom = Chem.Atom(element)
        atom.SetNoImplicit(True)
        atom.SetIsotope(hydrogens + 1)  # so that only atoms with as many hydrogens match
        mol.AddAtom(atom)
    for n, (_, _, near) in enumerate(atoms):
        for other in near:
            if other > n:
                mol.AddBond(n, other, Chem.BondType.SINGLE)
    mol.UpdatePropertyCache(strict=False)
    return mol.GetMol()


def placements(path: Path, smiles: str, only: int | None = None) -> tuple[list[tuple[int, ...]], list[int]]:
    """For each different way in which the solutions place the peaks on the structure: the atom of the SMILES for each atom number.
    Second, a number for each atom of the SMILES that equivalent atoms share. `only` is the number of one solution, from 1."""
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    Chem.RemoveStereochemistry(mol)
    alike = list(Chem.CanonicalRankAtoms(mol, breakTies=False))
    wanted = [(a.GetSymbol(), a.GetTotalNumHs(), tuple(n.GetIdx() for n in a.GetNeighbors())) for a in mol.GetAtoms()]
    target, near = skeleton(wanted), surroundings(wanted)
    found = {}
    for number, atoms in enumerate(solutions(path), 1):
        if only in (None, number) and len(atoms) == len(wanted) and surroundings(atoms) == near:
            match = target.GetSubstructMatch(skeleton(atoms))
            if match:
                found.setdefault(tuple(alike[n] for n in match), match)
    return list(found.values()), alike


def settled(found: list[tuple[int, ...]], alike: list[int]) -> set[int]:
    """The atom numbers, from 1, that are the same atom in all placements, or an equivalent one."""
    return {n for n, places in enumerate(zip(*found, strict=True), 1) if len({alike[p] for p in places}) == 1}
