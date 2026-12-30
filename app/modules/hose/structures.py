"""Structures with a fixed numbering of their atoms: the order in the canonical SMILES."""

from __future__ import annotations

from dataclasses import dataclass

from rdkit import Chem

from app.modules.quickcheck.structure import MAX_ATOMS, Structure, amides, read_structure


@dataclass
class Numbered:
    smiles: str
    mol: Chem.Mol
    groups: list[int]  # atoms with the same number are equivalent
    skeleton: str  # first block of the InChIKey: the constitution

    def for_comparison(self) -> Structure:
        """As the quick check wants it, with hydrogens numbered after the heavy atoms."""
        full = Chem.AddHs(self.mol)
        parents = {a.GetIdx(): a.GetNeighbors()[0].GetIdx() for a in full.GetAtoms()
                   if a.GetAtomicNum() == 1 and a.GetNeighbors()}
        return Structure(self.mol, "", parents, self.groups)


def number(mol: Chem.Mol) -> tuple[Numbered, dict[int, int]] | None:
    """The numbered structure, and from each heavy atom of `mol` to its number."""
    try:
        plain = Chem.Mol(mol)
        for atom in plain.GetAtoms():
            atom.SetAtomMapNum(0)
            atom.SetIntProp("was", atom.GetIdx())
        plain = amides(Chem.RemoveHs(plain))
        smiles = Chem.MolToSmiles(plain)
        order = list(plain.GetPropsAsDict(True, True)["_smilesAtomOutputOrder"])
        new = Chem.MolFromSmiles(smiles)
        if new is None or new.GetNumAtoms() != plain.GetNumAtoms():
            return None
        flat = Chem.Mol(new)
        Chem.RemoveStereochemistry(flat)
        return (Numbered(smiles, new, list(Chem.CanonicalRankAtoms(flat, breakTies=False)), Chem.MolToInchiKey(new)[:14]),
                {plain.GetAtomWithIdx(old).GetIntProp("was"): n for n, old in enumerate(order)})
    except (Chem.rdchem.MolSanitizeException, RuntimeError, KeyError):
        return None


def of_compound(row: dict) -> Numbered | None:
    """The structure of a row of the compound table."""
    found = read_structure(row["smiles"], row["inchi"], row["inchikey"], heavy_atoms=MAX_ATOMS)  # the quick check stops at smaller ones
    numbered = number(found.mol) if found else None
    return numbered[0] if numbered else None


def overlay(drawn: Chem.Mol, compound: Numbered) -> dict[int, int] | None:
    """From the heavy atoms of another drawing of the compound to the compound's atom numbers."""
    numbered = number(drawn)
    if not numbered:
        return None
    other, numbers = numbered
    if other.mol.GetNumAtoms() != compound.mol.GetNumAtoms():
        return None
    match = (compound.mol.GetSubstructMatch(other.mol, useChirality=True)
             or compound.mol.GetSubstructMatch(other.mol))
    return {old: match[n] for old, n in numbers.items()} if match else None
