"""The structure of a compound as the predictor needs it."""

from __future__ import annotations

from dataclasses import dataclass

from rdkit import Chem, RDLogger
from rdkit.Chem import rdDepictor

RDLogger.DisableLog("rdApp.*")
MAX_ATOMS = 999  # with hydrogens; what a V2000 molfile can hold
MAX_HEAVY_ATOMS = 100  # above this, predicting one compound takes minutes to hours
IMIDIC_ACID = Chem.MolFromSmarts("[OX2H1:1][CX3;!$(C~[N,O,S;R]~a):2]=[NX2;!$(N[O,N,S]):3]")


@dataclass
class Structure:
    mol: Chem.Mol  # without explicit hydrogens
    molblock: str  # with all hydrogens, heavy atoms numbered as in mol
    parents: dict[int, int]  # hydrogen atom to the atom that carries it
    groups: list[int]  # symmetry group of each heavy atom

    def exchangeable(self) -> int:
        """Hydrogens that are not on carbon. Their 1H shifts depend on the conditions."""
        return sum(a.GetTotalNumHs() for a in self.mol.GetAtoms() if a.GetAtomicNum() != 6)


def amides(mol: Chem.Mol) -> Chem.Mol:
    """Write amides as amides. InChI and some sources write them as imidic acids, which have other shifts."""
    edit = Chem.RWMol(mol)
    for oxygen, carbon, nitrogen in mol.GetSubstructMatches(IMIDIC_ACID):
        double = edit.GetBondBetweenAtoms(carbon, nitrogen)
        single = edit.GetBondBetweenAtoms(oxygen, carbon)
        if double.GetBondType() != Chem.BondType.DOUBLE or single.GetBondType() != Chem.BondType.SINGLE:
            continue  # changed by an overlapping match
        double.SetStereo(Chem.BondStereo.STEREONONE)
        double.SetBondType(Chem.BondType.SINGLE)
        single.SetBondType(Chem.BondType.DOUBLE)
        for atom, hydrogens in ((oxygen, 0), (nitrogen, edit.GetAtomWithIdx(nitrogen).GetTotalNumHs() + 1)):
            edit.GetAtomWithIdx(atom).SetNoImplicit(True)
            edit.GetAtomWithIdx(atom).SetNumExplicitHs(hydrogens)
    new = edit.GetMol()
    try:
        Chem.SanitizeMol(new)
    except Exception:
        return mol
    return new


def read_structure(smiles: str, inchi: str, inchikey: str, heavy_atoms: int = MAX_HEAVY_ATOMS) -> Structure | None:
    """The SMILES, unless it is unreadable or another compound than the InChIKey says; then the InChI."""
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None or (inchikey and Chem.MolToInchiKey(mol)[:14] != inchikey[:14]):
        mol = (Chem.MolFromInchi(inchi) if inchi else None) or mol
    if mol is None or not 0 < mol.GetNumAtoms() <= heavy_atoms:
        return None
    mol = amides(Chem.RemoveHs(mol))
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    full = Chem.AddHs(mol)
    if full.GetNumAtoms() > MAX_ATOMS:
        return None
    rdDepictor.Compute2DCoords(full)
    parents = {a.GetIdx(): a.GetNeighbors()[0].GetIdx() for a in full.GetAtoms() if a.GetAtomicNum() == 1 and a.GetNeighbors()}
    flat = Chem.Mol(mol)
    Chem.RemoveStereochemistry(flat)
    return Structure(mol, Chem.MolToMolBlock(full), parents, list(Chem.CanonicalRankAtoms(flat, breakTies=False)))
