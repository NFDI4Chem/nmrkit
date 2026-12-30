"""Functional groups, compound classes and kinds of carbon, all by substructure patterns that anyone can read and change.

A compound can have many functional groups, but has exactly one class: the first one in CLASSES that fits. The classes are
rules of thumb made for this overview, not those of ClassyFire or NPClassifier, which would need an outside service.
"""

from __future__ import annotations

from functools import cache

from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

GROUPS = {  # name: SMARTS
    "Alkene": "[CX3;!$(C=[O,N,S])]=[CX3;!$(C=[O,N,S])]",
    "Alkyne": "C#C",
    "Benzene ring": "c1ccccc1",
    "Alcohol": "[OX2H][CX4;!$(C([OX2H])[O,N,S])]",
    "Phenol": "[OX2H]c",
    "Ether, dialkyl": "[OX2;!r3]([CX4;!$(C[OX2][CX3]=O);!$(C([OX2])[OX2])])[CX4;!$(C([OX2])[OX2])]",
    "Ether, aryl": "[OX2;H0;!$(OC=O)](c)[#6;!$(C=O)]",
    "Acetal, glycoside": "[CX4]([OX2])[OX2]",
    "Sugar ring": "",  # sugar_atoms
    "Epoxide": "C1OC1",
    "Aldehyde": "[CX3H1](=O)[#6]",
    "Ketone": "[#6][CX3](=O)[#6]",
    "Carboxylic acid": "[CX3](=O)[OX2H1,OX1-]",
    "Ester": "[CX3;!R](=O)[OX2H0][#6;!$(C=O)]",
    "Lactone": "[CX3;R](=O)[OX2;R][#6]",
    "Carbonate, carbamate": "[OX2,NX3][CX3](=O)[OX2;H0]",
    "Amide": "[CX3;!R](=O)([#6,#1])[NX3]",
    "Lactam, cyclic imide": "[CX3;R](=O)([#6])[#7;R]",
    "Urea": "[NX3,n][CX3](=O)[NX3,n]",
    "Amine, alkyl": "[NX3;!$(N[C,S,P]=[O,N,S]);!$(Nc);!$(N[N,O])]([CX4])",
    "Amine, aryl": "[NX3;!$(N[C,S,P]=[O,S]);!$(N[N,O]);!$(N=*)]c",
    "Imine, amidine, oxime": "[CX3]=[NX2]",
    "Nitrile": "[CX2]#[NX1]",
    "Nitro": "[$([NX3](=O)=O),$([NX3+](=O)[O-])]",
    "Azide, azo, hydrazine": "[$([#7]=[N+]=[N-]),$([#6][NX2]=[NX2][#6]),$([NX3;!R][NX3,NX2;!R])]",
    "Pyridine-type ring": "[nX2,nX3+]1aaaaa1",
    "Pyrrole-type ring": "[nX3;r5]",
    "Azole (two or more N)": "[$([n;r5]:[n;r5]),$([n;r5]:c:[n;r5])]",
    "Furan ring": "[o;r5]",
    "Thiophene, thiazole": "[s;r5]",
    "Thioether": "[#6][SX2;!r3][#6]",
    "Thiol, disulfide": "[$([SX2H]),$([SX2][SX2])]",
    "Sulfoxide, sulfone": "[$([SX3](=O)([#6])[#6]),$([SX4](=O)(=O)([#6])[#6])]",
    "Sulfonamide, sulfonate": "[SX4](=O)(=O)[NX3,OX2,OX1-]",
    "Phosphorus": "[#15]",
    "Boron": "[#5]",
    "Silicon": "[#14]",
    "Fluorine": "[#9]",
    "Chlorine": "[#17;X1]",
    "Bromine": "[#35;X1]",
    "Iodine": "[#53;X1]",
    "Metal": "[#3,#11,#12,#19,#20,#21,#22,#23,#24,#25,#26,#27,#28,#29,#30,#31,#39,#40,#41,#42,#44,#45,#46,#47,#48,#49,#50,#57,#72,#73,#74,#75,#76,#77,#78,#79,#80,#81,#82,#83]",
}
SUGAR = ("[CX4;R]1([!#1;!$(*=O)])[OX2;R][CX4;R][CX4;R]([OX2,NX3])[CX4;R]([OX2,NX3])[CX4;R]1[OX2,NX3]",  # pyranose, C1 next to the ring O
         "[CX4;R]1[OX2;R][CX4;R][CX4;R]([OX2,NX3])[CX4;R]1[OX2,NX3]",  # furanose
         "[CX4;R]1[OX2;R][CX4;R][CX4;R]([OX2,NX3])[CX4;R]([OX2,NX3])[CX4;R]1")  # deoxy sugars

STEROID = "[#6]1~[#6]~[#6]~[#6]2~[#6](~[#6]~1)~[#6]~[#6]~[#6]1~[#6]~2~[#6]~[#6]~[#6]2~[#6]~[#6]~[#6]~[#6]~1~2"
TRITERPENE = "[#6]1~[#6]~[#6]~[#6]2~[#6](~[#6]~1)~[#6]~[#6]~[#6]1~[#6]~2~[#6]~[#6]~[#6]2~[#6]~1~[#6]~[#6]~[#6]1~[#6]~2~[#6]~[#6]~[#6]~[#6]~1"
CLASSES = {  # name: patterns, one of which has to fit; the first class that fits counts
    "Metal, B, Si or P compound": [GROUPS["Metal"], "[#5]", "[#14]", "[#15;!$(P(=O)([OX2,OX1-])[OX2,OX1-])]"],
    "Cyclophane": ["c1cc2ccc1CCc1ccc(cc1)CC2", "c1cc2ccc1CC=Cc1ccc(cc1)CC2"],
    "Nucleoside, nucleotide": ["[CX4;R]1([#7;R;$([#7]~[c,$(C=[O,N])])])[OX2;R][CX4;R][CX4;R][CX4;R]1"],
    "Peptide": ["[NX3][CX4][CX3](=O)[NX3][CX4][CX3](=O)[NX3,OX2,OX1-]"],
    "Steroid, triterpenoid": [STEROID, TRITERPENE],
    "Flavonoid": ["O=C1CC(c2ccccc2)Oc2ccccc12", "O=c1cc(-c2ccccc2)oc2ccccc12", "O=c1c(-c2ccccc2)coc2ccccc12", "O=C1C(c2ccccc2)COc2ccccc12",
                  "C1CC(c2ccccc2)Oc2ccccc12", "C1C(c2ccccc2)COc2ccccc12", "c1ccccc1-c1ccc2ccccc2[o+]1", "O=C(C=Cc1ccccc1)c1ccccc1O", "O=C(CCc1ccccc1)c1ccccc1O"],
    "Coumarin, chromone, xanthone": ["O=c1ccc2ccccc2o1", "O=c1ccoc2ccccc12", "O=c1c2ccccc2oc2ccccc12", "O=C1CCOc2ccccc12", "O=C1CCc2ccccc2O1"],
    "Quinone": ["O=C1C=CC(=O)C=C1", "O=C1C(=O)C=CC=C1", "O=C1C=CC(=O)c2ccccc12", "O=C1c2ccccc2C(=O)c2ccccc12"],
    "Lignan, stilbene, phenylpropanoid": ["c1ccccc1CC(C)C(C)Cc1ccccc1", "c1ccccc1C=Cc1ccccc1", "c1ccccc1C=CC(=O)[OX2,OX1-]", "c1ccccc1C=CC[OX2]", "c1ccccc1[CX4]C(C)C(C)[CX4]c1ccccc1", "c1ccccc1C1OCC2C1COC2"],
    "Carbohydrate": [],  # by share of sugar atoms, see kind_of
    "Long alkyl chain, lipid": ["[CH2;!R][CH2;!R][CH2;!R][CH2;!R][CH2;!R][CH2;!R][CH2;!R]"],
    "Indole, carbazole": ["c1ccc2[#7]ccc2c1", "c1ccc2c(c1)[#7]c1ccccc21", "c1ccc2c(c1)CC[#7]2"],
    "Quinoline, isoquinoline, acridine": ["c1ccc2ncccc2c1", "c1ccc2cnccc2c1", "c1ccc2c(c1)CC[#7]C2"],
    "Other fused N-heteroaromatic": [],
    "Azole": ["[n;r5]:[n;r5]", "[n;r5]:c:[n,o,s;r5]"],
    "Pyridine, diazine, triazine": ["[n;r6]"],
    "Pyrrole, furan, thiophene": ["[n,o,s;r5]"],
    "Other N-heterocycle": ["[#7;R]"],
    "Terpenoid-like (C, H, O only)": [],  # see kind_of
    "Other non-aromatic ring": [],
    "Biaryl": ["c1ccccc1-c1ccccc1"],
    "Benzene with S": ["c1ccccc1~*~*~[#16]", "c1ccccc1~*~[#16]", "c1ccccc1~[#16]"],
    "Benzene with N": [],
    "Benzene with C, H, O, halogen only": ["c1ccccc1"],
    "Acyclic": [],
}
OTHER = "Other"
CARBONS = {  # kinds of carbon; the first that fits counts
    "Carbonyl, acid, ester, amide": "[#6X3](=O)[#7,#8,#16,F,Cl]",
    "Ketone, aldehyde": "[#6X3]=O",
    "sp (alkyne, nitrile)": "[CX2]",
    "Aromatic C bonded to O": "c-,:[O,o]",
    "Aromatic C bonded to N": "c-,:[N,n]",
    "Aromatic C bonded to S, halogen, other": "c-,:[!#6;!#1;!O;!o;!N;!n]",
    "Aromatic C-H": "[cH]",
    "Aromatic C, only C neighbours": "c",
    "Alkene": "[CX3]=[#6]",
    "Other sp2 (C=N, C=S)": "[CX3]",
    "sp3, two or more O": "[CX4]([#8])[#8]",
    "sp3 bonded to O": "[CX4][#8]",
    "sp3 bonded to N": "[CX4][#7]",
    "sp3 bonded to S, halogen, other": "[CX4][!#6;!#1;!#7;!#8]",
    "CH3": "[CX4H3]",
    "CH2": "[CX4H2]",
    "CH": "[CX4H1]",
    "C without H": "[CX4H0]",
}


@cache
def pattern(smarts: str) -> Chem.Mol:
    found = Chem.MolFromSmarts(smarts)
    if found is None:
        raise ValueError(f"not a pattern: {smarts}")
    return found


def sugar_atoms(mol: Chem.Mol) -> set[int]:
    """The atoms of sugar rings, with what hangs on them up to the next oxygen."""
    rings = {atom for s in SUGAR for match in mol.GetSubstructMatches(pattern(s)) for atom in match}
    around = {n.GetIdx() for a in rings if mol.GetAtomWithIdx(a).GetAtomicNum() == 6 for n in mol.GetAtomWithIdx(a).GetNeighbors() if not n.GetIsAromatic()}
    return rings | around


def groups_of(mol: Chem.Mol) -> list[int]:
    """The numbers of the functional groups a molecule has."""
    return [n for n, (name, smarts) in enumerate(GROUPS.items())
            if (sugar_atoms(mol) if name == "Sugar ring" else mol.HasSubstructMatch(pattern(smarts)))]


def terpenoid_like(mol: Chem.Mol) -> bool:
    """Only C, H, O, no aromatic ring, 9 to 40 carbons, and methyl branches as isoprene units give them."""
    if any(a.GetAtomicNum() not in (1, 6, 8) or a.GetIsAromatic() for a in mol.GetAtoms()):
        return False
    carbons = sum(a.GetAtomicNum() == 6 for a in mol.GetAtoms())
    branches = len(mol.GetSubstructMatches(pattern("[CH3][#6;X3,X4]([#6])[#6]")))
    return 9 <= carbons <= 40 and branches >= 2


def class_of(mol: Chem.Mol) -> str:
    rings, aromatic = rdMolDescriptors.CalcNumRings(mol), any(a.GetIsAromatic() for a in mol.GetAtoms())
    for name, patterns in CLASSES.items():
        if name == "Carbohydrate":
            fits = len(sugar_atoms(mol)) > 0.6 * mol.GetNumHeavyAtoms()
        elif name == "Terpenoid-like (C, H, O only)":
            fits = terpenoid_like(mol)
        elif name == "Other non-aromatic ring":
            fits = rings > 0 and not aromatic
        elif name == "Acyclic":
            fits = rings == 0
        elif name == "Benzene with N":
            fits = aromatic and mol.HasSubstructMatch(pattern("[#7]"))
        elif name == "Other fused N-heteroaromatic":
            fits = any(mol.GetAtomWithIdx(a).GetAtomicNum() == 7 for system in fused(mol) for a in system)
        else:
            fits = any(mol.HasSubstructMatch(pattern(p)) for p in patterns)
        if fits:
            return name
    return OTHER


def fused(mol: Chem.Mol) -> list[set[int]]:
    """Aromatic rings that share a bond with another aromatic ring."""
    rings = [set(r) for r in mol.GetRingInfo().AtomRings() if all(mol.GetAtomWithIdx(a).GetIsAromatic() for a in r)]
    return [r for r in rings if any(r is not other and len(r & other) == 2 for other in rings)]


def carbons_of(mol: Chem.Mol) -> dict[int, int]:
    """The kind of each carbon: atom to number in CARBONS."""
    kinds: dict[int, int] = {}
    for n, smarts in enumerate(CARBONS.values()):
        for match in mol.GetSubstructMatches(pattern(smarts), uniquify=False, maxMatches=10_000):
            kinds.setdefault(match[0], n)
    return kinds
