"""Whether a new sample is a small molecule in solution, judged from what its source says.

For imports that nobody watches. A sample that fails the test may still belong into the dataset, so it is
listed for a look and can be imported by hand.
"""

from __future__ import annotations

import re

from rdkit import Chem, RDLogger
from rdkit.Chem.Descriptors import MolWt

from app.modules.dataset.sources import Sample
from app.modules.dataset.sources.selection import OTHER_FOLDERS

LARGEST = 1500  # g/mol: lets most natural products, macrocycles and sugars through, but no polymers, proteins or longer peptides
OTHER_THINGS = re.compile(
    r"\b\w*polymers?\b|\bpolymeri[sz]ed\b|\bdendri(?:mer|tic|on)\w*|\bnano-?particles?\b|\boligonucleotides?\b|\bmetabolomic\w*|"
    r"\bsolid[- \u2010\u2011]state NMR\b|\bmagic[- ]angle\b|\blipid bilayers?\b|\bprotein NMR\b|\bjuices?\b", re.I)


def heaviest(smiles: str) -> float:
    """The molar mass of the largest molecule given; 0 if none can be read."""
    RDLogger.DisableLog("rdApp.*")
    found = [Chem.MolFromSmiles(s.strip()) for s in smiles.split(";") if s.strip()]
    return max((MolWt(m) for m in found if m), default=0)


def not_small(sample: Sample, names_compounds: bool = False) -> str:
    """Why the sample does not count as a small molecule; empty if nothing speaks against it.

    With `names_compounds` it must have exactly one compound: others are often extracts or mixtures."""
    if (mass := heaviest(sample.smiles)) > LARGEST:
        return f"{mass:.0f} g/mol"
    if "*" in sample.smiles:
        return "the structure has open ends, as a polymer"
    if m := OTHER_THINGS.search(f"{sample.title}; {sample.name}; {sample.credit}") or OTHER_FOLDERS.search(sample.title):
        return f"the source says '{m[0]}'"
    if names_compounds and (count := len([s for s in sample.smiles.split(";") if s.strip()])) != 1:
        return f"{count} compounds with a structure" if count else "no compound with a structure"
    return ""
