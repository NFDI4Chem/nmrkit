"""Training entries: a compound in a solvent with its shifts, either assigned to atoms or as a list without atoms.

Kept out are the constitutions and papers of the fixed test group, samples whose licence is missing or forbids changed
copies, flagged shifts, and everything predicted or calculated. The program's own matches are not used either, because they
lean on CSP5: the lists they were made from are.
"""

from __future__ import annotations

import random
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from typing import NamedTuple

import numpy as np
from rdkit import Chem, RDLogger

from app.modules.hose.csp5 import solvent_name
from app.modules.hose.shiftmodel.lists import is_tested, own_list
from app.modules.hose.structures import Numbered, number

VOCABULARY = ("unknown", "cdcl3", "dmso-d6", "cd3od", "acetone-d6", "cd2cl2", "c6d6", "cd3cn", "d2o", "thf-d8", "toluene-d8", "dmf-d7", "mixed")  # of CSP5
NUCLEI = ("13C", "1H")
MAX_ATOMS = 80  # heavy atoms
VALIDATION = 0.02  # of the constitutions that are learned from
SEED = 7
NO_CHANGES = re.compile(r"no[ _-]?deriv|(?<![a-z])nd(?![a-z])", re.IGNORECASE)
ALLOWED_LICENCE = re.compile(r"^cc[ _-]?(0|zero|by)(?![a-z])|^creative commons (attribution|zero)|^public domain|^community data license agreement|^cdla-", re.IGNORECASE)
RANGE = {"13C": (-30.0, 260.0), "1H": (-3.0, 16.0)}


class Entry(NamedTuple):
    origin: str
    reference: str
    licence: str
    smiles: str
    skeleton: str
    nucleus: str
    solvent: int  # place in VOCABULARY
    assigned: bool
    atoms: list[list[int]]  # the carbons of each signal; for a list of all signals, otherwise one for each shift
    shifts: list[float]


def may_be_used(row: dict, free: frozenset[str] = frozenset()) -> bool:
    """Whether the licence of a sample is one of those known to allow training. `free` are sources known to be CC0 whose rows do not say so."""
    licence = row["licence"].strip()
    if not licence:
        return row["source"] in free
    return bool(ALLOWED_LICENCE.search(licence)) and not NO_CHANGES.search(licence)


def solvent_number(solvent: str | None) -> int:
    name = solvent_name(solvent or "")
    return VOCABULARY.index(name) if name in VOCABULARY else 0


def signals(structure: Numbered, nucleus: str) -> list[list[int]]:
    """Equivalent carbons, for 1H those that carry hydrogens."""
    groups = defaultdict(list)
    for atom in structure.mol.GetAtoms():
        if atom.GetAtomicNum() == 6 and (nucleus == "13C" or atom.GetTotalNumHs()):
            groups[structure.groups[atom.GetIdx()]].append(atom.GetIdx())
    return list(groups.values())


def suited(mol: Chem.Mol | None) -> bool:
    return mol is not None and 0 < mol.GetNumHeavyAtoms() <= MAX_ATOMS and len(Chem.GetMolFrags(mol)) == 1


def assigned_entries(shifts: Iterable[dict], licences: dict[str, dict], counts: Counter, free: frozenset[str] = frozenset()) -> Iterator[Entry]:
    """What people assigned, from corpus.sqlt as learn.py reads it."""
    grouped = defaultdict(list)
    for s in shifts:
        if s["test"] or s["flag"] or s["origin"] not in ("author", "nmrshiftdb2"):
            continue
        if s["origin"] == "author" and not may_be_used(licences[s["reference"]], free):
            counts["assigned shifts left out: licence"] += 1
            continue
        grouped[s["origin"], s["reference"], s["smiles"], s["nucleus"], s["solvent"]].append(s)
    ranks: dict[str, dict[int, list[int]]] = {}
    for (origin, reference, smiles, nucleus, solvent), many in grouped.items():
        if smiles not in ranks:
            mol = Chem.MolFromSmiles(smiles)
            ranks[smiles] = {}
            if suited(mol):
                Chem.RemoveStereochemistry(mol)
                same = defaultdict(list)
                for atom, rank in enumerate(Chem.CanonicalRankAtoms(mol, breakTies=False)):
                    same[rank].append(atom)
                ranks[smiles] = {atom: group for group in same.values() for atom in group}
        found = defaultdict(list)
        for s in many:
            if s["atom"] in ranks[smiles] and RANGE[nucleus][0] <= s["shift"] <= RANGE[nucleus][1]:
                found[tuple(ranks[smiles][s["atom"]])].append(s["shift"])
        if found:
            licence = (licences[reference]["licence"] or "CC0") if origin == "author" else "nmrshiftdb2"
            yield Entry(origin, reference, licence, smiles, many[0]["skeleton"], nucleus, solvent_number(solvent), True,
                        [list(a) for a in found], [round(float(np.mean(v)), 3) for v in found.values()])


def list_entry(origin: str, reference: str, licence: str, structure: Numbered, nucleus: str, solvent: str, shifts: list[float]) -> Entry | None:
    own = signals(structure, nucleus)
    shifts = [s for s in shifts if RANGE[nucleus][0] <= s <= RANGE[nucleus][1]]
    if not is_tested(len(own), len(shifts), nucleus):
        return None
    return Entry(origin, reference, licence, structure.smiles, structure.skeleton, nucleus, solvent_number(solvent), False, own, shifts)


def from_paper(block: list[tuple[str, list[tuple]]], without: frozenset[str], origin: str = "nmrexp") -> tuple[list[Entry], Counter]:
    """The lists of NMRexp for some structures. The number of hydrogens has to add up, CSP5 is not asked."""
    from app.modules.hose.nmrexp import read_list
    from app.modules.hose.nmrexp import suited as readable

    RDLogger.DisableLog("rdApp.*")
    found, counts = [], Counter()
    for smiles, lists in block:
        structure = readable(smiles)
        if not structure or structure.skeleton in without:
            counts["nmrexp: structure not suited, or in the test group"] += len(lists)
            continue
        hydrogens = sum(a.GetTotalNumHs() for a in structure.mol.GetAtoms() if a.GetAtomicNum() == 6)
        others = sum(a.GetTotalNumHs() for a in structure.mol.GetAtoms() if a.GetAtomicNum() != 6)
        for entry, nucleus, solvent, _, text in lists:
            peaks = read_list(text, nucleus)
            if not peaks or nucleus == "1H" and not hydrogens <= sum(p.hydrogens for p in peaks) <= hydrogens + others:
                counts[f"nmrexp {nucleus}: unreadable, or hydrogens do not add up"] += 1
            elif made := list_entry(origin, str(entry), "CC BY 4.0", structure, nucleus, solvent, [p.middle for p in peaks]):
                found.append(made)
                counts[f"nmrexp {nucleus}: used"] += 1
            else:
                counts[f"nmrexp {nucleus}: other number of peaks than signals"] += 1
    return found, counts


def own_entries(samples: Iterable[tuple[str, Numbered, dict, list[dict]]], counts: Counter) -> Iterator[Entry]:
    """The picked peaks of our own samples: (sample id, structure, row of the index, spectra on the TMS scale)."""
    for sample, structure, row, spectra in samples:
        for nucleus in NUCLEI:
            if not any(s["nucleus"] == nucleus for s in spectra):
                continue
            peaks, solvent = own_list(spectra, nucleus)
            made = list_entry("own", sample, row["licence"] or "CC0", structure, nucleus, solvent, peaks) if suited(structure.mol) else None
            counts[f"own {nucleus}: {'used' if made else 'other number of peaks than signals'}"] += 1
            if made:
                yield made


def structures(smiles: Iterable[str]) -> dict[str, Numbered]:
    RDLogger.DisableLog("rdApp.*")
    found = {}
    for s in set(smiles):
        mol = Chem.MolFromSmiles(s)
        if suited(mol) and (numbered := number(mol)):
            found[s] = numbered[0]
    return found


def watched(skeletons: Iterable[str]) -> set[str]:
    """Constitutions that are not learned from, to see how a training goes. Nothing of the test group is among them."""
    every = sorted(set(skeletons))
    return set(random.Random(SEED).sample(every, round(VALIDATION * len(every))))
