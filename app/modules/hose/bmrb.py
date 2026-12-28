"""Read the shifts that BMRB's authors assigned to atoms, from an entry's NMR-STAR file and its molfile."""

from __future__ import annotations

import re
import zipfile
from collections import defaultdict

from rdkit import Chem

from app.modules.hose.assignments import Assigned, place, read_block

SHIFTS = "_Atom_chem_shift.Val"
DSS_ABOVE_TMS = 2.66  # ppm by which 13C shifts on the DSS scale are higher; see dataset review
SAME = {"13C": 0.5, "1H": 0.05}  # ppm; atoms of an ambiguous set may be exchanged without harm if their shifts are this close
CERTAIN = {"1", "2", "3"}  # unique, or between geminal or symmetry-related atoms
NUCLEI = {("C", "13"): "13C", ("H", "1"): "1H"}
TOKEN = re.compile(r"'(?:[^'\n]|'(?=\S))*'|\"(?:[^\"\n]|\"(?=\S))*\"|\S+")
LOOP = re.compile(r"^\s*loop_\s*\n(.*?)^\s*stop_", re.M | re.S)
FRAME = re.compile(r"^save_\S+[ \t]*\n(.*?)^save_[ \t]*$", re.M | re.S)


def entry_files(archive: zipfile.ZipFile) -> dict[str, str]:
    """The NMR-STAR file of an entry with assigned shifts, behind its molfile, as read_entry wants it."""
    names = {n.rsplit(".", 1)[-1].lower(): n for n in archive.namelist()}
    if not {"mol", "str"} <= set(names):
        return {}
    molfile, star = (archive.read(names[kind]).decode("utf-8", "replace") for kind in ("mol", "str"))
    return {names["str"]: f"{molfile}\n{star}"} if SHIFTS in star else {}


def loops(text: str) -> dict[str, list[dict[str, str]]]:
    """The tables of a saveframe by category."""
    found = defaultdict(list)
    for m in LOOP.finditer(text):
        tokens = [t[1:-1] if t[0] in "'\"" and len(t) > 1 else t for t in TOKEN.findall(m[1])]
        size = next((n for n, t in enumerate(tokens) if not re.fullmatch(r"_\w+\.\w+", t)), len(tokens))
        tags, values = [t.split(".")[1] for t in tokens[:size]], tokens[size:]
        if tags and len(values) % size == 0:
            found[tokens[0].split(".")[0]] += [dict(zip(tags, values[i:i + size])) for i in range(0, len(values), size)]
    return found


def value(frame: str, tag: str) -> str:
    m = re.search(rf"^\s*{re.escape(tag)}\s+(\S+)", frame, re.M)
    return m[1] if m else ""


def interchangeable(tables: dict[str, list[dict]]) -> set[str]:
    """The ids of the shifts in ambiguous sets whose members have about the same shift."""
    rows = {r["ID"]: r for r in tables["_Atom_chem_shift"]}
    sets = defaultdict(set)
    for r in tables["_Ambiguous_atom_chem_shift"]:
        if r.get("Atom_chem_shift_ID") in rows:
            sets[r["Ambiguous_shift_set_ID"]].add(r["Atom_chem_shift_ID"])
    fine = set()
    for ids in sets.values():
        nuclei = {NUCLEI.get((rows[i]["Atom_type"], rows[i]["Atom_isotope_number"])) for i in ids}
        try:
            values = [float(rows[i]["Val"]) for i in ids]
        except ValueError:
            continue
        if len(nuclei) == 1 and None not in nuclei and max(values) - min(values) <= SAME[nuclei.pop()]:
            fine |= ids
    return fine


def undecided(tables: dict[str, list[dict]]) -> set[str]:
    """Atoms with several different shifts in one list. BMRB repeats every shift that a set of atoms may have for each of them."""
    values = defaultdict(list)
    for r in tables["_Atom_chem_shift"]:
        if nucleus := NUCLEI.get((r["Atom_type"], r["Atom_isotope_number"])):
            try:
                values[nucleus, r["Atom_ID"]].append(float(r["Val"]))
            except ValueError:
                continue
    return {atom for (nucleus, atom), given in values.items() if max(given) - min(given) > SAME[nucleus]}


def numbering(mol: Chem.Mol, atoms: list[dict], bonds: list[dict]) -> dict[str, int]:
    """From the entry's atom names to the atoms of the molfile, if the bonds confirm it; otherwise empty.

    Most molfiles count atoms as the names do (C5 is the fifth atom), older ones in the order of the entry's table.
    """
    drawn = {frozenset((b.GetBeginAtomIdx(), b.GetEndAtomIdx())) for b in mol.GetBonds()}
    by_name = {r["Atom_ID"]: int(m[0]) - 1 for r in atoms if (m := re.search(r"\d+$", r["Atom_ID"]))}
    for numbers in (by_name, {r["Atom_ID"]: n for n, r in enumerate(atoms)}):
        if len(atoms) == mol.GetNumAtoms() == len(numbers) and set(numbers.values()) == set(range(len(atoms))) \
                and all(mol.GetAtomWithIdx(numbers[r["Atom_ID"]]).GetSymbol() == r["Type_symbol"] for r in atoms) \
                and {frozenset((numbers.get(b["Atom_ID_1"]), numbers.get(b["Atom_ID_2"]))) for b in bonds} == drawn:
            return numbers
    return {}


def read_entry(text: str) -> list[Assigned]:
    """`text` is the molfile followed by the NMR-STAR file. Shifts are returned on the TMS scale."""
    block, end, star = text.replace("\r\n", "\n").partition("M  END")
    mol = read_block(block + end + "\n")
    if mol is None:
        return []
    atoms, bonds, references, solvents, lists = [], [], {}, defaultdict(list), []
    for frame in FRAME.findall(star):
        tables = loops(frame)
        atoms += tables["_Chem_comp_atom"]
        bonds += tables["_Chem_comp_bond"]
        for r in tables["_Chem_shift_ref"]:
            if r.get("Atom_type") == "C":
                references[value(frame, "_Chem_shift_reference.ID")] = r.get("Mol_common_name", "")
        for r in tables["_Sample_component"]:
            if r.get("Type", "").lower() == "solvent":
                solvents[r.get("Sample_ID", "")].append(r.get("Mol_common_name", ""))
        if tables["_Atom_chem_shift"]:
            lists.append((value(frame, "_Assigned_chem_shift_list.Chem_shift_reference_ID"), tables))
    numbers = numbering(mol, atoms, bonds)
    found = []
    for reference, tables in lists:
        standard = references.get(reference, "")
        step = {"13C": {"DSS": -DSS_ABOVE_TMS, "TMS": 0.0}.get(standard), "1H": 0.0}  # without a standard the scale is unknown
        fine, several, shifts = interchangeable(tables), undecided(tables), []
        for r in tables["_Atom_chem_shift"]:
            nucleus = NUCLEI.get((r["Atom_type"], r["Atom_isotope_number"]))
            if not nucleus or step[nucleus] is None or r["Atom_ID"] not in numbers or r["Atom_ID"] in several \
                    or not (r.get("Ambiguity_code") in CERTAIN or r["ID"] in fine):
                continue
            try:
                shifts.append(place(mol, numbers[r["Atom_ID"]], nucleus == "1H", round(float(r["Val"]) + step[nucleus], 3)))
            except ValueError:
                continue
        samples = {r.get("Sample_ID", "") for r in tables["_Chem_shift_experiment"]}
        solvent = "+".join(dict.fromkeys(s for i in sorted(samples) for s in solvents[i]))
        if shifts := [s for s in shifts if s]:
            found.append(Assigned(mol, solvent, "BMRB", shifts))
    return found
