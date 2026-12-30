"""Read shifts that people assigned to atoms, from the structure files they come with.

Two kinds of SDF are read: NMReData, and the table of shifts per atom that MestReNova exports
(CHEMICAL_SHIFTS.13C and .1H). MestReNova's own .mnova files are read by `dataset mnova`, see mnova.py.
A 1H shift is given to the carbon that carries the hydrogen; which of two CH2 hydrogens it is gets lost.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from rdkit import Chem

FIELD = re.compile(r"^>.*?<([^>]+)>[^\n]*\n(.*?)(?=^>|\Z)", re.M | re.S)
MNOVA_LINE = re.compile(r"(\d+)(?:[a-z]+|'+)?\s*,\s*(-?\d+(?:\.\d+)?)\b")
NMREDATA_ATOM = re.compile(r"(H?)(\d+)[a-z']*")
LIMITS = {"13C": (-60.0, 300.0), "1H": (-30.0, 30.0)}
CALCULATED = ("NMRProgram", "NMRMethod")
AUTO = "auto assignment"


@dataclass
class Assigned:
    mol: Chem.Mol  # as drawn
    solvent: str
    kind: str
    shifts: list[tuple[int, str, float]] = field(default_factory=list)  # heavy atom as drawn from 0, nucleus, ppm


def records(text: str):
    """The molfile and the data fields of each entry of an SDF."""
    for entry in re.split(r"^\$\$\$\$.*\n?", text.replace("\r\n", "\n"), flags=re.M):
        block, end, rest = entry.partition("M  END")
        if end:
            yield block + end + "\n", {name: value.strip() for name, value in FIELD.findall(rest)}


def place(mol: Chem.Mol, atom: int, hydrogen: bool, ppm: float) -> tuple[int, str, float] | None:
    """Put a shift on a carbon. Everything else is left out."""
    if not 0 <= atom < mol.GetNumAtoms():
        return None
    a = mol.GetAtomWithIdx(atom)
    if a.GetAtomicNum() == 1:
        if not a.GetNeighbors():
            return None
        a, hydrogen = a.GetNeighbors()[0], True
    nucleus = "1H" if hydrogen else "13C"
    low, high = LIMITS[nucleus]
    if a.GetAtomicNum() != 6 or not low <= ppm <= high or hydrogen and not a.GetTotalNumHs(includeNeighbors=True):
        return None
    return a.GetIdx(), nucleus, ppm


def read_block(block: str) -> Chem.Mol | None:
    try:
        return Chem.MolFromMolBlock(block, removeHs=False)
    except RuntimeError:
        return None


def nmredata(mol: Chem.Mol, value: str):
    for line in value.replace("\\", "\n").split("\n"):
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue  # a label without an atom
        try:
            ppm = float(parts[1])
        except ValueError:
            continue  # a range
        if len(set(parts[2:])) < len(parts[2:]):
            continue  # some programs write the carbon once for each of its hydrogens; then the shift is not the carbon's
        for atom in parts[2:]:
            if m := NMREDATA_ATOM.fullmatch(atom):
                yield place(mol, int(m[2]) - 1, bool(m[1]), ppm)


def read_sdf(text: str) -> list[Assigned]:
    """The assigned spectra in an SDF from a sample folder."""
    found = []
    for block, data in records(text):
        if not any(k == "NMREDATA_ASSIGNMENT" or k.startswith("CHEMICAL_SHIFTS.") for k in data):
            continue
        mol = read_block(block)
        if mol is None:
            continue
        shifts = list(nmredata(mol, data.get("NMREDATA_ASSIGNMENT", "")))
        kind = "NMReData"
        if not any(shifts):
            kind = "MestReNova export"
            for nucleus in LIMITS:
                shifts += [place(mol, int(atom) - 1, nucleus == "1H", float(ppm))
                           for line in data.get(f"CHEMICAL_SHIFTS.{nucleus}", "").split("\n")
                           if (m := MNOVA_LINE.match(line.strip())) for atom, ppm in [m.groups()]]
        solvent = (data.get("NMREDATA_SOLVENT") or data.get("SOLVENT") or "").strip("\\ \n")
        shifts = [s for s in shifts if s]
        if shifts:
            found.append(Assigned(mol, solvent, kind, shifts))
    return found


def per_spectrum(value: str) -> dict[str, str]:
    """Split "0:CDCl3 1:Unreported" by the number of the spectrum."""
    parts = re.split(r"(?:^|\s)(\d+):", value)
    return dict(zip(parts[1::2], (p.strip() for p in parts[2::2])))


def nmrshiftdb2_entry(block: str, data: dict[str, str]) -> list[Assigned]:
    """The measured, assigned 13C and 1H spectra of one entry of nmrshiftdb2withsignals.sd."""
    calculated = {n for name in CALCULATED for n in per_spectrum(data.get(name, ""))}
    methods, solvents = per_spectrum(data.get("Assignment Method", "")), per_spectrum(data.get("Solvent", ""))
    wanted = [(m[1], m[2], value) for name, value in data.items() if (m := re.fullmatch(r"Spectrum (13C|1H) (\d+)", name))
              and m[2] not in calculated and AUTO not in methods.get(m[2], "")]
    mol = read_block(block) if wanted else None
    if mol is None:
        return []
    found = []
    for nucleus, n, value in wanted:
        shifts = []
        for signal in value.split("|"):
            parts = signal.strip().split(";")
            try:
                shifts.append(place(mol, int(parts[2]), nucleus == "1H", float(parts[0])))
            except (IndexError, ValueError):
                continue
        solvent = solvents.get(n, "")
        found.append(Assigned(mol, "" if solvent in {"Unreported", "Unknown"} else solvent, "nmrshiftdb2",
                              [s for s in shifts if s]))
    return [f for f in found if f.shifts]
