"""Which structure belongs to which sample: from a table, from a file beside the spectra, or drawn in the browser."""

from __future__ import annotations

import csv
import io
import re
from pathlib import PurePosixPath

from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

FOLDER = re.compile(r"^(folder|sample|directory|file|probe|ordner)( ?name| ?id)?$", re.I)
STRUCTURE = re.compile(r"^(smiles|inchi|structure|canonical smiles|isomeric smiles)$", re.I)
NAME = re.compile(r"^(name|compound|compound name|title)$", re.I)


def structure(text: str = "", mol: Chem.Mol | None = None, origin: str = "") -> dict | None:
    """The keys of a structure from SMILES, InChI or an RDKit molecule. None if it cannot be read."""
    text = text.strip()
    if mol is None and text:
        mol = Chem.MolFromInchi(text) if text.startswith("InChI=") else Chem.MolFromSmiles(text)
    if mol is None or not mol.GetNumAtoms():
        return None
    try:
        mol = Chem.RemoveHs(mol)
        smiles = Chem.MolToSmiles(mol)
        inchi = Chem.MolToInchi(mol)
        key = Chem.InchiToInchiKey(inchi) if inchi else ""
        if not key:
            return None
        return {"smiles": smiles, "inchi": inchi, "inchikey": key, "formula": CalcMolFormula(mol), "from": origin}
    except Exception:  # RDKit has many kinds for a structure that is not one
        return None


def molfile(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    rdDepictor.Compute2DCoords(mol)
    return Chem.MolToMolBlock(mol)


def of_file(name: str, data: bytes) -> list[tuple[str, dict]]:
    """The structures of a .mol or .sdf file, each with its title."""
    text = data.decode("utf-8", "replace").replace("\r\n", "\n")
    blocks = [b.removeprefix("\n") if n else b for n, b in enumerate(text.split("$$$$")) if b.strip()]
    found = []
    for block in blocks[:200]:
        mol = Chem.MolFromMolBlock(block)
        if mol is not None and mol.GetNumConformers() and mol.GetConformer().Is3D():
            Chem.AssignStereochemistryFrom3D(mol)
        if made := structure(mol=mol, origin=PurePosixPath(name).name):
            found.append((block.split("\n", 1)[0].strip(), made))
    return found


def of_table(text: str, origin: str = "the table") -> tuple[list[dict], list[str]]:
    """The rows of a table with a folder and a structure, and what could not be read. Without a header the first column is the folder, the second the structure."""
    lines = [line for line in text.lstrip("\ufeff").splitlines() if line.strip()]
    if not lines:
        return [], []
    split = max("\t;,", key=lines[0].count)
    rows = list(csv.reader(io.StringIO("\n".join(lines)), delimiter=split)) if split in lines[0] else [line.split(None, 1) for line in lines]
    rows = [[cell.strip() for cell in row] for row in rows]

    def column(pattern: re.Pattern) -> int | None:
        return next((n for n, cell in enumerate(rows[0]) if pattern.match(cell)), None)

    folder, struct, name = column(FOLDER), column(STRUCTURE), column(NAME)
    if struct is None:  # no header
        folder, struct, name = 0, 1, 2
    else:
        rows = rows[1:]
        if folder is None:
            folder, name = name, None
    if folder is None:
        return [], [f"In {origin} no column names the folders."]
    found, problems = [], []
    for row in rows:
        cell = dict(enumerate(row))
        if not cell.get(folder) or not cell.get(struct):
            continue
        if made := structure(cell[struct], origin=origin):
            found.append({"folder": cell[folder], "structure": made, "name": cell.get(name, "") if name is not None else ""})
        else:
            problems.append(f"{cell[folder]}: the structure cannot be read.")
    return found, problems


def plain(name: str) -> str:
    return re.sub(r"[\s_\-]+", " ", name).strip().lower()


def meant(sample: dict, name: str) -> bool:
    """Whether a table means this sample: by its name, its folder, or the whole path of it."""
    folder = sample["folder"]
    return plain(name.strip("/")) in {plain(sample["name"]), plain(folder), plain(PurePosixPath(folder).name)} - {""}


def add(sample: dict, made: dict) -> None:
    """Another structure for a sample. If it is not the one that the sample has, nobody but the person can tell which is right."""
    known = sample["structures"]
    if all(s["inchikey"] != made["inchikey"] for s in known):
        known.append(made)
    sample["structure"] = known[0] if len(known) == 1 else None


def assign(samples: list[dict], notes: dict[str, bytes]) -> list[str]:
    """Gives the samples the structures of the tables and files that were sent along. Gives what a person should know."""
    problems = []

    def rank(note: tuple[str, bytes]) -> tuple[bool, int]:
        """The same structure is often there several times. The drawing itself goes first, then files in subfolders, and exports last."""
        path = PurePosixPath(note[0])
        return "nmredata" in path.name.lower(), len(path.parts)

    for place, data in sorted(notes.items(), key=rank):
        path = PurePosixPath(place)
        if path.suffix.lower() in {".csv", ".tsv"}:
            text = data.decode("utf-8-sig", "replace")
            if re.search(r"smiles|inchi", text[:2000], re.I):
                rows, wrong = of_table(text, path.name)
                problems += wrong + use(samples, rows)
            continue
        found = of_file(place, data)
        inside = [s for s in samples if s["folder"] and (path.parent == PurePosixPath(s["folder"]) or PurePosixPath(s["folder"]) in path.parents)]
        if not found:
            problems.append(f"{path.name}: the structure cannot be read.")
        elif inside:
            for _, made in found:
                add(inside[0], made)
        else:  # beside the samples: only its name can tell
            for title, made in found:
                for s in samples:
                    if meant(s, path.stem) and len(found) == 1 or title and meant(s, title):
                        add(s, made)
    return problems


def use(samples: list[dict], rows: list[dict]) -> list[str]:
    problems = []
    for row in rows:
        those = [s for s in samples if meant(s, row["folder"])]
        if len(those) != 1:
            problems.append(f"{row['folder']}: {'no sample has' if not those else 'several samples have'} this name.")
            continue
        add(those[0], row["structure"])
        if row["name"]:
            those[0]["compound"] = row["name"]
    return problems
