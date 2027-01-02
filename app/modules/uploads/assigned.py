"""Which peak belongs to which atom in an uploaded sample: read from files that came with it, or given by the person in the browser.

Each sample has one file, assigned/<sample>.json in the upload, in the form of those that the browser keeps for the dataset
(see compound_assignments.py). Atoms count from 1 in the molfile of that file. Nothing of it goes into the dataset.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

from rdkit import Chem

from app.modules import compound_assignments
from app.modules.compound_assignments import NUCLEI
from app.modules.dataset import mnova
from app.modules.hose.assignments import place, read_sdf
from app.modules.uploads.common import Changed
from app.modules.uploads.structures import molfile

READABLE = {".sdf", ".sd", ".mnova"}
YOU = "you"
log = logging.getLogger(__name__)


def file_of(folder: Path, sid: str) -> Path:
    return folder / "assigned" / f"{sid}.json"


def load(folder: Path, sid: str) -> dict:
    try:
        return json.loads(file_of(folder, sid).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}


def store(folder: Path, sid: str, found: dict) -> None:
    file = file_of(folder, sid)
    file.parent.mkdir(exist_ok=True)
    fresh = file.with_suffix(".new")
    fresh.write_text(json.dumps(found, ensure_ascii=False), encoding="utf-8")
    fresh.replace(file)


# From files

def heavy(mol: Chem.Mol) -> tuple[str, dict[int, int]]:
    """The molfile without drawn hydrogens, and the new number of each atom, from 0 to from 1."""
    for atom in mol.GetAtoms():
        atom.SetIntProp("was", atom.GetIdx())
    light = Chem.RemoveHs(mol)
    return Chem.MolToMolBlock(light), {a.GetIntProp("was"): a.GetIdx() + 1 for a in light.GetAtoms()}


def in_file(name: str, data: bytes) -> list[tuple[Chem.Mol, list[tuple[int, str, float]]]]:
    """The structures of a file with the shifts (atom from 0, nucleus, ppm) that were assigned to them."""
    if PurePosixPath(name).suffix.lower() != ".mnova":
        return [(a.mol, a.shifts) for a in read_sdf(data.decode("utf-8", "replace"))]
    found = []
    for molecule in mnova.read(data)["molecules"]:
        mol = None if molecule["error"] else Chem.MolFromMolBlock(molecule["molfile"], removeHs=False)
        if mol is not None:
            shifts = [place(mol, a["index"], entry["hydrogen"] > 0, s["value"]) for a in molecule["atoms"] for entry in a["entries"] for s in entry["shifts"]]
            found.append((mol, [s for s in shifts if s]))
    return [(mol, shifts) for mol, shifts in found if shifts]


def spectrum_for(experiments: list[dict], nucleus: str) -> str:
    """The plain 1D spectrum of a nucleus, or else another 1D one, for example a DEPT."""
    those = [e for e in experiments if e["nuclei"] == [nucleus] and e["dimension"] < 2 and ".fid." not in e["name"].lower()]
    plain = [e for e in those if not any(word in f"{e['pulse']} {e['name']}".lower() for word in ("dept", "apt", "jmod"))]
    return next((e["name"] for e in [*plain, *those]), "")


def in_files(place: Path, extras: list[dict]) -> list[tuple[str, list]]:
    """What in_file gives for each file of a sample that has assignments."""
    found = []
    for x in extras:
        if PurePosixPath(x["name"]).suffix.lower() in READABLE:
            try:
                given = in_file(x["name"], (place / x["name"]).read_bytes())
            except Exception:  # whatever a damaged file does to a reader
                log.warning("cannot read assignments in an uploaded file", exc_info=True)
                continue
            if given:
                found.append((x["name"], given))
    return found


def equivalent(block: str) -> list[set[int]]:
    """Atoms, from 1, that always have the same shift: in one aromatic ring, or the three groups on one carbon as in tert-butyl.

    Others that only the drawing tells apart can differ in space, for example the E and Z methyl of a prenyl group.
    """
    mol = Chem.MolFromMolBlock(block)
    groups = compound_assignments.symmetry(block)
    rings = [(2, [n for n in ring if mol.GetAtomWithIdx(n).GetIsAromatic()]) for ring in mol.GetRingInfo().AtomRings()]
    centres = [(3, [n.GetIdx() for n in a.GetNeighbors()]) for a in mol.GetAtoms() if a.GetDegree() == 4]
    found = []
    for least, those in rings + centres:
        alike: dict[int, set[int]] = defaultdict(set)
        for n in those:
            alike[groups[n]].add(n + 1)
        found += [s for s in alike.values() if len(s) >= least]
    return found


def with_equivalent(atoms: dict[tuple[str, float], set[int]], block: str) -> dict[tuple[str, float], set[int]]:
    """Adds the equivalent atoms where a file names only one of them, for example one ortho carbon of a phenyl ring, and the others have no shift of their own."""
    same = equivalent(block)
    given = Counter((nucleus, n) for (nucleus, _), those in atoms.items() for n in those)
    return {(nucleus, ppm): those.union(*(s for s in same if s & those and not any(given[nucleus, n] for n in s - those))) for (nucleus, ppm), those in atoms.items()}


def take_in(folder: Path, sample: dict, name: str, given: list) -> bool:
    """Keeps the assignments of a file for a sample. False if there are none for its structure."""
    wanted = (sample["structure"] or {}).get("inchikey")
    for mol, shifts in given:
        block, numbers = heavy(mol)
        if wanted and compound_assignments.key_of(Chem.MolFromMolBlock(block)) != wanted:
            continue
        atoms: dict[tuple[str, float], set[int]] = defaultdict(set)
        for atom, nucleus, ppm in shifts:
            atoms[nucleus, round(ppm, 3)].add(numbers[atom])
        at = dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds")
        spectra = {nucleus: spectrum_for(sample["experiments"], nucleus) for nucleus in NUCLEI}
        rows = [{"spectrum": spectra[nucleus], "nucleus": nucleus, "shift": ppm, "atoms": sorted(those), "confirms": "", "at": at}
                for (nucleus, ppm), those in sorted(with_equivalent(atoms, block).items()) if spectra[nucleus]]
        if rows:
            store(folder, sample["id"], {"format": 1, "updated": at, "from": PurePosixPath(name).name, "molfile": block, "assignments": rows})
            return True
    return False


# From the person

def shown(folder: Path, sample: dict, block: str) -> list[dict]:
    """For the page, with the atoms from 0 in the molfile that it draws."""
    stored = load(folder, sample["id"])
    if not stored.get("assignments") or not block:
        return []
    there = {e["name"] for e in sample["experiments"]}
    rows = [a for a in stored["assignments"] if a["spectrum"] in there]
    return [{**u, "from": stored["from"]} for u in compound_assignments.of_users([{**stored, "assignments": rows, "sample_id": sample["id"], "person": YOU}], block, {})]


def save(folder: Path, sample: dict, updated: str, block: str, given: list[dict]) -> str:
    """Replaces the assignments of a sample. `updated` is the version that the person started from. Gives the new one."""
    old = load(folder, sample["id"])
    if old.get("updated", "") != updated:
        raise Changed("The assignments were changed in another window. Reload the page.")
    if not sample["structure"] or compound_assignments.to_current({"molfile": block}, molfile(sample["structure"]["smiles"])) is None:
        raise Changed("The structure has changed in the meantime. Reload the page.")
    there = {e["name"] for e in sample["experiments"]}
    at = dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds")
    rows = []
    for a in given:
        atoms = sorted({n + 1 for n in a["atoms"]})
        if problem := compound_assignments.problem_with(block, a["nucleus"], atoms):
            raise Changed(problem)
        if a["spectrum"] not in there:
            raise Changed(f"The experiment {a['spectrum']} is not in this sample any more")
        rows.append({**a, "atoms": atoms, "at": at})
    store(folder, sample["id"], {"format": 1, "updated": at, "from": YOU, "molfile": block, "assignments": rows})
    return at


def pack_up(folder: Path, sid: str, e: dict) -> None:
    """Takes the assignments of an experiment that leaves a sample along with it."""
    stored = load(folder, sid)
    own = [a for a in stored.get("assignments", []) if a["spectrum"] == e["name"]]
    if own:
        e["peaks"] = {"from": stored["from"], "molfile": stored["molfile"], "assignments": own}
        store(folder, sid, {**stored, "assignments": [a for a in stored["assignments"] if a["spectrum"] != e["name"]]})


def settle(folder: Path, sample: dict, e: dict) -> None:
    """Puts them into the sample where the experiment is now, under its name there, if that has the same structure. Otherwise they stay with the experiment."""
    if "peaks" not in e or not sample["structure"]:
        return
    own, stored = e["peaks"], load(folder, sample["id"])
    block = stored["molfile"] if stored.get("assignments") else molfile(sample["structure"]["smiles"])
    numbers = compound_assignments.to_current(own, block)
    if not numbers or compound_assignments.to_current({"molfile": block}, molfile(sample["structure"]["smiles"])) is None:
        return
    del e["peaks"]
    rows = [{**a, "spectrum": e["name"], "atoms": sorted(numbers[n] for n in a["atoms"])} for a in own["assignments"]]
    store(folder, sample["id"], {"format": 1, "updated": dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds"), "from": stored.get("from") or own["from"],
                                 "molfile": block, "assignments": [*stored.get("assignments", []), *rows]})


def renamed(folder: Path, sid: str, old: str, new: str) -> None:
    stored = load(folder, sid)
    if stored:
        store(folder, sid, {**stored, "assignments": [{**a, "spectrum": new if a["spectrum"] == old else a["spectrum"]} for a in stored["assignments"]]})


# What is known

def current(folder: Path, sample: dict) -> list[dict]:
    """The assigned peaks of the sample's structure as it is now, with the atoms from 1 in structures.molfile."""
    stored = load(folder, sample["id"])
    if not stored.get("assignments") or not sample["structure"]:
        return []
    numbers = compound_assignments.to_current(stored, molfile(sample["structure"]["smiles"]))
    there = {e["name"] for e in sample["experiments"]}
    return [{**a, "atoms": sorted(numbers[n] for n in a["atoms"])} for a in stored["assignments"] if numbers and a["atoms"] and a["spectrum"] in there]


def summary(folder: Path, sample: dict) -> dict:
    """For each nucleus with a 1D spectrum how many carbon atoms have an assigned shift, of how many that could."""
    if not sample["structure"]:
        return {}
    mol = Chem.MolFromMolBlock(molfile(sample["structure"]["smiles"]))
    carbons = {a.GetIdx() + 1: a.GetTotalNumHs() for a in mol.GetAtoms() if a.GetSymbol() == "C"}
    could = {"13C": set(carbons), "1H": {n for n, hydrogens in carbons.items() if hydrogens}}
    rows = current(folder, sample)
    return {nucleus: [len({n for a in rows if a["nucleus"] == nucleus for n in a["atoms"]} & could[nucleus]), len(could[nucleus])]
            for nucleus in NUCLEI if could[nucleus] and spectrum_for(sample["experiments"], nucleus)}


# For nmrXiv

def atom_names(a: dict) -> list[str]:
    return [f"{'H' if a['nucleus'] == '1H' else ''}{n}" for n in a["atoms"]]


def peaks_of(rows: list[dict], experiment: str) -> list[dict]:
    """In the form of nmrXiv's table of assignments. The atoms are named with their number in the structure file: C3, or H3 for the hydrogens there."""
    letter = {"13C": "C", "1H": "H"}
    return [{"atom": ", ".join(f"{letter[a['nucleus']]}{n}" for n in a["atoms"])[:64], "peak": a["shift"], "label": ""} for a in rows if a["spectrum"] == experiment]


def nmredata(sample: dict, rows: list[dict], there: dict[str, str]) -> str:
    """The assignments as an NMReDATA file. `there` has the name of each experiment in the zip."""
    labels = [(f"s{n}", a) for n, a in enumerate(sorted(rows, key=lambda a: (a["nucleus"], -a["shift"])), 1)]
    solvent = next((e["solvent"] for e in sample["experiments"] if e["solvent"]), "")
    tags = {"VERSION": ["1.1"], "LEVEL": ["0"], **({"SOLVENT": [solvent]} if solvent else {}), "SMILES": [sample["structure"]["smiles"]], "INCHI": [sample["structure"]["inchi"]],
            "ASSIGNMENT": [", ".join([label, f"{a['shift']:.4f}", *atom_names(a)]) for label, a in labels]}
    for count, name in enumerate(dict.fromkeys(a["spectrum"] for _, a in labels)):
        own = [(label, a) for label, a in labels if a["spectrum"] == name]
        title = f"1D_{own[0][1]['nucleus']}"
        tags[f"{title}#{count + 1}" if title in tags else title] = [f"Spectrum_Location=file:./{there[name]}", *(f"{a['shift']:.4f}, L={label}" for label, a in own)]
    return molfile(sample["structure"]["smiles"]) + "".join(f">  <NMREDATA_{name}>\n" + "".join(f"{line}\\\n" for line in lines) + "\n" for name, lines in tags.items()) + "$$$$\n"


class Assigning:
    """A part of batches.Uploads."""

    def assign(self, person: str, batch: str, sid: str, updated: str, block: str, given: list[dict]) -> dict:
        folder = self.folder(person, batch)
        with self.lock:
            b = self._load(folder)
            s = self._open(b, sid)
            made = save(folder, s, updated, block, given)
            s["assigned"] = summary(folder, s)
            self._save(folder, b)
        return {"updated": made}

    def assignments(self, person: str, batch: str, sid: str, block: str) -> list[dict]:
        folder = self.folder(person, batch)
        return shown(folder, self._sample(self._load(folder), sid), block)
