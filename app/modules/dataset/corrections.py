"""Reviewed corrections to labels and files, applied by every run.

They live beside the data, in original/_sources/<collection>/corrections.json, because they name
compounds: {"samples": {"<id>": {...}}}. original/<id>/ itself is never changed.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from app.modules.dataset import jeol
from app.modules.dataset.common import Blocked, UsageError, norm, read_text
from app.modules.dataset.spectra import move_scale, solvent_offsets

INDEX_KEYS = {"compound_name", "cas", "smiles", "note", "review"}
BUILD_KEYS = {"exclude", "solvent", "solvents", "rereference", "withhold"}


def load_corrections(root: Path, known: set[str], rules: dict) -> dict[str, dict]:
    found: dict[str, dict] = {}
    for path in sorted((root / "original" / "_sources").glob("*/corrections.json")):
        where = f"{path.parent.name}/corrections.json"
        try:
            samples = json.loads(path.read_text(encoding="utf-8"))["samples"]
        except (ValueError, KeyError, TypeError):
            raise UsageError(f'{where}: expected {{"samples": {{id: corrections}}}}')
        for sid, fix in samples.items():
            unknown = set(fix) - INDEX_KEYS - BUILD_KEYS
            if unknown:
                raise UsageError(f"{where}: {sid}: unknown {', '.join(sorted(unknown))}")
            if sid not in known or sid in found:
                raise UsageError(f"{where}: {sid} is " + ("corrected twice" if sid in found else "not in index.csv"))
            if not isinstance(fix.get("exclude", []), list):
                raise UsageError(f"{where}: {sid}: exclude must be a list of paths")
            if "solvent" in fix and norm(fix["solvent"]) not in rules["_solvents"]:
                raise UsageError(f"{where}: {sid}: solvent is not in rules.json")
            single = fix.get("solvents", {})
            if not isinstance(single, dict) or any(norm(s) not in rules["_solvents"] for s in single.values()):
                raise UsageError(f"{where}: {sid}: solvents must be {{experiment: solvent of rules.json}}")
            if fix.get("rereference") and norm(fix.get("solvent", "")) != "cdcl3":
                raise UsageError(f"{where}: {sid}: rereference needs solvent CDCl3")
            found[sid] = fix
    return found


def fingerprint(fix: dict) -> str:
    """Recorded in the index, so that a changed correction rebuilds the sample."""
    return hashlib.sha256(json.dumps(fix, sort_keys=True).encode()).hexdigest()[:8] if fix else ""


def index_changes(fix: dict) -> dict[str, str]:
    changes = {k: fix[k] for k in ("compound_name", "cas", "note", "review") if k in fix}
    if "compound_name" in fix:
        changes.setdefault("review", "")  # someone has looked at it
    if "smiles" in fix:
        changes.update(structure(fix["smiles"]))
    return changes


def structure(smiles: str) -> dict[str, str]:
    if not smiles:
        return dict.fromkeys(("smiles", "inchi", "inchikey", "formula"), "")
    try:
        from rdkit import Chem
        from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    except ImportError:
        raise UsageError("corrections with a SMILES need RDKit")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise UsageError("corrections.json holds a SMILES that RDKit cannot read")
    return {"smiles": Chem.MolToSmiles(mol), "inchi": Chem.MolToInchi(mol), "inchikey": Chem.MolToInchiKey(mol),
            "formula": "; ".join(CalcMolFormula(m) for m in Chem.GetMolFrags(mol, asMols=True))}


class Exclusions:
    """Source paths to leave out: files or folders, 'a.zip: path' for something inside a zip."""

    def __init__(self, fix: dict) -> None:
        self.paths = [p.rstrip("/") for p in fix.get("exclude", [])]
        self.used: set[str] = set()

    def __call__(self, shown: str) -> bool:
        hits = {p for p in self.paths if shown == p or shown.startswith((p + "/", p + ": "))}
        self.used |= hits
        return bool(hits)

    def unused(self) -> int:
        return len(set(self.paths) - self.used)


def label_solvent(path: Path, name: str) -> None:
    """Write the solvent into one file of a clean copy: acqus, .jdf or .jdx."""
    if path.suffix == ".jdf":
        path.write_bytes(jeol.with_solvent(path.read_bytes(), name))
        return
    text = read_text(path)
    if path.suffix == ".jdx":
        text = re.sub(r"(?m)^##\.SOLVENT NAME= .*$", f"##.SOLVENT NAME= {name}", text)
    else:
        text, found = re.subn(r"(?m)^##\$SOLVENT= .*$", f"##$SOLVENT= <{name}>", text)
        if not found:  # an unknown solvent was left out
            text = text.replace("##END=", f"##$SOLVENT= <{name}>\n##END=")
    path.write_text(text, encoding="utf-8")


def correct_solvent(folder: Path, fix: dict, rules: dict, notes: list[str]) -> dict[str, float]:
    """Write the real solvent into a finished copy, and move its shift scale if asked. Returns the ppm added.

    `solvent` counts for the whole sample, `solvents` for single experiments ({"2": ..., "jeol/1.jdf": ...}),
    because the spectra of one sample are not always measured in the same solvent.
    """
    offsets = {}
    if "solvent" in fix:
        name = rules["_solvents"][norm(fix["solvent"])]
        offsets = solvent_offsets(folder) if fix.get("rereference") else {}
        for path in [*folder.glob("*/acqus"), *folder.glob("jcamp/*.jdx"), *folder.glob("jeol/*.jdf")]:
            label_solvent(path, name)
            if offsets and path.name == "acqus":
                move_scale(path.parent, offsets)
            elif offsets:
                notes.append("JCAMP and JEOL files keep their own shift scale")
        if any(folder.glob("*/procpar")):
            notes.append("Varian files keep their own solvent label")
    for experiment, solvent in fix.get("solvents", {}).items():
        path = folder / experiment
        path = path / "acqus" if path.is_dir() else path
        if not path.is_file():
            raise Blocked(f"no experiment {experiment} whose solvent could be corrected")
        label_solvent(path, rules["_solvents"][norm(solvent)])
    return {k: round(v, 4) for k, v in offsets.items()}
