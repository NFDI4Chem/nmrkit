"""The quick check of one uploaded sample, with shifts that are predicted while it runs."""

from __future__ import annotations

import datetime as dt
import os
import shutil
import tempfile
from pathlib import Path

from rdkit import Chem

from app.modules.dataset.common import UsageError
from app.modules.hose.structures import Numbered, number, overlay
from app.modules.quickcheck.compare import OWN, UNCLEAR, merge_peaks
from app.modules.quickcheck.peaks import NUCLEI, pick_peaks
from app.modules.quickcheck.run import check_sample, report_of
from app.modules.quickcheck.structure import MAX_HEAVY_ATOMS, Structure, read_structure


def is_compared(experiment: dict) -> bool:
    """Whether the check uses it: a 1D spectrum of 13C or 1H, or one that does not say what it is."""
    nuclei = experiment["nuclei"]
    return experiment["dimension"] < 2 and (not nuclei or nuclei[0] in NUCLEI)


def peaks_of(folder: Path, experiments: list[dict], command: list[str]) -> dict:
    """The peaks of the 1D spectra, picked as for the dataset."""
    names = {e["name"] for e in experiments}
    # Bruker's JCAMP-DX exports hold the raw signal of 1h.dx in 1h.fid.dx. The processed one counts, as in Bruker folders.
    wanted = [e["name"] for e in experiments if is_compared(e) and not (".fid." in e["name"] and e["name"].replace(".fid.", ".") in names)]
    if not wanted:
        return {"spectra": [], "problems": []}
    with tempfile.TemporaryDirectory(prefix=".reading-", dir=folder.parent) as work:  # on the same disk, so that links do for copies
        sample = Path(work) / "sample"
        sample.mkdir()
        for name in wanted:
            source = folder / name
            if source.is_dir():
                shutil.copytree(source, sample / name, copy_function=os.link)
            else:
                os.link(source, sample / name)
        return pick_peaks(sample, command)


def predictions(structure: Structure, found: dict) -> dict[str, dict[int, dict]]:
    """The answer of hose.predict.spectrum in the form of the quick check: by nucleus and atom of the structure, for 1H by hydrogen."""
    numbered = number(structure.mol)
    if not numbered:
        return {n: {} for n in NUCLEI}
    own, atoms = numbered
    if own.smiles != found["smiles"]:
        mol = Chem.MolFromSmiles(found["smiles"])
        atoms = overlay(structure.mol, Numbered(found["smiles"], mol, [], "")) or {}
    result = {}
    for nucleus in NUCLEI:
        by_number = {}
        for s in found["signals"].get(nucleus, []):
            room = s["within"] if s["within"] is not None else abs(s["high"] - s["low"]) / 2
            value = {"shift": s["shift"], "low": round(s["shift"] - room, 3), "high": round(s["shift"] + room, 3), "spheres": s["spheres"], "hose": s["hose"],
                     "table": round(s.get("table_shift", s["shift"]), 3), "csp5": s.get("csp5_shift")}
            by_number.update(dict.fromkeys(s["atoms"], value))
        carriers = {atom: by_number[n] for atom, n in atoms.items() if n in by_number}
        result[nucleus] = carriers if nucleus == "13C" else {h: carriers[atom] for h, atom in structure.parents.items() if atom in carriers}
    return result


def check(sample: dict, peaks: dict, predict) -> dict:
    """The report, in the form of those in quickcheck/reports/. `predict(smiles, solvent)` gives what hose.predict.spectrum gives."""
    given = sample["structure"]
    structure = read_structure(given["smiles"], given["inchi"], given["inchikey"])
    solvent = next((m.solvent for n in NUCLEI if (m := merge_peaks(peaks["spectra"], n)).peaks), "")
    expected, note = {n: {} for n in NUCLEI}, ""
    if structure is None:
        note = f"The structure cannot be read, or has more than {MAX_HEAVY_ATOMS} atoms besides hydrogen."
    else:
        try:
            expected = predictions(structure, predict(number(structure.mol)[0].smiles, solvent))
        except (KeyError, UsageError, TypeError) as e:
            note = f"No shifts could be predicted: {e.args[0] if isinstance(e, UsageError) else 'the lookup table is missing'}."
    row = {"sample_id": sample["id"], "source": "upload", "compounds_in_sample": "1"}
    result = check_sample(row, peaks, (structure if any(expected.values()) else None, expected), [], "clean", OWN)
    result["notes"] += [note] * bool(note) + [f"nmr-cli: {p}" for p in peaks.get("problems", [])[:3]]
    result.setdefault("verdict", UNCLEAR)
    compound = {"compound_id": "", "name": sample.get("compound") or sample["name"], **{k: given[k] for k in ("formula", "inchikey", "smiles")}}
    return report_of(compound, structure, [result], {"name": "HOSE table and CSP5", "date": dt.date.today().isoformat()})


def scores(report: dict) -> dict:
    """What the list shows of each nucleus."""
    sample = report["samples"][0]
    return {n: {"score": r.get("score"), "verdict": r["verdict"], "found": sum(s["observed"] is not None for s in r["signals"]), "expected": len(r["signals"])}
            for n in NUCLEI if (r := sample.get(n))}
