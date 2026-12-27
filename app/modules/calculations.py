"""DFT calculations of a compound's shifts and geometry, run by Nutmeg (qm-nmr-calc) and kept in the dataset.

Calculated shifts are not measured data. They are stored in calculated/nutmeg/<compound id>/<solvent>-<method>.json,
one file for each solvent and method, and never among the spectra, the bags or the anonymised samples.

A file is written when a job is submitted, and again with the results when Nutmeg has finished. The atoms of a file
count from 0: first those of its SMILES, in the order in which they are written there, then the hydrogens, as RDKit's AddHs adds them.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import urllib.error
import urllib.request
from collections import defaultdict
from typing import Optional

from rdkit import Chem
from rdkit.Chem import rdDepictor

from app.modules.dataset.common import UsageError
from app.modules.shift_prediction import with_hydrogens

FOLDER = "calculated/nutmeg"
# Nutmeg's names, and those that the app gives to the same solvents
SOLVENTS = {"chcl3": "CDCl3", "dmso": "DMSO-d6", "methanol": "CD3OD", "water": "D2O", "acetone": "Acetone-d6", "benzene": "C6D6",
            "pyridine": "Pyridine-d5", "thf": "THF-d8", "toluene": "Toluene-d8", "dcm": "CD2Cl2", "acetonitrile": "CD3CN", "dmf": "DMF-d7"}
# PBE0 comes first because only it optimises the geometry in the solvent. Nutmeg's B3LYP does that in the gas phase.
METHODS = {"pbe0": "PBE0, geometry in the solvent", "b3lyp": "B3LYP, geometry in the gas phase"}
HEAVIEST = 36  # Kr: the basis sets do not go further
NUCLEI = {"1H": "h1_shifts", "13C": "c13_shifts"}
UNFINISHED = "submitted"
TIMEOUT = 30  # seconds
LONGEST = 50_000_000  # bytes in an answer


class NutmegError(Exception):
    """What Nutmeg said, or that it did not answer. `status` is its HTTP status, 0 without an answer."""

    def __init__(self, message: str, status: int = 0):
        super().__init__(message)
        self.status = status


class Nutmeg:
    def __init__(self, url: str, token: str, target: str = ""):
        self.url, self.token, self.target = url.rstrip("/"), token, target

    def ask(self, path: str, body: Optional[dict] = None) -> bytes:
        request = urllib.request.Request(f"{self.url}/api/v1/jobs{path}", None if body is None else json.dumps(body).encode(),
                                         {"Authorization": f"Bearer {self.token}", "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT) as answer:
                return answer.read(LONGEST)
        except urllib.error.HTTPError as error:
            raise NutmegError(said(error), error.code) from error
        except OSError as error:  # also a time-out, and what urllib raises when it cannot connect
            raise NutmegError("Nutmeg does not answer") from error

    def json(self, path: str, body: Optional[dict] = None):
        try:
            return json.loads(self.ask(path, body))
        except ValueError as error:
            raise NutmegError("Nutmeg gave an answer that cannot be read") from error

    def place(self) -> dict:
        """Where to run. Never falls back to Nutmeg's own server, which has few cores and is shared with its visitors."""
        found = [t for t in self.json("/targets") if (self.target in (t["value"], t["label"].rsplit(" (", 1)[0]) if self.target else t["value"] != "local")]
        if not found:
            raise NutmegError(f"Nutmeg has no cluster {self.target}" if self.target else "Nutmeg has no cluster for this account")
        for target in found:
            if target["available"]:
                return target
        raise NutmegError(f"The cluster takes no jobs now: {found[0]['label']}")

    def submit(self, smiles: str, solvent: str, method: str, name: str) -> dict:
        body = {"smiles": smiles, "solvent": solvent, "preset": method, "name": name, "execution_target": self.place()["value"]}
        job = self.json("", body)
        if job.get("existing") and canonical(job["input_smiles"]) != canonical(smiles):  # its search is less strict than ours
            job = self.json("", {**body, "force": True})
        return job


def said(error: urllib.error.HTTPError) -> str:
    """The reason in an answer of Nutmeg that reports an error."""
    if error.code in (401, 403):
        return "Nutmeg refused the token of this browser"
    try:
        detail = json.loads(error.read(100_000)).get("detail")
        detail = detail.get("detail") if isinstance(detail, dict) else detail
    except (ValueError, AttributeError):
        detail = None
    return f"Nutmeg: {detail}" if isinstance(detail, str) else f"Nutmeg answered with error {error.code}"


def canonical(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    return Chem.MolToSmiles(mol) if mol else ""


def problem_with(smiles: str) -> str:
    """Why Nutmeg cannot calculate this structure. Empty if it can."""
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        return "There is no structure to calculate"
    if len(Chem.GetMolFrags(mol)) > 1:
        return "Salts and mixtures cannot be calculated"
    if Chem.GetFormalCharge(mol):
        return "Ions cannot be calculated: Nutmeg takes every molecule as neutral"
    if any(a.GetNumRadicalElectrons() for a in mol.GetAtoms()):
        return "Radicals cannot be calculated"
    if heavy := {a.GetSymbol() for a in mol.GetAtoms() if not 0 < a.GetAtomicNum() <= HEAVIEST}:
        return f"The basis set does not cover {', '.join(sorted(heavy))}"
    return ""


def open_stereo(mol: Chem.Mol) -> int:
    """How many stereocentres and double bonds the structure leaves open. The calculation picks one isomer."""
    return sum(s.specified == Chem.StereoSpecified.Unspecified for s in Chem.FindPotentialStereo(mol))


def key_of(cid: str, solvent: str, method: str) -> str:
    return f"{FOLDER}/{cid}/{solvent}-{method}.json"


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def submitted(nutmeg: Nutmeg, cid: str, smiles: str, solvent: str, method: str, person: str) -> dict:
    """Submit a job, and what to store about it."""
    if problem := problem_with(smiles):
        raise UsageError(problem)
    mol = Chem.MolFromSmiles(smiles)
    job = nutmeg.submit(smiles, solvent, method, cid)  # the id, not the name: enough to find the job in Nutmeg
    return {"format": 1, "calculated": True, "compound_id": cid, "smiles": job["input_smiles"], "inchikey": Chem.MolToInchiKey(mol),
            "solvent": solvent, "method": method, "guessed_stereo": open_stereo(mol), "program": "Nutmeg", "service": nutmeg.url,
            "job_id": job["job_id"], "person": person, "submitted": now(), "status": UNFINISHED}


def followed(nutmeg: Nutmeg, record: dict) -> tuple[dict, str]:
    """An unfinished record as it is now, and what the job is doing. A record with another status has to be stored."""
    try:
        job = nutmeg.json(f"/{record['job_id']}")
        if job["status"] == "failed":
            return {**record, "status": "failed", "error": job.get("error_message") or "Nutmeg gave no reason", "finished": now()}, ""
        if job["status"] != "complete":
            return record, doing(job)
        geometry = nutmeg.ask(f"/{record['job_id']}/geometry.sdf").decode()
    except NutmegError as error:
        if error.status == 404:
            return {**record, "status": "failed", "error": "Nutmeg does not have this job or its geometry any more", "finished": now()}, ""
        return record, str(error)
    try:
        return imported(record, job, geometry), ""
    except (KeyError, ValueError) as error:
        return {**record, "status": "failed", "error": f"The results cannot be used: {error}", "finished": now()}, ""


def doing(job: dict) -> str:
    if job["status"] == "queued" or (job["status"] == "cluster_submitted" and job.get("cluster_slurm_status") != "RUNNING"):
        return "Waiting"
    return f"Running: {job['current_step_label']}" if job.get("current_step_label") else "Running"


def imported(record: dict, job: dict, geometry: str) -> dict:
    """The record with the shifts and the optimised geometry."""
    molfile = geometry.split("M  END")[0] + "M  END\n"
    mol = Chem.MolFromMolBlock(molfile, removeHs=False)
    expected = Chem.AddHs(Chem.MolFromSmiles(record["smiles"]))
    if mol is None or not mol.GetNumConformers() or [a.GetSymbol() for a in mol.GetAtoms()] != [a.GetSymbol() for a in expected.GetAtoms()]:
        raise ValueError("the geometry is not that of the structure")
    if any((job[ours] or "") != record[theirs] for ours, theirs in (("solvent", "solvent"), ("preset", "method"))):
        raise ValueError("they are for another solvent or method")
    results = job["nmr_results"]
    shifts = {}
    for nucleus, name in NUCLEI.items():
        shifts[nucleus] = [{"atom": s["index"] - 1, "shift": s["shift"]} for s in results[name]]
        if any(not 0 <= s["atom"] < mol.GetNumAtoms() or mol.GetAtomWithIdx(s["atom"]).GetSymbol() != nucleus.lstrip("0123456789") for s in shifts[nucleus]):
            raise ValueError("the shifts do not fit the atoms")
    return {**record, "status": "complete", "finished": job.get("completed_at") or now(), "molfile": molfile, "shifts": shifts,
            "equivalent": equivalent(molfile),
            "functional": results["functional"], "basis_set": results["basis_set"],
            "expected_error": {"1H": error_of(results.get("h1_expected_mae")), "13C": error_of(results.get("c13_expected_mae"))},
            "nwchem_version": job.get("nwchem_version") or "", "cluster": job.get("cluster_name") or ""}


def error_of(text: Optional[str]) -> Optional[float]:
    """The number in "+/- 0.08 ppm"."""
    found = re.search(r"\d+(\.\d+)?", text or "")
    return float(found[0]) if found else None


def equivalent(molfile: str) -> list[list[int]]:
    """The hydrogens and carbons in groups that have the same shift: those that symmetry or a turning methyl group makes alike.

    Two atoms are alike if marking one or the other gives the same molecule, or its mirror image. So the hydrogens of a
    CH2 group beside a stereocentre stay apart.
    """
    mol = Chem.MolFromMolBlock(molfile, removeHs=False)
    mirror = Chem.Mol(mol)
    places = mirror.GetConformer()
    for n in range(mirror.GetNumAtoms()):
        x, y, z = places.GetAtomPosition(n)
        places.SetAtomPosition(n, (-x, y, z))

    def marked(source: Chem.Mol, atom: Chem.Atom) -> str:
        copy = Chem.Mol(source)
        copy.GetAtomWithIdx(atom.GetIdx()).SetIsotope(atom.GetAtomicNum() * 2 + 1)
        Chem.AssignStereochemistryFrom3D(copy)
        return Chem.MolToSmiles(copy)

    groups = defaultdict(list)
    for atom in mol.GetAtoms():
        if atom.GetSymbol() in ("H", "C"):
            groups[min(marked(mol, atom), marked(mirror, atom))].append(atom.GetIdx())
    return list(groups.values())


def shown(record: dict, drawing: str = "") -> dict:
    """A record as the app shows it. Finished ones get their signals in the form of a prediction.

    drawing: the molfile on the compound's page, whose atoms can have another order.
    """
    found = {k: record.get(k) for k in ("solvent", "method", "status", "person", "submitted", "finished", "error", "guessed_stereo", "smiles")}
    found["service"] = f"{record['service']}/results/{record['job_id']}"
    if record["status"] != "complete":
        return found
    mol = Chem.MolFromSmiles(record["smiles"])
    geometry = Chem.MolFromMolBlock(record["molfile"], removeHs=False)
    heavy = mol.GetNumAtoms()
    signals = {}
    for nucleus in NUCLEI:
        given = {s["atom"]: s["shift"] for s in record["shifts"][nucleus]}
        rows = []
        for group in record["equivalent"]:
            values = [given[n] for n in group if n in given]  # Nutmeg gives a methyl group once
            if values:
                carrying = sorted({n if n < heavy else geometry.GetAtomWithIdx(n).GetNeighbors()[0].GetIdx() for n in group})
                rows.append({"shift": round(sum(values) / len(values), 3), "atoms": carrying, "members": group, "hydrogens": len(group) if nucleus == "1H" else 0})
        signals[nucleus] = sorted(rows, key=lambda row: -row["shift"])
    rdDepictor.Compute2DCoords(mol)
    return {**found, **with_hydrogens(mol), "molfile": Chem.MolToMolBlock(mol), "geometry": record["molfile"], "signals": signals,
            "functional": record["functional"], "basis_set": record["basis_set"], "expected_error": record["expected_error"], "on_page": on_page(mol, drawing)}


def on_page(mol: Chem.Mol, drawing: str) -> list[int]:
    """For each atom of a calculated structure, its number in the drawing. Empty if that shows something else."""
    drawn = Chem.MolFromMolBlock(drawing) if drawing else None
    if drawn is None or drawn.GetNumAtoms() != mol.GetNumAtoms():
        return []
    return list(drawn.GetSubstructMatch(mol, useChirality=True) or drawn.GetSubstructMatch(mol))


def as_sdf(record: dict) -> str:
    """The optimised geometry with its origin, so that the file still says that it is calculated."""
    said = {"COMPOUND_ID": record["compound_id"], "SMILES": record["smiles"], "CALCULATED_WITH": f"{record['program']}, NWChem {record['nwchem_version']}",
            "GEOMETRY": f"{record['functional'].upper()}/6-31G* {'in ' + SOLVENTS[record['solvent']] + ' (COSMO)' if record['method'] == 'pbe0' else 'in the gas phase'}",
            "GUESSED_STEREO": record["guessed_stereo"]}
    return record["molfile"] + "".join(f">  <{name}>\n{value}\n\n" for name, value in said.items()) + "$$$$\n"


def from_environment() -> Optional[Nutmeg]:
    """Nutmeg as set up with NUTMEG_URL, NUTMEG_TOKEN and NUTMEG_TARGET. None without a token: jobs sent without one would be public."""
    token = os.environ.get("NUTMEG_TOKEN", "").strip()
    url = os.environ.get("NUTMEG_URL", "").strip() or "https://nutmeg.nmrxiv.org"
    if not token:
        return None
    if not re.match(r"https://|http://(localhost|127\.0\.0\.1)(:|/|$)", url):
        raise UsageError("NUTMEG_URL must start with https://, because the token is sent there")
    return Nutmeg(url, token, os.environ.get("NUTMEG_TARGET", "").strip())
