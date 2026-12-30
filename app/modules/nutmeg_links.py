"""Which compounds Nutmeg (qm-nmr-calc) has calculated spectra for, by its public list of jobs.

Only the list is read, and compared here by InChIKey: nothing about the dataset is sent to Nutmeg.
Calculated spectra are not measured data, so they are linked and not copied.
"""

from __future__ import annotations

import json
import re
import sys
import threading
import time
import urllib.request
from collections.abc import Callable

URL = "https://nutmeg.nmrxiv.org"
PAGE = 1000  # jobs in one answer, the most that Nutmeg gives
MOST = 50  # answers
TIMEOUT = 15  # seconds
LONGEST = 20_000_000  # bytes in an answer
KEEP, RETRY = 3600, 300  # seconds until the list is read again, and after a failure
# Nutmeg's names for solvents, and those of the browser
SOLVENTS = {"chcl3": "CDCl3", "dmso": "DMSO-d6", "methanol": "CD3OD", "water": "D2O", "acetone": "Acetone-d6", "benzene": "C6D6",
            "pyridine": "Pyridine-d5", "thf": "THF-d8", "toluene": "Toluene-d8", "dcm": "CD2Cl2", "acetonitrile": "CD3CN", "dmf": "DMF-d7"}
JOB = re.compile(r"[0-9A-Za-z_-]{4,64}")
WORD = re.compile(r"[0-9A-Za-z_+-]{1,30}")


def answer(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=TIMEOUT) as reply:
        return json.loads(reply.read(LONGEST))


def inchikey(smiles: str) -> str:
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles) if 0 < len(smiles) <= 5000 else None
    return Chem.MolToInchiKey(mol) if mol else ""


def finished(url: str, ask: Callable[[str], dict] = answer) -> dict[str, list[dict]]:
    """The finished jobs by InChIKey: { job, solvent, method }, the newest for each solvent and method."""
    jobs: list[dict] = []
    for page in range(MOST):
        found = ask(f"{url}/api/v1/molecules?limit={PAGE}&offset={page * PAGE}")
        jobs += found["results"]
        if not found["results"] or len(jobs) >= found["total"]:
            break
    keys: dict[str, str] = {}
    newest: dict[tuple[str, str, str], dict] = {}
    for job in sorted(jobs, key=lambda job: job.get("created_at") or ""):
        smiles, number, solvent, method = (str(job.get(name) or "") for name in ("smiles", "job_id", "solvent", "preset"))
        if job.get("status") != "complete" or not (JOB.fullmatch(number) and WORD.fullmatch(solvent) and WORD.fullmatch(method)):
            continue
        if smiles not in keys:
            keys[smiles] = inchikey(smiles)
        if keys[smiles]:
            newest[keys[smiles], solvent, method] = {"job": number, "solvent": SOLVENTS.get(solvent, solvent), "method": method.upper()}
    by_key: dict[str, list[dict]] = {}
    for (key, _, _), job in newest.items():
        by_key.setdefault(key, []).append(job)
    return by_key


class Finished:
    """The list, read again every hour in the background. While Nutmeg does not answer, the last one stays."""

    def __init__(self, url: str, ask: Callable[[str], dict] = answer):
        self.url, self.ask = url.rstrip("/"), ask
        self.jobs: dict[str, list[dict]] = {}
        self.version = 0
        self.due = 0.0
        self.reading = threading.Lock()

    def read(self) -> None:
        if not self.url or not self.reading.acquire(blocking=False):
            return
        try:
            self.jobs = finished(self.url, self.ask)
            self.version += 1
            self.due = time.monotonic() + KEEP
        except Exception as error:  # whatever another server answers, the browser goes on without it
            self.due = time.monotonic() + RETRY
            print(f"Could not read the list of Nutmeg: {type(error).__name__}", file=sys.stderr)
        finally:
            self.reading.release()

    def now(self) -> tuple[int, dict[str, list[dict]]]:
        """What is known, without waiting for Nutmeg."""
        if self.url and time.monotonic() >= self.due and not self.reading.locked():
            threading.Thread(target=self.read, daemon=True).start()
        return self.version, self.jobs


def matching(compounds: list[dict], jobs: dict[str, list[dict]]) -> dict[str, list[dict]]:
    """The jobs of each compound with the same full InChIKey. Compounds that only their names tell apart, in the column stereo, are left out."""
    return {row["compound_id"]: jobs[row["inchikey"]] for row in compounds if row.get("inchikey") in jobs and not row.get("stereo")}
