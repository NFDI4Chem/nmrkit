"""Shift predictions for the dataset browser, from the table in hose/ of the dataset.

Predictions are only shown. They are never stored, because the dataset holds measured spectra only.
Everything runs on the computer that hosts the browser: a drawn structure is not sent to any other service.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import logging
import os
import shutil
import sqlite3
import threading
from importlib.util import find_spec
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import rdDepictor

from app.modules.dataset.common import UsageError
from app.modules.hose.codes import SPHERES
from app.modules.hose.combined import FAR, Weights
from app.modules.hose.cumulative import CUMULATIVE, WITH_CSP5, CumulativeTable
from app.modules.hose.predict import spectrum
from app.modules.hose.table import NUCLEI, StoredTable

DATABASES = ("hose/cumulative.sqlt.gz", "hose/corpus.sqlt.gz")  # the first one that is there
SUMMARY = "hose/cumulative.json"  # with the errors on the test group
TESTED_ON = "dataset, assigned by authors"
CACHE = Path(os.environ.get("NMRKIT_CACHE") or Path.home() / ".cache" / "nmrkit")


class Chunks:
    """What a store gives, in the form gzip reads."""

    def __init__(self, chunks):
        self.chunks, self.rest = chunks, b""

    def read(self, size: int = -1) -> bytes:
        while size < 0 or len(self.rest) < size:
            chunk = next(self.chunks, None)
            if chunk is None:
                break
            self.rest += chunk
        size = len(self.rest) if size < 0 else size
        found, self.rest = self.rest[:size], self.rest[size:]
        return found


def with_hydrogens(mol: Chem.Mol) -> dict:
    """The structure with every hydrogen drawn, and the numbers of the hydrogens on each atom. The other atoms keep theirs."""
    full = Chem.AddHs(mol)
    rdDepictor.Compute2DCoords(full)
    return {"full_molfile": Chem.MolToMolBlock(full),
            "hydrogens": [[n.GetIdx() for n in full.GetAtomWithIdx(i).GetNeighbors() if n.GetIdx() >= mol.GetNumAtoms()] for i in range(mol.GetNumAtoms())]}


class ShiftPrediction:
    def __init__(self, store, cache: Path = CACHE):
        self.store, self.cache, self.lock = store, cache, threading.Lock()
        self.network = threading.Lock()  # CSP5 loads its models at the first use, and must do so once

    def database(self) -> Path:
        """The unpacked table. It is fetched once, and again when there is a new one."""
        with self.lock:
            key, version = next(((k, v) for k in DATABASES if (v := self.store.version(k))), ("", ""))
            if not key:
                raise KeyError(DATABASES[0])
            path = self.cache / f"{Path(key).name.split('.')[0]}-{hashlib.sha256(version.encode()).hexdigest()[:12]}.sqlt"
            if not path.exists():
                self.cache.mkdir(parents=True, exist_ok=True)
                unfinished = path.with_suffix(".part")
                with gzip.open(Chunks(self.store.open(key)[1])) as source, open(unfinished, "wb") as target:
                    shutil.copyfileobj(source, target, 1 << 20)
                unfinished.replace(path)
                for old in (*self.cache.glob("corpus-*.sqlt"), *self.cache.glob("cumulative-*.sqlt")):
                    if old != path:
                        old.unlink()
            return path

    def shifts(self, db: sqlite3.Connection, table: StoredTable | CumulativeTable, smiles: str, solvent: str) -> dict:
        """Joined with CSP5 if the package is installed and the table says how much it counts. Otherwise from the table alone."""
        weights = Weights.read(db) if find_spec("csp5") else None
        if weights:
            try:
                with self.network:
                    return spectrum(smiles, table, weights, solvent)
            except UsageError:
                pass  # the table alone tells whether it is the structure or an incomplete installation of CSP5
            except Exception:  # the network and its libraries raise many kinds
                logging.getLogger(__name__).exception("CSP5 failed, so the shifts come from the table alone")
        return spectrum(smiles, table)

    def about(self) -> dict:
        """How much CSP5 counts by the spheres that the table knows, and the mean errors with and without it. Empty without CSP5."""
        path = self.database()
        db = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)
        try:
            weights = Weights.read(db) if find_spec("csp5") else None
        finally:
            db.close()
        if not weights:
            return {}
        try:
            tests = json.loads(b"".join(self.store.open(SUMMARY)[1]))["prediction"]
        except KeyError:
            tests = []
        errors = {(t["nucleus"], t["table"]): t for t in tests if t["tested_on"] == TESTED_ON}
        return {"weights": {n: [weights.weights.get((n, spheres), 1.0) for spheres in range(1, SPHERES + 1)] for n in NUCLEI},
                "far": FAR,
                "errors": {n: {"table": errors[n, CUMULATIVE]["mean_error"], "joined": errors[n, WITH_CSP5]["mean_error"], "signals": errors[n, WITH_CSP5]["signals"]}
                           for n in NUCLEI if (n, CUMULATIVE) in errors and (n, WITH_CSP5) in errors}}

    def expected(self, smiles: str, solvent: str = "") -> dict:
        """The signals as hose.predict.spectrum gives them."""
        try:
            import jpype
            import pystow  # noqa: F401, fetches the generator of the codes

            jpype.getDefaultJVMPath()
        except ImportError as e:
            raise UsageError(f"Predictions need {e.name}: pip install jpype1 pystow") from e
        except jpype.JVMNotFoundException as e:
            raise UsageError("Predictions need Java on the computer that runs the browser") from e
        path = self.database()
        db = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)
        try:
            return self.shifts(db, CumulativeTable(db) if path.name.startswith(CUMULATIVE) else StoredTable(db), smiles, solvent)
        finally:
            db.close()

    def predict(self, smiles: str, solvent: str = "") -> dict:
        found = self.expected(smiles, solvent)
        drawn = Chem.MolFromSmiles(found["smiles"])  # keeps the order of the atoms
        rdDepictor.Compute2DCoords(drawn)
        return {**found, "molfile": Chem.MolToMolBlock(drawn), **with_hydrogens(drawn)}
