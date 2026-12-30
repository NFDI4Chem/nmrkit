"""Expected shifts from the project's own prediction: the cumulative HOSE table joined with CSP5.

The table's part comes from the file that hose/leave_out.py writes, without the shifts of the compound itself and of its
papers. A spectrum can therefore not confirm itself.

Everything is read from one folder, FILES: the results of `hose build --csp5` and `hose cumulative`, and the shifts by CSP5.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from collections import defaultdict
from datetime import date
from pathlib import Path

from app.modules.dataset.common import UsageError
from app.modules.hose import combined, csp5, leave_out, ranges
from app.modules.hose.cumulative import DATABASE as CUMULATIVE
from app.modules.hose.cumulative import Sources
from app.modules.hose.structures import number
from app.modules.hose.table import Prediction
from app.modules.hose.testgroup import paper
from app.modules.quickcheck.structure import Structure


CORPUS, NETWORK = "corpus.sqlt", "csp5.sqlt"
CODES = [f"{name}-codes.parquet" for name in ("coconut", "nmrexp", "dft8k")]
FILES = [CORPUS, CUMULATIVE, NETWORK, *CODES]


def prepare(folder: Path, index: list[dict], links: list[dict]) -> Path:
    """The file with what the tables expect for each compound without itself. Worked out in a few minutes if the files or the papers changed."""
    if missing := [name for name in FILES if not (folder / name).is_file()]:
        raise UsageError(f"{', '.join(missing)} missing in {folder}: unpack them there from hose/ in the bucket; hose build --csp5 makes {NETWORK}")
    with sqlite3.connect(f"file:{folder / CORPUS}?mode=ro", uri=True) as db:
        skeletons = dict(db.execute("select compound_id, skeleton from compounds"))
    of_sample = {r["id"]: name for r in index if (name := paper(r))}
    papers = defaultdict(set)
    for row in links:
        if row["sample_id"] in of_sample and row["compound_id"] in skeletons:
            papers[of_sample[row["sample_id"]]].add(skeletons[row["compound_id"]])
    sources = [(name, (s := (folder / name).stat()).st_size, s.st_mtime_ns) for name in FILES if name != NETWORK]
    mark = hashlib.sha256(json.dumps([sources, sorted(sorted(members) for members in papers.values())]).encode()).hexdigest()
    path = folder / leave_out.DATABASE
    if leave_out.made_from(path) == mark:
        return path
    with sqlite3.connect(f"file:{folder / CUMULATIVE}?mode=ro", uri=True) as db:
        limits = ranges.read(db)
    leave_out.predict(folder / CORPUS, Sources(*(folder / name for name in CODES)), folder, papers.values(), limits, mark)
    return path


class OwnPrediction:
    """Predicts by compound: atom number in the structure with hydrogens, from 0, to its shift."""

    def __init__(self, folder: Path):
        table, network, cumulative = (folder / name for name in (leave_out.DATABASE, NETWORK, CUMULATIVE))
        self.lock = threading.Lock()  # one connection for all threads
        self.table, self.network, db = (sqlite3.connect(f"file:{p}?mode=ro", uri=True, check_same_thread=False) for p in (table, network, cumulative))
        self.weights = combined.Weights.read(db) or combined.Weights()
        db.close()
        self.csp5 = self.network.execute("select max(version) from predictions").fetchone()[0]
        self.about = {"name": "HOSE table and CSP5", "table": f"lookup table of {date.fromtimestamp(cumulative.stat().st_mtime)}, without the compound and its papers",
                      "csp5": self.csp5, "date": date.today().isoformat()}

    def _expected(self, smiles: str, solvent: str) -> dict:
        """What CSP5 expects, in this solvent or, if it was not predicted for it, in another. Empty if not at all."""
        rows = dict(self.network.execute("select solvent, found from predictions where smiles = ? and version = ? order by solvent", (smiles, self.csp5)))
        name = csp5.solvent_name(solvent)
        for found in ([rows[name]] if name in rows else []) + list(rows.values()):
            if "error" not in (values := json.loads(found)):
                return csp5.joined(values)
        return {}

    def __call__(self, compound: str, structure: Structure, solvent: str, nucleus: str) -> dict[int, dict]:
        numbered = number(structure.mol)
        if not numbered:
            return {}
        with self.lock:
            rows = self.table.execute("select atom, shift, low, high, spheres, kind, compounds, q1, q3, origin, within, code from expected "
                                      "where compound_id = ? and nucleus = ?", (compound, nucleus)).fetchall()
            network = self._expected(numbered[0].smiles, solvent).get(nucleus, {})
        known = {row[0]: (Prediction(*row[1:9], origin=row[9], within=row[10]), row[11]) for row in rows}
        found = {}
        for atom, n in numbered[1].items():
            p, code = known.get(n, (None, ""))
            guess = network[n].shift if n in network else None
            if not p:
                continue
            shift = p.shift if guess is None else self.weights.shift(nucleus, p, guess)
            within = p.within if guess is None else self.weights.within(nucleus, p, guess)
            room = within if within is not None else abs(p.high - p.low) / 2
            found[atom] = {"shift": round(shift, 3), "low": round(shift - room, 3), "high": round(shift + room, 3), "spheres": p.spheres, "hose": code,
                           "table": round(p.shift, 3), "csp5": None if guess is None else round(guess, 3)}
        return found if nucleus == "13C" else {h: found[atom] for h, atom in structure.parents.items() if atom in found}
