"""Let an unpacked HOSE table know compounds that were added to the dataset after it was built.

Only the compounds, the codes of their atoms and the shifts that CSP5 expects are added to corpus.sqlt and csp5.sqlt in the
folder. The measured shifts and the lookup table stay as they are, so the quick check can judge new compounds without a new build.
"""

from __future__ import annotations

import sqlite3
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from rdkit import Chem

from app.modules.dataset.common import UsageError
from app.modules.dataset.compounds import COMPOUNDS, LINKS
from app.modules.dataset.storage import connect
from app.modules.dataset.tables import read_table
from app.modules.hose.build import DATABASE, CodeStore, number_all, of_pair
from app.modules.hose.codes import MAX_ATOMS
from app.modules.quickcheck.bucket_peaks import PEAKS, read_json

THREADS = 32


def add_compounds(db: sqlite3.Connection, rows: list[dict], structures: dict, codes: dict[str, dict]) -> None:
    """Add compounds and their atoms. They get no registry number, which only a build gives."""
    for row in rows:
        cid, s = row["compound_id"], structures[row["compound_id"]]
        sizes = Counter(s.groups)
        db.execute("insert into compounds values (?, null, ?, ?, ?, ?, ?, ?)",
                   (cid, row["inchikey"], s.skeleton, row.get("stereo", ""), row["name"], s.smiles, row.get("review", "")))
        db.executemany("insert into atoms values (?, ?, ?, ?, ?, ?, ?)",
                       [(cid, atom, sizes[s.groups[atom]], s.mol.GetAtomWithIdx(atom).GetTotalNumHs(), of_pair(pair), *pair)
                        for atom, pair in codes[s.smiles].items()])
    db.commit()


def extend(a, rules, s3=None, predictions=None) -> int:
    from app.modules.hose import csp5  # needs the csp5 package

    s3, root = s3 or connect(), Path(a.root)
    if not (root / DATABASE).is_file():
        raise UsageError(f"{DATABASE} missing in {root}: unpack it there from hose/ in the bucket")
    compounds, links = (read_table(s3, a.bucket, key)[0] for key in (COMPOUNDS, LINKS))
    db = sqlite3.connect(root / DATABASE)
    known = {cid for cid, in db.execute("select compound_id from compounds")}
    new = [c for c in compounds if c["compound_id"] not in known]
    structures = {cid: s for cid, s in number_all(new, a.jobs).items() if s.mol.GetNumAtoms() <= MAX_ATOMS}
    codes = CodeStore(root / "codes.sqlt").get([s.smiles for s in structures.values()], a.jobs)
    rows = [c for c in new if (s := structures.get(c["compound_id"])) and s.smiles in codes]
    add_compounds(db, rows, structures, codes)
    # also those of a run that was interrupted, or that came before their peaks: only a build gives registry numbers
    added = dict(db.execute("select compound_id, smiles from compounds where molregno is null"))
    db.close()
    print(f"{len(rows)} of {len(new)} new compounds added to {root / DATABASE}", flush=True)

    small = {cid: smiles for cid, smiles in added.items() if Chem.MolFromSmiles(smiles).GetNumAtoms() <= csp5.MAX_ATOMS}
    samples = defaultdict(list)
    for row in links:
        if row["compound_id"] in small:
            samples[row["sample_id"]].append(small[row["compound_id"]])
    with ThreadPoolExecutor(THREADS) as pool:
        peaks = pool.map(lambda sid: read_json(s3, a.bucket, f"{PEAKS}{sid}.json"), samples)
        wanted = {(smiles, csp5.solvent_name(solvent)) for many, found in zip(samples.values(), peaks)
                  for solvent in {s["solvent"] or "" for s in found.get("spectra", [])} or {""} for smiles in many}
    (predictions or csp5.Predictions(root / "csp5.sqlt")).add(wanted, a.jobs)
    return 0
