"""Collect the HMBC peaks of all samples whose structure is known, each with its description and its label.

The result is a table in the --root folder, nothing is written to the bucket. It holds what `learn.py` needs, and no names
or structures, only sample ids.
"""

from __future__ import annotations

import csv
import gzip
import json
import multiprocessing
import sqlite3
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from app.modules.dataset.common import UsageError
from app.modules.dataset.compounds import COMPOUNDS, INDEX, LINKS
from app.modules.dataset.storage import WORKERS, connect
from app.modules.dataset.tables import read_table
from app.modules.hmbc import labels
from app.modules.hmbc.peaks import NAMES, describe, richest, table
from app.modules.hose import table as lookup
from app.modules.hose import testgroup
from app.modules.hose.csp5 import MAX_ATOMS, joined, solvent_name
from app.modules.hose.links import offset
from app.modules.hose.scales import Scales
from app.modules.hose.structures import of_compound
from app.modules.quickcheck.bucket_peaks import PEAKS, read_json
from app.modules.quickcheck.compare import merge_peaks

AUTHOR, AUTOMATIC, REFERENCE = "author", "automatic", "nmrshiftdb2"  # origins, as hose build writes them
FORMULAS = "formulas/index.csv"  # samples with one compound, HSQC and HMBC; written by dataset formulas
FILE = "hmbc-peaks.csv.gz"
MOST = 1000  # peaks; a spectrum with more is mostly noise, and its strongest ones are enough
TRAIN, TEST, LEFT_OUT = "train", "test", "left out"
COLUMNS = ["sample_id", "source", "group", "constitution", "use", "assigned_by", "peak", "label", "kind", "one_pair", *NAMES]
_shared: dict = {}  # what the processes need; they are forked, so nothing is copied


def repicked(root: Path, sid: str) -> Path:
    """Where `hmbc pick` stores the peaks of a sample."""
    return root / "hmbc-picked" / f"{sid}.json"


def with_peaks(picked: dict, new: dict) -> dict:
    """The peaks of a sample with the strongest ones of the new picking as its only HMBC."""
    old = next(c for c in picked["correlations"] if (c["experiment"], c["name"]) == ("hmbc", new["name"]))
    return {**picked, "correlations": [c for c in picked["correlations"] if c["experiment"] != "hmbc"] + [{**old, "peaks": sorted(new["peaks"], key=lambda p: -abs(p[2]))[:MOST]}]}


def one(sid: str) -> tuple[str, str, list[dict]]:
    """What became of the sample, and its peaks: once by the author's assignments and once by the automatic ones."""
    job = _shared["jobs"][sid]
    structure, picked, spectra = job["structure"], job["picked"], job["spectra"]
    described = describe(picked, job["formula"])
    if described is None:
        return sid, "no usable HMBC and HSQC", []
    if not spectra:
        return sid, "no spectrum on a certain scale", []
    if structure is None or structure.mol.GetNumAtoms() > MAX_ATOMS or not job["expected"]:
        return sid, "no shifts expected", []
    correlations = labels.on_scale(picked["correlations"], spectra)
    points = table(richest(correlations, {"hmbc"}))
    ways = {AUTOMATIC: labels.automatic(structure, job["codes"], spectra, correlations, _shared["lookup"], job["expected"])}
    if job["author"]:
        moves = {n: offset(np.array([p for _, k, p in job["author"] if k == n]), np.array(merge_peaks(spectra, n).peaks), n) for n in lookup.NUCLEI}
        ways[AUTHOR] = [(atom, n, p + moves[n]) for atom, n, p in job["author"]]
    rows = []
    for way, shifts in ways.items():
        atoms = labels.place(structure, shifts, job["expected"], spectra, correlations)
        if not labels.belongs(labels.shown(points, structure, atoms)):
            continue
        for k, (label, kind, single, values) in enumerate(zip(*labels.label(points, structure, atoms), described[1])):
            rows.append({"sample_id": sid, "assigned_by": way, "peak": k, "label": int(label), "kind": kind, "one_pair": int(single),
                         **dict(zip(NAMES, (f"{v:.5g}" for v in values)))})
    return sid, "used" if rows else "HMBC shows too few known pairs", rows


def assigned_by_authors(db: sqlite3.Connection) -> dict[tuple[str, str], list[tuple[int, str, float]]]:
    found = defaultdict(list)
    for sid, cid, atom, nucleus, ppm in db.execute(
            "select reference, compound_id, atom, nucleus, shift from shifts where origin = ? and coalesce(flag, '') = ''", (AUTHOR,)):
        found[sid, cid].append((atom, nucleus, ppm))
    return found


def collect(a, rules, s3=None) -> int:
    s3, root = s3 or connect(), Path(a.root)
    corpus, csp5 = root / "corpus.sqlt", root / "csp5.sqlt"
    if missing := [p.name for p in (corpus, csp5) if not p.exists()]:
        raise UsageError(f"{', '.join(missing)} not in {root}: use the folder of hose build --csp5")
    compounds, links, index, formulas = (read_table(s3, a.bucket, key)[0] for key in (COMPOUNDS, LINKS, INDEX, FORMULAS))
    members = defaultdict(list)
    for row in links:
        if row["compound_id"]:
            members[row["sample_id"]].append(row["compound_id"])
    chosen = {r["id"]: (members[r["id"]][0], r["formula"]) for r in formulas if len(members[r["id"]]) == 1}
    if a.picked:
        chosen = {sid: c for sid, c in chosen.items() if repicked(root, sid).exists()}
    if a.limit:
        chosen = dict(list(chosen.items())[:a.limit])
    by_id = {c["compound_id"]: c for c in compounds}
    structures = {cid: of_compound(by_id[cid]) for cid in {cid for cid, _ in chosen.values()} if cid in by_id}
    group, sources = testgroup.read(s3, a.bucket, index), {r["id"]: r["source"] for r in index}
    if group is None:
        raise UsageError(f"{testgroup.FILE} is missing: run hose testgroup first")
    scales = Scales.read(s3, a.bucket)
    with ThreadPoolExecutor(WORKERS) as pool:
        picked = dict(zip(chosen, pool.map(lambda sid: read_json(s3, a.bucket, f"{PEAKS}{sid}.json"), chosen)))
    if a.picked:
        picked = {sid: with_peaks(p, json.loads(repicked(root, sid).read_text())) for sid, p in picked.items()}

    db = sqlite3.connect(f"file:{corpus}?mode=ro", uri=True)
    predictions = sqlite3.connect(f"file:{csp5}?mode=ro", uri=True)
    codes = defaultdict(dict)
    for cid, atom, *pair in db.execute("select compound_id, atom, code_3d, code_2d from atoms"):
        if cid in structures:
            codes[cid][atom] = tuple(pair)
    authors = assigned_by_authors(db)
    jobs, states = {}, Counter()
    for sid, (cid, formula) in chosen.items():
        if not picked[sid].get("correlations"):
            states["no 2D peaks stored"] += 1
            continue
        structure, spectra = structures.get(cid), scales.apply(sid, picked[sid])
        found = predictions.execute("select found from predictions where smiles = ? and solvent = ? order by version desc",
                                    (structure.smiles, solvent_name(spectra[0]["solvent"]))).fetchone() if structure and spectra else None
        expected = json.loads(found[0]) if found else {"error": "not predicted"}
        jobs[sid] = {"formula": formula, "structure": structure, "codes": codes.get(cid, {}), "picked": picked[sid], "spectra": spectra,
                     "expected": None if "error" in expected else joined(expected), "author": authors.get((sid, cid))}
    print(f"{len(jobs)} samples; reading what nmrshiftdb2 has for the surroundings", flush=True)
    reference = db.execute("select origin, skeleton, code_3d, code_2d, nucleus, shift from shifts where origin = ? and coalesce(flag, '') = ''", (REFERENCE,))
    _shared.update(jobs=jobs, lookup=lookup.of((origin, skeleton, (code_3d, code_2d), nucleus, ppm)
                                               for origin, skeleton, code_3d, code_2d, nucleus, ppm in reference))
    with gzip.open(root / FILE, "wt", newline="") as f, multiprocessing.get_context("fork").Pool(a.jobs) as pool:
        writer = csv.DictWriter(f, COLUMNS)
        writer.writeheader()
        for sid, state, rows in pool.imap_unordered(one, jobs, chunksize=10):
            states[state] += 1
            if rows:
                skeleton = jobs[sid]["structure"].skeleton
                same = {"source": sources[sid], "group": group.papers_of.get(sid, skeleton), "constitution": skeleton,
                        "use": TEST if group.tests(skeleton, sid) else LEFT_OUT if group.out(skeleton, sid) else TRAIN}
                writer.writerows({**r, **same} for r in rows)
    _shared.clear()
    print("\n".join(f"{n:6d} samples: {state}" for state, n in states.most_common()), flush=True)
    return 0
