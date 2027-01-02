"""`matches find`: propose compounds for the samples that have none, and store the proposals for people to confirm.

A proposal needs three things. The printed 13C list fits the peaks of the sample, and no other structure's list fits nearly as well. The
1H list, if there is one, does not contradict it. And the shifts that CSP5 predicts for the structure fit the spectra too, because a program
read the structures from drawings and misread some. A list from the sample's own paper counts more than one from elsewhere.

Proposals change nothing in the dataset. `matches enter` gives a sample its structure once two people have confirmed it. The proposals name
compounds, so they must never be copied to anonymised/.
"""

from __future__ import annotations

import collections
import gzip
import json
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from app.modules.challenge import FORMULAS, TABLES, TELLING, unsolved
from app.modules.dataset.storage import WORKERS, connect
from app.modules.dataset.tables import read_table
from app.modules.hose import csp5
from app.modules.matching import ABOUT
from app.modules.matching.confirmed import PROPOSALS
from app.modules.matching.lists import Lists, read_printed
from app.modules.matching.score import CARBON, OTHER_CARBON, nearest_peaks
from app.modules.matching.search import ELSEWHERE, OWN_PAPER, Hit, Index, Protons, Sample, elsewhere, in_paper, read_sample
from app.modules.quickcheck import compare
from app.modules.quickcheck.bag_peaks import READER_VERSION, bag_peaks, is_usable
from app.modules.quickcheck.bucket_peaks import PEAKS, read_json
from app.modules.quickcheck.structure import read_structure

FEWEST = 8  # different 13C shifts; fewer are often alike by chance
# found, explained, ppm of mean deviation, lead over the next structure
NEEDED = {OWN_PAPER: (0.85, 0.8, 0.08, 0.1), ELSEWHERE: (0.95, 0.9, 0.1, 0.1)}
PROTONS = 1.5  # found and explained together, for lists from elsewhere
CHAIN = Chem.MolFromSmarts("[CH2][CH2][CH2][CH2][CH2][CH2][CH2]")  # its inner signals lie on top of each other, so its length stays open
SAME_SPECTRUM = 0.005  # ppm; two measurements are never that close
PAPER = re.compile(r"\(paper: (10\..+)\)")  # in the credit of samples from a deposit, whose `doi` is that of the deposit
_shared: dict = {}  # what the processes need, inherited by fork


def paper_of(row: dict) -> str:
    """The DOI of the article that describes the sample, as far as it is known."""
    found = PAPER.search(row.get("credit") or "")
    return (found[1] if found else row["doi"] or "").lower()


def lead(hits: list[Hit]) -> float:
    return hits[0].carbon.total - (hits[1].carbon.total if len(hits) > 1 else 0)


def good(hits: list[Hit]) -> bool:
    """Whether the best list fits well enough, and clearly better than that of any other structure."""
    if not hits:
        return False
    best = hits[0]
    found, explained, deviation, ahead = NEEDED[best.where]
    c, p = best.carbon, best.proton
    return (c.found >= found and c.explained >= explained and c.deviation <= deviation and c.listed >= FEWEST and lead(hits) >= ahead
            and (best.where == OWN_PAPER or p is None or p.found + p.explained >= PROTONS))


def search(sid: str) -> tuple[str, Sample | None, list[Hit]]:
    """The structures whose lists fit, the best first; empty if none fits well enough."""
    sample = read_sample(sid, _shared["doi"].get(sid, ""), _shared["peaks"](sid))
    if not sample:
        return sid, None, []
    hits = in_paper(sample, _shared["papers"][sample.doi], _shared["protons"]) if sample.doi in _shared["papers"] else []
    if not good(hits):
        hits = elsewhere(sample, _shared["index"], _shared["protons"], _shared["siblings"].get(sample.doi, set()))
    return sid, sample, hits if good(hits) else []


def check(peaks: dict, smiles: str, solvent: str, predictions: csp5.Predictions) -> compare.Comparison | None:
    """Compare the spectra with the shifts that CSP5 predicts for the structure, as the quick check does. None if it cannot predict them."""
    found, structure = predictions.get(smiles, csp5.solvent_name(solvent)), read_structure(smiles, "", "")
    if not found or not structure:
        return None
    results = {}
    for nucleus in ("13C", "1H"):
        shifts = {atom: e.shift for atom, e in found[nucleus].items()}
        if nucleus == "1H":
            shifts = {h: shifts[atom] for h, atom in structure.parents.items() if atom in shifts}
        expected = {a: {"shift": s, "low": s, "high": s, "spheres": compare.RELIABLE_SPHERES} for a, s in shifts.items()}
        signals = compare.predicted_signals(structure, expected, nucleus)
        results[nucleus] = compare.compare(signals, [], compare.merge_peaks(peaks["spectra"], nucleus), nucleus, structure.exchangeable(), limits=compare.OWN)
    results["13C"].verdict = compare.judge_sample(results["13C"], results["1H"])
    return results["13C"]


def notes_on(mol: Chem.Mol, hits: list[Hit], formula: str) -> list[str]:
    """What people should know before they agree."""
    best, notes = hits[0], []
    own = CalcMolFormula(mol)
    if formula and formula != own:
        notes.append(f"The paper seems to give the formula {formula}, as a program read it.")
    if mol.HasSubstructMatch(CHAIN):
        notes.append("Long alkyl chain: its length cannot be told from the shifts.")
    if best.where == ELSEWHERE and best.carbon.deviation < SAME_SPECTRUM:
        notes.append("This is the same spectrum as that of the other sample, not only the same compound.")
    if best.carbon.listed < 12:
        notes.append("Few 13C signals, so a similar compound could fit as well.")
    return notes


def proposal(sample: Sample, hits: list[Hit], checked: compare.Comparison | None, formula: str) -> dict:
    best = hits[0]
    mol = Chem.MolFromSmiles(best.smiles)
    listed = np.unique(np.round(best.listed, 2))
    c, p = best.carbon, best.proton
    return {
        "sample": sample.id, "proposed": Chem.MolToSmiles(mol), "inchikey": best.inchikey, "formula": CalcMolFormula(mol), "where": best.where, "origin": best.origin,
        "carbon": {"listed": c.listed, "found": round(c.found * c.listed), "peaks": len(sample.carbon), "explained": round(c.explained * len(sample.carbon)),
                   "deviation": round(c.deviation, 3), "offset": round(c.offset, 2)},
        "proton": p and {"listed": p.listed, "found": round(p.found * p.listed), "peaks": len(sample.proton), "explained": round(p.explained * len(sample.proton))},
        "shifts": nearest_peaks(listed, sample.all_carbon, c.offset, CARBON if best.where == OWN_PAPER else OTHER_CARBON),
        "predicted": checked and {"deviation": checked.mean_deviation, "found": round(checked.found, 2)},
        "formula_agrees": (formula == CalcMolFormula(mol)) if formula else None,
        "others": [{"smiles": h.smiles, "found": round(h.carbon.found, 2), "explained": round(h.carbon.explained, 2)} for h in hits[1:3]],
        "notes": notes_on(mol, hits, formula)}


def in_order(found: dict) -> tuple:
    """The safest first, and of those the smallest, which are quick to review."""
    return found["where"] != OWN_PAPER, found["formula_agrees"] is False, bool(found["notes"]), not found["formula_agrees"], found["carbon"]["listed"], found["sample"]


def lacks_element(smiles: str, nuclei: str) -> bool:
    """Whether the sample has a spectrum of an element that the structure does not contain."""
    has = {a.GetSymbol() for a in Chem.MolFromSmiles(smiles).GetAtoms()}
    measured = set(nuclei.replace(";", "-").split("-"))
    return any(nucleus in measured and element not in has for nucleus, element in TELLING.items())


def keep_peaks(s3, bucket: str, rows: list[dict], folder: Path, stored: bool, minutes: float) -> None:
    """Fetch the peaks of the samples into `folder`, those of known compounds as the quick check has stored them."""
    folder.mkdir(parents=True, exist_ok=True)
    until = time.monotonic() + 60 * minutes

    def one(row: dict) -> bool:
        path = folder / f"{row['id']}.json"
        kept = json.loads(path.read_bytes()) if path.exists() else {}
        if (kept.get("manifest_sha256"), kept.get("reader_version")) == (row["manifest_sha256"], READER_VERSION) or time.monotonic() > until:
            return path.exists()
        try:
            found = read_json(s3, bucket, f"{PEAKS}{row['id']}.json") if stored else bag_peaks(s3, bucket, row)
        except Exception as error:  # a damaged bag must not stop the others; it is tried again next time
            print(f"{row['id']}: {type(error).__name__}: {error}", file=sys.stderr)
            return False
        path.write_text(json.dumps(found or {"spectra": []} | {"manifest_sha256": row["manifest_sha256"], "reader_version": READER_VERSION}))
        return True

    with ThreadPoolExecutor(WORKERS) as pool:
        done = sum(pool.map(one, rows))
    if done < len(rows):
        print(f"peaks of {len(rows) - done} samples are still missing: run the command again")


def own_lists(folder: Path, index: dict[str, dict], checked: list[dict]) -> Lists:
    """The peaks of our samples whose compound is known and fits its spectra."""
    rows = []
    for sid in sorted({r["sample_id"] for r in checked if r["verdict"] == compare.FITS}):
        if (path := folder / f"{sid}.json").exists() and index.get(sid, {}).get("smiles"):
            if (sample := read_sample(sid, "", json.loads(path.read_bytes()))) and len(sample.carbon) >= 6:
                rows.append((sample.carbon.tolist(), sample.solvent, index[sid]["smiles"], sid))
    return Lists.of(rows)


def prepare(printed: dict[str, Lists], own: Lists, dois: dict[str, str], siblings: dict[str, set[str]], peaks) -> None:
    """What `search` needs."""
    wanted = set(dois.values()) - {""}
    lists = printed["13C"]
    places = collections.defaultdict(list)
    for i, origin in enumerate(lists.origin):
        if origin in wanted:
            places[origin].append(i)
    _shared.update(doi=dois, peaks=peaks, siblings=siblings, protons=Protons(printed["1H"]), index=Index(lists.and_(own)),
                   papers={doi: lists.where(np.array(chosen)) for doi, chosen in places.items()})


def others_of(s3, bucket: str, rows: dict[str, dict], sources: list[str]) -> list[dict]:
    """The stored proposals for samples of other collections."""
    try:
        stored = json.loads(gzip.decompress(s3.get_object(Bucket=bucket, Key=PROPOSALS)["Body"].read()))["matches"]
    except s3.exceptions.NoSuchKey:
        return []
    return [m for m in stored if m["sample"] not in rows or rows[m["sample"]]["source"] not in sources]


def find(a, rules, s3=None) -> int:
    s3 = s3 or connect()
    index, bags, links, formulas = (read_table(s3, a.bucket, key)[0] for key in (*TABLES, FORMULAS))
    rows, by_bag = {r["id"]: r for r in index}, {r["id"]: r for r in bags if is_usable(r)}
    checked = [r for r in read_table(s3, a.bucket, "quickcheck/samples.csv")[0] if r["sample_id"] in by_bag]
    open_samples = unsolved(index, bags, links, formulas)
    if a.test:
        known = sorted({sid for r in checked if rows[sid := r["sample_id"]]["inchikey"] and (not a.source or rows[sid]["source"] in a.source)})
        chosen = random.Random(1).sample(known, min(a.test, len(known)))
    else:
        chosen = [sid for sid in open_samples if sid in by_bag and (not a.source or rows[sid]["source"] in a.source)]
    dois = {sid: paper_of(rows[sid]) for sid in chosen}
    siblings = collections.defaultdict(set)
    for r in index:
        if doi := paper_of(r):
            siblings[doi].add(r["id"])
    folder = a.root / "peaks"
    print(f"{len(chosen)} samples to name")
    keep_peaks(s3, a.bucket, [by_bag[sid] for sid in sorted({r["sample_id"] for r in checked})], folder, True, a.minutes)
    if not a.test:
        keep_peaks(s3, a.bucket, [by_bag[sid] for sid in chosen], folder, False, a.minutes)
    chosen = [sid for sid in chosen if (folder / f"{sid}.json").exists()]

    def peaks(sid: str) -> dict:
        return json.loads((folder / f"{sid}.json").read_bytes())

    prepare(read_printed(a.printed, a.jobs), own_lists(folder, rows, checked), dois, siblings, peaks)
    with get_context("fork").Pool(a.jobs) as pool:
        results = [r for r in pool.imap_unordered(search, chosen, chunksize=50) if r[2]]
    print(f"{len(results)} samples with a list that fits")
    predictions = csp5.Predictions(a.root / "csp5-matches.sqlt")
    predictions.add({(hits[0].smiles, csp5.solvent_name(sample.solvent)) for _, sample, hits in results}, a.jobs)
    kept, left = [], collections.Counter()
    for sid, sample, hits in results:
        seen = check(peaks(sid), hits[0].smiles, sample.solvent, predictions)
        if seen and seen.verdict != compare.FITS:
            left["predicted shifts do not fit"] += 1
        elif lacks_element(hits[0].smiles, by_bag[sid]["nuclei"]):
            left["lacks an element that there is a spectrum of"] += 1
        else:
            formula = open_samples[sid]["formula"] if sid in open_samples else ""
            kept.append(proposal(sample, hits, seen, formula))
    for why, count in left.most_common():
        print(f"{count} left out: {why}")
    if a.test:
        return report(kept, rows)
    if a.source:
        kept += others_of(s3, a.bucket, rows, a.source)
    kept.sort(key=in_order)
    print(f"{len(kept)} proposals, {sum(p['where'] == OWN_PAPER for p in kept)} from the sample's own paper")
    data = gzip.compress(json.dumps({"made": date.today().isoformat(), "about": ABOUT, "matches": kept}, ensure_ascii=False, separators=(",", ":")).encode())
    (a.root / "proposals.json.gz").write_bytes(data)
    if a.upload:
        s3.put_object(Bucket=a.bucket, Key=PROPOSALS, Body=data, ContentType="application/gzip")
        print(f"written to {PROPOSALS}")
    return 0


def report(kept: list[dict], rows: dict[str, dict]) -> int:
    """How often the proposals are the compounds that the samples have."""
    for where in (OWN_PAPER, ELSEWHERE):
        these = [p for p in kept if p["where"] == where]
        wrong = [p for p in these if p["inchikey"][:14] != rows[p["sample"]]["inchikey"][:14]]
        print(f"{where}: {len(these)} proposals, {len(these) - len(wrong)} with the constitution in the dataset")
        for p in wrong:
            print(f"  {p['sample']}  proposed {p['proposed']}  dataset {rows[p['sample']]['smiles']}  from {p['origin']}")
    return 0
