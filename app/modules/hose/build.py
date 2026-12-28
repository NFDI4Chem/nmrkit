"""Build the compound registry and the table from HOSE code to measured shifts, from a dataset bucket.

Measured shifts come from three places, and every value keeps its origin:
  author       assigned by the people who measured the sample (NMReData, exports from MestReNova, BMRB)
  automatic    picked peaks matched with atoms by this program; see automatic.py for what that is worth
  nmrshiftdb2  assigned spectra of the nmrshiftdb2 database; calculated ones are left out

Results in the bucket, all below hose/. They name compounds, so nothing of them belongs in anonymised/:
  hose/compounds.csv    one row per compound: registry number, assigned shifts, diversity
  hose/shifts.csv.gz    one row per assigned signal of the dataset, with compound, sample and atom
  hose/corpus.sqlt.gz   SQLite: lwreg's registry with the compounds, the atoms with their codes, all shifts, the lookup table
  hose/contradictions.csv  shifts that differ from what else is known; they are not in the lookup table
  hose/summary.json     the numbers of this build
  hose/report.html      the same to read
"""

from __future__ import annotations

import csv
import gzip
import io
import json
import multiprocessing
import os
import shutil
import sqlite3
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import chain
from pathlib import Path
from statistics import median

from app.modules.dataset.common import UsageError
from app.modules.dataset.compounds import COMPOUNDS, INDEX, LINKS
from app.modules.dataset.storage import connect
from app.modules.dataset.tables import read_table, table_bytes
from app.modules.hose import contradictions, diversity, evaluate, mnova, ranges, registry, report, sources, table, testgroup
from app.modules.hose.automatic import match_sample
from app.modules.hose.codes import KINDS, MAX_ATOMS, hybridisation, make_codes
from app.modules.hose.evaluate import RELIABLE
from app.modules.hose.scales import Scales
from app.modules.hose.solvents import standard
from app.modules.hose.structures import Numbered, number, of_compound, overlay
from app.modules.quickcheck.bucket_peaks import PEAKS, read_json

VERSION = "1"
OUT = "hose/"
DATABASE = "corpus.sqlt"
CODES_VERSION = "1"  # raise it when codes.py gives other codes
CSP5, LOOKUP = "CSP5", "HOSE"  # by whose expected shifts peaks were matched
AUTHOR, AUTOMATIC, REFERENCE = "author", "automatic", "nmrshiftdb2"
NO_DOUBT = ("", None)
TESTED, LEFT_OUT = "tested", "left out"  # by the fixed test group: left out are shifts too close to it to learn from
IMPOSSIBLE = {"13C": 20.0, "1H": 2.0}  # ppm from the shift of the same surroundings (4 spheres or more) in other compounds
MIXED_UP = 0.1  # share of such shifts above which an author's assignment is not used
COMPOUND_COLUMNS = ["compound_id", "molregno", "name", "formula", "inchikey", "stereo", "smiles", "sources", "samples", "carbons",
                    "author_13C", "author_1H", "automatic_13C", "automatic_1H", "scaffold", "group", "group_size",
                    "nearest_compound", "nearest_similarity", "environments", "own_environments", "review"]
SHIFT_COLUMNS = ["compound_id", "sample_id", "origin", "method", "nucleus", "atom", "equivalent_atoms", "hybridisation", "shift", "solvent", "file", "flag", "test",
                 "code_3D", "code_2D"]
CONTRADICTION_COLUMNS = ["origin", "method", "compound_id", "reference", "nucleus", "atom", "shift", "expected", "flag", "code_2D"]
SCHEMA = """
create table atoms (compound_id text, atom integer, equivalents integer, hydrogens integer, hybridisation text, code_3d text, code_2d text,
    primary key (compound_id, atom)) without rowid;
create table shifts (origin text, compound_id text, reference text, skeleton text, nucleus text, atom integer,
    shift real, solvent text, hybridisation text, code_3d text, code_2d text, flag text, method text, test text);
"""


class CodeStore:
    """HOSE codes by SMILES, kept on disk because making them takes most of the time."""

    def __init__(self, path: Path) -> None:
        self.db = sqlite3.connect(path)
        self.db.execute("create table if not exists codes (smiles text, version text, found text, primary key (smiles, version))")

    def get(self, structures: list[str], jobs: int) -> dict[str, dict[int, tuple[str, str]]]:
        known = dict(self.db.execute("select smiles, found from codes where version = ?", (CODES_VERSION,)))
        missing = [s for s in dict.fromkeys(structures) if s not in known]
        if missing:
            print(f"HOSE codes of {len(missing)} structures", flush=True)
        for n, (smiles, found) in enumerate(make_codes([(s, s) for s in missing], jobs) if missing else [], 1):
            known[smiles] = json.dumps(found)
            self.db.execute("insert or replace into codes values (?, ?, ?)", (smiles, CODES_VERSION, known[smiles]))
            if n % 5000 == 0:
                self.db.commit()
                print(f"  {n}", flush=True)
        self.db.commit()
        result = {}
        for smiles in structures:
            found = json.loads(known[smiles])
            if "error" not in found:
                result[smiles] = {int(atom): tuple(pair) for atom, pair in found.items()}
        return result


def per_signal(groups: list[int], shifts: list[tuple[int, str, float]]) -> list[tuple[int, str, float]]:
    """One value for each group of equivalent atoms: (lowest atom, nucleus, middle of the values)."""
    joined = defaultdict(list)
    for atom, nucleus, ppm in shifts:
        joined[groups[atom], nucleus].append(ppm)
    return [(groups.index(group), nucleus, round(median(values), 3)) for (group, nucleus), values in joined.items()]


def of_pair(codes: tuple[str, str]) -> str:
    return hybridisation(codes[KINDS.index("2D")])


def number_all(rows: list[dict], jobs: int) -> dict[str, Numbered]:
    with ProcessPoolExecutor(max(1, jobs), mp_context=multiprocessing.get_context("spawn")) as pool:
        found = zip(rows, pool.map(of_compound, rows, chunksize=50))
        return {row["compound_id"]: s for row, s in found if s}


def assigned_by_people(s3, bucket: str, index: list[dict], members: dict[str, list[str]], structures: dict[str, Numbered],
                       root: Path) -> tuple[list[dict], list[dict]]:
    """The author's assignments on the compounds' atoms, and the drawings that fit none of the sample's compounds."""
    shifts, unmatched = [], []
    rows = [r for r in index if any(c in structures for c in members.get(r["id"], []))]
    read, done = {r["id"] for r in rows}, set()
    # MestReNova documents only for samples without another file: most of those files were exported from them.
    documents = ((sid, *rest) for sid, *rest in mnova.from_bucket(s3, bucket) if sid in read and sid not in done)
    for sid, name, spectrum in chain(sources.by_people(s3, bucket, rows, root), documents):
        for cid in members[sid]:
            atoms = overlay(spectrum.mol, structures[cid]) if cid in structures else None
            if atoms:
                values = [(atoms[a], nucleus, ppm) for a, nucleus, ppm in spectrum.shifts if a in atoms]
                shifts += [{"compound_id": cid, "sample_id": sid, "origin": AUTHOR, "nucleus": nucleus, "atom": atom, "shift": ppm,
                            "solvent": standard(spectrum.solvent), "file": name}
                           for atom, nucleus, ppm in per_signal(structures[cid].groups, values)]
                if spectrum.kind != mnova.KIND:
                    done.add(sid)
                break
        else:
            unmatched.append({"sample_id": sid, "file": name})
    return shifts, unmatched


def without_contradictions(shifts: list[dict], structures: dict[str, Numbered], codes: dict[str, dict], reference: table.Table) -> list[dict]:
    """Leave out files whose assignment must be mixed up: several shifts are far from what the same surroundings have elsewhere."""
    files = defaultdict(list)
    for s in shifts:
        files[s["sample_id"], s["file"]].append(s)
    kept, dropped = [], []
    for (sid, _), signals in files.items():
        known = [abs(p.shift - s["shift"]) > IMPOSSIBLE[s["nucleus"]] for s in signals
                 if (p := reference.predict(s["nucleus"], codes[s["compound_id"]][s["atom"]], without=structures[s["compound_id"]].skeleton))
                 and p.spheres >= RELIABLE]
        if sum(known) > MIXED_UP * len(known):
            dropped.append(sid)
        else:
            kept += signals
    if dropped:
        print(f"left out the assignments of {len(dropped)} samples that contradict nmrshiftdb2", flush=True)
    return kept


def agreeing(signals: list[tuple]) -> list[tuple]:
    return [s for s, (doubt, _) in zip(signals, contradictions.flags(signals, table.of(signals))) if not doubt]


def matched(s3, bucket: str, members: dict[str, list[str]], structures: dict[str, Numbered], codes: dict[str, dict],
            reference: table.Table, scales: Scales, predictions=None, jobs: int = 1) -> list[dict]:
    """Atoms for the peaks that the quick check picked. Samples with several compounds are left out.

    With `predictions` (csp5.Predictions) the pairing follows what CSP5 expects, else what the lookup table has.
    """
    from concurrent.futures import ThreadPoolExecutor

    there = {key[len(PEAKS):-len(".json")] for key in remote_files_of_quickcheck(s3, bucket)}
    todo = [(sid, cids[0]) for sid, cids in members.items() if sid in there and len(cids) == 1 and cids[0] in codes]
    shifts = []

    def keep(sid: str, cid: str, found: list[tuple]) -> None:
        for atom, nucleus, ppm, solvent in found:
            shifts.append({"compound_id": cid, "sample_id": sid, "origin": AUTOMATIC, "method": CSP5 if predictions else LOOKUP, "nucleus": nucleus,
                           "atom": structures[cid].groups.index(structures[cid].groups[atom]), "shift": ppm, "solvent": standard(solvent)})

    with ThreadPoolExecutor(sources.READERS) as pool:
        peaks = zip(todo, pool.map(lambda x: read_json(s3, bucket, f"{PEAKS}{x[0]}.json"), todo))
        spectra = ((sid, cid, scales.apply(sid, picked), picked.get("correlations", [])) for (sid, cid), picked in peaks)
        if predictions:
            shifts = by_likelihood(list(spectra), structures, codes, reference, predictions, jobs, keep, shifts)
        else:
            for sid, cid, usable, correlations in spectra:
                keep(sid, cid, match_sample(structures[cid], codes[cid], usable, correlations, reference))
    print("; ".join(f"{n} spectra {what}" for what, n in scales.counts.items()), flush=True)
    print(f"matched the peaks of {len({s['sample_id'] for s in shifts})} of {len(todo)} samples", flush=True)
    return shifts


def doubt_authors(by_author: list[dict], structures: dict[str, Numbered], codes: dict[str, dict], reference: table.Table,
                  predictions, jobs: int) -> None:
    """Mark in `doubt` what contradicts both CSP5 and nmrshiftdb2."""
    from app.modules.hose.csp5 import MAX_ATOMS as LARGEST, solvent_name

    files = defaultdict(list)
    for s in by_author:
        if structures[s["compound_id"]].mol.GetNumAtoms() <= LARGEST:
            files[s["sample_id"], s["compound_id"], s["file"], s["solvent"]].append(s)
    predictions.add(((structures[cid].smiles, solvent_name(solvent)) for _, cid, _, solvent in files), jobs)
    for (_, cid, _, solvent), signals in files.items():
        if expected := predictions.get(structures[cid].smiles, solvent_name(solvent)):
            given = [(structures[cid].skeleton, codes[cid][s["atom"]], s["nucleus"], s["shift"],
                      e.shift if (e := expected[s["nucleus"]].get(s["atom"])) else None) for s in signals]
            for s, doubt in zip(signals, contradictions.far_from_both(given, reference)):
                s["doubt"] = doubt


def by_likelihood(samples: list[tuple], structures: dict[str, Numbered], codes: dict[str, dict], reference: table.Table,
                  predictions, jobs: int, keep, shifts: list[dict]) -> list[dict]:
    """The same with CSP5: predict every compound in the solvents it was measured in, then match."""
    from app.modules.hose import csp5, likelihood

    samples = [(sid, cid, spectra, correlations, csp5.solvent_name(spectra[0]["solvent"])) for sid, cid, spectra, correlations in samples
               if spectra and structures[cid].mol.GetNumAtoms() <= csp5.MAX_ATOMS]
    predictions.add(((structures[cid].smiles, solvent) for _, cid, _, _, solvent in samples), jobs)
    doubts: Counter = Counter()
    for sid, cid, spectra, correlations, solvent in samples:
        if expected := predictions.get(structures[cid].smiles, solvent):
            found = likelihood.match_sample(structures[cid], codes[cid], spectra, correlations, reference, expected)
            doubts.update(m.doubt for m in found if m.doubt)
            keep(sid, cid, [m[:4] for m in found if not m.doubt])
    kept = likelihood.between_samples(shifts)
    doubts[likelihood.AGAINST_SAMPLE] = len(shifts) - len(kept)
    print("; ".join(f"{n} matches held back: {why}" for why, n in doubts.items()), flush=True)
    return kept


def remote_files_of_quickcheck(s3, bucket: str) -> list[str]:
    pages = s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=PEAKS)
    return [o["Key"] for page in pages for o in page.get("Contents", [])]


def read_reference(path: Path | None) -> list[dict]:
    """nmrshiftdb2's entries: number, structure and one value per signal and spectrum."""
    entries = []
    for entry, spectra in sources.nmrshiftdb2(path or sources.nmrshiftdb2_file()):
        numbered = number(spectra[0].mol)
        if not numbered or numbered[0].mol.GetNumAtoms() > MAX_ATOMS:
            continue
        structure, atoms = numbered
        entries.append({"id": entry, "smiles": structure.smiles, "skeleton": structure.skeleton, "shifts": [
            (atom, nucleus, ppm, standard(s.solvent)) for s in spectra
            for atom, nucleus, ppm in per_signal(structure.groups, [(atoms[a], n, p) for a, n, p in s.shifts if a in atoms])]})
    return entries


def compound_rows(compounds: list[dict], structures: dict[str, Numbered], numbers: dict[str, int], codes: dict[str, dict],
                  shifts: list[dict]) -> tuple[list[dict], dict]:
    chosen = [c for c in compounds if c["compound_id"] in structures]
    similar, mean = diversity.compounds([structures[c["compound_id"]].mol for c in chosen])
    skeletons = {cid: s.skeleton for cid, s in structures.items()}
    surroundings = diversity.own_environments(codes, skeletons)
    signals = Counter((cid, origin, nucleus) for cid, origin, nucleus, _ in
                      {(s["compound_id"], s["origin"], s["nucleus"], s["atom"]) for s in shifts})
    rows = []
    for c, found in zip(chosen, similar):
        cid = c["compound_id"]
        near = found.pop("nearest")
        rows.append({**{k: c.get(k, "") for k in COMPOUND_COLUMNS}, **found, "molregno": numbers.get(cid, ""),
                     "smiles": structures[cid].smiles, "carbons": len(codes.get(cid, ())),
                     "nearest_compound": chosen[near]["compound_id"] if near is not None else "",
                     **{f"{origin}_{nucleus}": signals[cid, origin, nucleus] for origin in (AUTHOR, AUTOMATIC) for nucleus in table.NUCLEI},
                     "environments": surroundings.get(cid, (0, 0))[0], "own_environments": surroundings.get(cid, (0, 0))[1]})
    sizes = Counter(r["group"] for r in rows)
    return rows, {"mean_similarity": round(mean, 3), "groups": len(sizes), "alone": sum(n == 1 for n in sizes.values()),
                  "scaffolds": len({r["scaffold"] for r in rows if r["scaffold"]}),
                  "without_ring": sum(not r["scaffold"] for r in rows),
                  "nearest_similarity": [sum(min(int(r["nearest_similarity"] * 10 + 1e-9), 9) == n for r in rows) for n in range(10)]}


def write_lookup(db: sqlite3.Connection, tables: dict[str, table.Table]) -> int:
    db.execute(table.SCHEMA)
    marks = ", ".join("?" * len(table.COLUMNS))
    for basis, content in tables.items():
        db.executemany(f"insert into lookup values ({marks})", content.rows(basis))
    db.commit()
    return db.execute("select count(*) from lookup").fetchone()[0]


def csv_gz(rows: list[dict], columns: list[str]) -> bytes:
    text = io.StringIO(newline="")
    writer = csv.DictWriter(text, columns, extrasaction="ignore", restval="")
    writer.writeheader()
    writer.writerows(rows)
    return gzip.compress(text.getvalue().encode(), 6, mtime=0)


def use_of(group: testgroup.Group | None, skeleton: str, sample: str) -> str:
    if group is None or not group.out(skeleton, sample):
        return ""
    return TESTED if group.tests(skeleton, sample) else LEFT_OUT


def judge(everything: list[tuple], doubts: list[tuple], uses: list[str]) -> tuple[dict, dict]:
    """How well the shifts predict, for the summary, and the ranges to give with predictions.

    The table that is judged has nothing of the test group. Tested are its signals, also those that contradict others.
    Without a test group these are signals of nmrshiftdb2 and those of the authors, each without its own constitution.
    """
    free = [(s, doubt) for s, (doubt, _), use in zip(everything, doubts, uses) if not use]
    sure = [s for s, doubt in free if not doubt]
    fixed = any(uses)
    pool = [s for s, use in zip(everything, uses) if use == TESTED] if fixed else [s for s, _ in free]
    tests = {REFERENCE: [s for s in pool if s[0] == REFERENCE], "dataset, assigned by authors": [s for s in pool if s[0] == AUTHOR],
             **({"dataset, matched by program": [s for s in pool if s[0] == AUTOMATIC]} if fixed else {})}
    tests = {name: evaluate.sample(signals) for name, signals in tests.items()}
    teaching = evaluate.sample([s for s in sure if s[0] == REFERENCE]) + [s for s in sure if s[0] == AUTHOR]
    result = []
    for name, chosen in ((REFERENCE, lambda origin: origin == REFERENCE), ("dataset", lambda origin: origin != REFERENCE), ("all", bool)):
        judged = table.of(s for s in sure if chosen(s[0]))
        result += evaluate.predictions({name: judged}, tests)
    within, inside = evaluate.with_ranges(judged, teaching, tests)
    return {"test_group": fixed, "prediction": result, "ranges": inside}, within


def build(a, rules, s3=None) -> int:
    s3 = s3 or connect()
    root = Path(a.root)
    root.mkdir(parents=True, exist_ok=True)
    compounds, links, index = (read_table(s3, a.bucket, key)[0] for key in (COMPOUNDS, LINKS, INDEX))
    if not compounds:
        raise UsageError(f"{COMPOUNDS} is missing: run dataset compounds first")
    members: dict[str, list[str]] = defaultdict(list)
    for row in links:
        if row["compound_id"]:
            members[row["sample_id"]].append(row["compound_id"])

    structures = number_all(compounds, a.jobs)
    part = root / (DATABASE + ".part")
    db, numbers, refused = registry.register(part, [(c, structures[c["compound_id"]]) for c in compounds if c["compound_id"] in structures])
    print(f"registered {len(numbers)} of {len(compounds)} compounds", flush=True)

    entries = [] if a.without_nmrshiftdb2 else read_reference(a.nmrshiftdb2)
    store = CodeStore(root / "codes.sqlt")
    small = {cid: s.smiles for cid, s in structures.items() if s.mol.GetNumAtoms() <= MAX_ATOMS}
    by_smiles = store.get([*small.values(), *(e["smiles"] for e in entries)], a.jobs)
    codes = {cid: by_smiles[s] for cid, s in small.items() if s in by_smiles}
    entries = [e for e in entries if e["smiles"] in by_smiles]

    by_author, unmatched = assigned_by_people(s3, a.bucket, index, members, structures, root)
    scales = Scales.read(s3, a.bucket)
    by_author = [s for s in by_author if s["compound_id"] in codes and s["sample_id"] not in scales.disputed | scales.left_out]
    reference = [(REFERENCE, e["skeleton"], by_smiles[e["smiles"]][atom], nucleus, ppm) for e in entries for atom, nucleus, ppm, _ in e["shifts"]]
    by_author = without_contradictions(by_author, structures, codes, table.of(reference))
    print(f"authors assigned {len(by_author)} signals in {len({s['sample_id'] for s in by_author})} samples", flush=True)

    # the parts of the lookup table: (origin, skeleton, codes of the atom, nucleus, shift)
    def of_dataset(shifts: list[dict]) -> list[tuple]:
        return [(s["origin"], structures[s["compound_id"]].skeleton, codes[s["compound_id"]][s["atom"]], s["nucleus"], s["shift"]) for s in shifts]

    predictions = None
    if a.csp5:
        from app.modules.hose.csp5 import Predictions  # only this option needs the csp5 package

        predictions = Predictions(root / "csp5.sqlt")
        doubt_authors(by_author, structures, codes, table.of(reference), predictions, a.jobs)
    people = agreeing(reference + of_dataset([s for s in by_author if not s.get("doubt", NO_DOUBT)[0]]))
    by_match = matched(s3, a.bucket, members, structures, codes, table.of(people), scales, predictions, a.jobs)
    shifts = by_author + by_match
    everything = reference + of_dataset(shifts)
    known = [NO_DOUBT] * len(reference) + [s.get("doubt", NO_DOUBT) for s in shifts]
    believed = table.of(s for s, (doubt, _) in zip(everything, known) if not doubt)
    doubts = [k if k[0] else found for k, found in zip(known, contradictions.flags(everything, believed))]
    sure = [s for s, (doubt, _) in zip(everything, doubts) if not doubt]
    tables = {"nmrshiftdb2": table.of(s for s in sure if s[0] == REFERENCE), "dataset": table.of(s for s in sure if s[0] != REFERENCE), "all": table.of(sure)}
    group = testgroup.read(s3, a.bucket, index)
    uses = [use_of(group, skeleton, sample) for (_, skeleton, *_), sample in zip(everything, [""] * len(reference) + [s["sample_id"] for s in shifts])]
    doubts_of_reference, doubts_of_dataset = doubts[:len(reference)], doubts[len(reference):]

    db.executescript(SCHEMA)
    for cid, found in codes.items():
        s = structures[cid]
        sizes = Counter(s.groups)
        db.executemany("insert into atoms values (?, ?, ?, ?, ?, ?, ?)",
                       [(cid, atom, sizes[s.groups[atom]], s.mol.GetAtomWithIdx(atom).GetTotalNumHs(), of_pair(pair), *pair) for atom, pair in found.items()])
    db.executemany("insert into shifts values (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                   [(s["origin"], s["compound_id"], s["sample_id"], structures[s["compound_id"]].skeleton, s["nucleus"], s["atom"], s["shift"],
                     s["solvent"], of_pair(pair), *pair, doubt, s.get("method", ""), use) for s, (doubt, _), use in zip(shifts, doubts_of_dataset, uses[len(reference):])
                    for pair in [codes[s["compound_id"]][s["atom"]]]])
    entry_signals = [(e, *signal) for e in entries for signal in e["shifts"]]  # in the order of `reference`
    db.executemany("insert into shifts values (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                   [(REFERENCE, "", e["id"], e["skeleton"], nucleus, atom, ppm, solvent, of_pair(pair), *pair, doubt, "", use)
                    for (e, atom, nucleus, ppm, solvent), (doubt, _), use in zip(entry_signals, doubts_of_reference, uses) for pair in [by_smiles[e["smiles"]][atom]]])
    listed = [{"origin": REFERENCE, "reference": e["id"], "nucleus": nucleus, "atom": atom, "shift": ppm, "expected": expected, "flag": doubt,
               "code_2D": by_smiles[e["smiles"]][atom][1]}
              for (e, atom, nucleus, ppm, _), (doubt, expected) in zip(entry_signals, doubts_of_reference) if doubt]
    listed += [{**s, "reference": s["sample_id"], "expected": expected, "flag": doubt, "code_2D": codes[s["compound_id"]][s["atom"]][1]}
               for s, (doubt, expected) in zip(shifts, doubts_of_dataset) if doubt]
    print(f"{len(listed)} shifts contradict others and stay out of the lookup table", flush=True)
    size = write_lookup(db, tables)
    print(f"lookup table: {size} rows", flush=True)
    known_codes = tables["nmrshiftdb2"].known() if entries else None
    del tables, sure  # the judged tables need the memory
    judged, within = judge(everything, doubts, uses)
    ranges.write(db, within)

    rows, alike = compound_rows(compounds, structures, numbers, codes, shifts)
    skeletons = {cid: s.skeleton for cid, s in structures.items()}
    summary = {
        "version": VERSION, "compounds": len(compounds), "registered": len(numbers), "refused": refused,
        "unreadable": [c["compound_id"] for c in compounds if c["compound_id"] not in structures],
        "without_codes": [cid for cid in structures if cid not in codes], "drawing_fits_no_compound": unmatched,
        "signals": {f"{o} {n}": c for (o, n), c in sorted(Counter((x[0], x[3]) for x in everything).items())},
        "samples": {o: len({s["sample_id"] for s in shifts if s["origin"] == o}) for o in (AUTHOR, AUTOMATIC)},
        "scales": dict(scales.counts), "contradictions": dict(Counter(f"{x['origin']} {x['nucleus']}: {x['flag']}" for x in listed)), "compounds_with_shifts": len({s["compound_id"] for s in shifts}), "nmrshiftdb2_entries": len(entries), "lookup_rows": size,
        "compound_diversity": alike,
        "environments": diversity.environments(codes, skeletons, known_codes),
        "growth": diversity.growth(codes),
        "matching_against_authors": evaluate.matching(by_author, by_match),
        **judged,
    }
    db.execute("create table about (key text primary key, value text)")
    db.executemany("insert into about values (?, ?)", [(k, json.dumps(v)) for k, v in summary.items()])
    db.commit()
    db.execute("vacuum")
    db.close()
    part.replace(root / DATABASE)

    extended = [{**s, "equivalent_atoms": structures[s["compound_id"]].groups.count(structures[s["compound_id"]].groups[s["atom"]]),
                 "hybridisation": of_pair(codes[s["compound_id"]][s["atom"]]), "code_3D": codes[s["compound_id"]][s["atom"]][0], "code_2D": codes[s["compound_id"]][s["atom"]][1], "flag": doubt, "test": use}
                for s, (doubt, _), use in zip(shifts, doubts_of_dataset, uses[len(reference):])]
    outputs = {"compounds.csv": table_bytes(rows, COMPOUND_COLUMNS), "shifts.csv.gz": csv_gz(extended, SHIFT_COLUMNS),
               "contradictions.csv": table_bytes(listed, CONTRADICTION_COLUMNS),
               "summary.json": json.dumps(summary, indent=1).encode(),
               "report.html": report.page(summary).encode()}
    for name, body in outputs.items():
        (root / name).write_bytes(body)
    if a.upload:
        packed = root / (DATABASE + ".gz")
        with open(root / DATABASE, "rb") as source, gzip.open(packed, "wb", 5) as target:
            shutil.copyfileobj(source, target, 1 << 20)
        s3.upload_file(os.fspath(packed), a.bucket, f"{OUT}{DATABASE}.gz")
        for name, body in outputs.items():
            s3.put_object(Bucket=a.bucket, Key=OUT + name, Body=body)
        print(f"uploaded to {a.bucket}/{OUT}", flush=True)
    evaluate.show(summary)
    return 0
