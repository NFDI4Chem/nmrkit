"""Give the samples of a journal their structures, after the import.

Folders of a paper's raw data name a compound by its number in the paper. This reads the supporting information of each
paper once more, without touching the spectra, and fills in the compounds of samples that have none yet. Run it
again with --again when labels.py has become better: it then replaces the compounds it found before.
With --articles it also reads the articles in a folder, and then looks only at the papers it has one of. `dataset
articles` fills such a folder with open articles. --dry-run writes what would be found to a table and changes nothing,
so that it can be checked against the spectra; --leave-out takes the samples that failed the check.
Only the tables of originals change. What was found per paper is kept in the cache, so a stopped run goes on.

Some authors numbered their raw data differently from the printed paper. original/_sources/<source>/numbers.json says
so per paper: {"<doi>": {"<number in the raw data>": "<number in the paper>"}}, or "" when the right number is not
known. Such a sample gets no compound.
"""

from __future__ import annotations

import concurrent.futures as futures
import json
import re
from pathlib import Path

from app.modules.dataset.articles import articles_in
from app.modules.dataset.common import UsageError, norm
from app.modules.dataset.importer import EVIDENCE, ORIGINAL, PUBLIC
from app.modules.dataset.labels import atoms
from app.modules.dataset.registry import EVIDENCE_COLUMNS, INDEX_COLUMNS, write_csv
from app.modules.dataset.sources import load_source
from app.modules.dataset.sources.acs import NO_NUMBER, NO_STRUCTURE, Acs, label_of
from app.modules.dataset.storage import connect, remote_files
from app.modules.dataset.tables import merge_table, read_table

FOUND_IN = "supporting information: "
TELLING = {"19F": "F", "31P": "P", "11B": "B", "77Se": "Se", "29Si": "Si"}  # nuclei that few compounds have
FIELDS = ("smiles", "inchi", "inchikey", "formula")
NUMBERS = "original/_sources/{}/numbers.json"
WRONG_NUMBER = "the raw data use other numbers than the paper, and this one is not known"
RENUMBERED = "number {} in the paper, by its printed 13C shifts"


def read_numbers(s3, bucket: str, source: str) -> dict[str, dict[str, str]]:
    """The papers whose raw data use other compound numbers than the paper."""
    key = NUMBERS.format(source)
    if key not in remote_files(s3, bucket, key):
        return {}
    return json.loads(s3.get_object(Bucket=bucket, Key=key)["Body"].read())


def renumbered(found: dict[str, dict], numbers: dict[str, str]) -> dict[str, dict]:
    """The matches by the numbers of the raw data, when these are not the paper's."""
    out = dict(found)
    for label, number in numbers.items():
        out.pop(label, None)
        if not number:
            out[label] = {**dict.fromkeys((*FIELDS, "name", "evidence"), ""), "review": WRONG_NUMBER}
        elif match := found.get(number):
            remarks = (match["review"], RENUMBERED.format(number))
            out[label] = {**match, "review": "; ".join(r for r in remarks if r)}
    return out


def suited(match: dict | None, nuclei: str) -> dict | None:
    """The match without its compound, if that lacks an element of the spectra: a 19F spectrum of phenol. `nuclei`: '1H;1H-13C'."""
    if not match or not match["inchikey"]:
        return match
    has = atoms(match["formula"])
    if not (missing := [n for n, element in TELLING.items() if n in re.split(r"[;-]", nuclei) and not has[element]]):
        return match
    remark = f"the compound found has no element for the {missing[0]} spectrum"
    return {**match, **dict.fromkeys((*FIELDS, "name"), ""), "review": "; ".join(x for x in (match["review"], remark) if x)}


def update(row: dict, label: str, match: dict | None) -> dict:
    """The index row with what the paper says about its compound."""
    row = {**row, **dict.fromkeys(FIELDS, "")}
    missing = NO_NUMBER if label == row["original_name"] and NO_NUMBER in row["review"] else NO_STRUCTURE.format(label)
    review = []
    row["compound_name"] = row["original_name"]
    if match:
        row["compound_name"] = match["name"] or row["original_name"]
        row |= {k: match[k] for k in FIELDS if match[k]}
        review = [match["review"]]
    if not row["inchikey"]:
        review.insert(0, missing)
    # other remarks, such as damaged files, stay
    kept = [r for r in row["review"].split("; ") if r.startswith(("CAS ", "several CAS")) or r.endswith("published zip are damaged")]
    row["review"] = "; ".join(r for r in [*review, *kept] if r)
    return row


def proof(sid: str, match: dict | None) -> list[dict]:
    if not match or not match["name"] and not match["inchikey"]:
        return []
    return [dict(zip(EVIDENCE_COLUMNS, [sid, "name", match["name"] or match["inchikey"], "", "1", FOUND_IN + (match["evidence"] or "name only")]))]


def run(a, rules, s3=None, source: Acs | None = None) -> int:
    s3 = s3 or connect()
    source = source or load_source(a.source, a.cache)
    if not isinstance(source, Acs):
        raise UsageError(f"{a.source} states its compounds itself")
    left_out = set(Path(a.leave_out).read_text(encoding="utf-8").split()) if getattr(a, "leave_out", None) else set()
    dry_run = getattr(a, "dry_run", None)
    papers: dict[str, list[dict]] = {}
    for row in read_table(s3, a.bucket, ORIGINAL)[0]:
        if row["source"] == source.name and (not a.papers or row["doi"] in a.papers) and (label_of(row) if not a.again else True):
            papers.setdefault(row["doi"], []).append(row)
    articles = {}
    if getattr(a, "articles", None):
        articles = articles_in(a.articles, set(papers))
        papers = {doi: rows for doi, rows in papers.items() if doi in articles}
    if not papers:
        print("no samples to match")
        return 0
    proofs: dict[str, list[dict]] = {}
    for row in read_table(s3, a.bucket, EVIDENCE)[0]:
        proofs.setdefault(row["id"], []).append(row)
    public = {r["id"]: r for r in read_table(s3, a.bucket, PUBLIC)[0]}
    programs = {i: norm(f"{r['pulse_programs']} {r['solvent']}") for i, r in public.items()}
    items = dict(source.papers())
    numbers = read_numbers(s3, a.bucket, source.name)

    def look(doi: str) -> dict[str, dict]:
        own = numbers.get(doi, {})
        labels = list(dict.fromkeys(y for r in papers[doi] if (x := label_of(r, a.again)) and (y := own.get(x, x))))
        return renumbered(source.matches(doi, items[doi], labels, a.again, articles.get(doi, [])) if labels else {}, own)

    changed: list[dict] = []
    candidates: list[dict] = []
    failed = total = with_structure = 0

    def merge() -> None:
        ids = {r["id"] for r in changed}
        new = [p for r in changed for p in r.pop("proofs")]
        merge_table(s3, a.bucket, EVIDENCE, new, ids, EVIDENCE_COLUMNS)
        merge_table(s3, a.bucket, ORIGINAL, changed, ids, INDEX_COLUMNS)
        print(f"{len(ids)} samples written to the tables of {a.bucket}", flush=True)
        changed.clear()

    with futures.ThreadPoolExecutor(a.workers) as pool:
        jobs = {pool.submit(look, doi): doi for doi in papers if doi in items}
        for n, job in enumerate(futures.as_completed(jobs), 1):
            doi = jobs[job]
            if error := job.exception():
                failed += 1
                print(f"FAILED  {doi}: {type(error).__name__}: {error}", flush=True)
                continue
            found = job.result()
            hits = 0
            for row in papers[doi]:
                if not (label := label_of(row, a.again)):
                    continue
                match = suited(found.get(label), public.get(row["id"], {}).get("nuclei", ""))
                if row["id"] in left_out:
                    match = {**(match or {}), **dict.fromkeys((*FIELDS, "name"), ""), "review": "the structure found does not fit the spectra"}
                new = update(row, label, match)
                hits += bool(new["inchikey"])
                name = norm((match or {}).get("name", ""))
                if len(name) >= 4 and name in programs.get(row["id"], ""):
                    print(f"{row['id']}  LOOK AT  the compound's name is in anonymised/index.csv")
                if dry_run:
                    if new["inchikey"]:
                        candidates.append({**new, "extra_clues": (match or {}).get("evidence", "")})
                elif new != row:
                    old = [p for p in proofs.get(row["id"], []) if not p["found_in"].startswith(FOUND_IN)]
                    changed.append({**new, "proofs": old + proof(row["id"], match)})
            total += len(papers[doi])
            with_structure += hits
            print(f"{doi}  {hits} of {len(papers[doi])} samples have a structure", flush=True)
            if len(changed) >= a.merge_every:
                merge()
    if changed:
        merge()
    if dry_run:
        write_csv(Path(dry_run), candidates, INDEX_COLUMNS)
    print(f"{with_structure} of {total} samples have a structure, {failed} papers failed")
    return 1 if failed else 0
