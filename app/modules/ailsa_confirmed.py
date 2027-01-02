"""Give samples without a compound the structures that AILSA proposed and that two people have confirmed.

A proposal is entered if

- two different named people find it correct, and nobody finds it incorrect. Newcomers (see people.py) cannot confirm it, but if one of them finds it
  incorrect, it is left for you to decide;
- the sample has had no compound until now;
- it has been compared with the paper, and the paper does not contradict it. The table --papers says so. It is a file on your
  computer and is never stored in the bucket, because the people who judge the proposals must not see its answers.

Only the structure is entered. The peaks that AILSA assigned to its atoms stay with its run. The index says that the structure is
AILSA's proposal and who confirmed it, and the history of the sample keeps the same.

Without --apply the command only shows what it would do. Run it again whenever there are new confirmations: what has been entered
before is left alone. If somebody finds an entered structure incorrect later on, it is listed, but it stays until a person decides.
"""

from __future__ import annotations

import csv
import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace

from app.modules import history
from app.modules.ailsa_runs import PROPOSALS
from app.modules.dataset import compounds
from app.modules.dataset.common import UsageError
from app.modules.dataset.importer import EVIDENCE, ORIGINAL
from app.modules.dataset.labels import facts
from app.modules.dataset.match import FIELDS
from app.modules.dataset.registry import EVIDENCE_COLUMNS, INDEX_COLUMNS
from app.modules.dataset.storage import connect
from app.modules.dataset.tables import merge_table, read_table
from app.modules.people import is_newcomer

REVIEWS = "reviews/"
NEEDED = 2  # so many different people have to find a structure correct; as in the browser's reviewing.js
REMARK = "structure proposed by AILSA"
AGREES = {"same", "not checkable"}  # verdicts of the comparison with the paper that do not stop a proposal
ENTER, WAITS, HELD, KNOWN, ENTERED, DOUBTED = "enter", "waits", "held", "known", "entered", "doubted"
HEADINGS = {ENTER: "To be entered", HELD: "Confirmed, but not entered: for you to decide", DOUBTED: "Entered earlier, no longer confirmed: for you to decide",
            KNOWN: "Confirmed, but the sample has another compound now", ENTERED: "Entered earlier", WAITS: "Not confirmed yet"}


@dataclasses.dataclass
class Case:
    """What is to be done with one proposal."""

    case: str
    sample: str
    what: str
    why: str = ""
    structure: dict | None = None
    people: tuple[str, ...] = ()


def standing(proposed: str, reviews: dict[str, dict]) -> tuple[str, list[str], list[str]]:
    """'confirmed', 'disputed' or 'open' as the browser shows it, the named people who confirmed the structure `proposed`, and the newcomers who find it incorrect.

    `reviews` has the review of each person. One of an earlier proposal says nothing about this one.
    """
    now = {person: r["verdict"] for person, r in reviews.items() if r.get("proposed") == proposed}
    named = {person: verdict for person, verdict in now.items() if person and not is_newcomer(person)}
    agree = sorted(person for person, verdict in named.items() if verdict == "correct")
    doubt = sorted(person for person, verdict in now.items() if verdict == "wrong" and person not in named)
    if "wrong" in named.values():
        return "disputed", agree, doubt
    return "confirmed" if len(agree) >= NEEDED else "open", agree, doubt


def read_json(s3, bucket: str, key: str) -> dict:
    try:
        return json.loads(s3.get_object(Bucket=bucket, Key=key)["Body"].read())
    except s3.exceptions.NoSuchKey:
        return {}


def read_reviews(s3, bucket: str, prefix: str = REVIEWS) -> dict[str, dict[str, dict]]:
    """Case to the review of each login."""
    found: dict[str, dict[str, dict]] = {}
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
        for entry in page.get("Contents", []):
            theirs = read_json(s3, bucket, entry["Key"])
            for case, review in theirs.get("reviews", {}).items():
                found.setdefault(case, {})[theirs["person"]] = review
    return found


def read_papers(path: Path) -> dict[str, dict]:
    """Case to its row in the comparison with the papers."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        table = {row["case"]: row for row in csv.DictReader(f)}
    if missing := {"verdict", "ailsa_proposal"} - set(next(iter(table.values()), {})):
        raise UsageError(f"{path} lacks the columns {', '.join(sorted(missing))}")
    return table


def structure_of(smiles: str) -> dict | None:
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    return facts(Chem.MolFromSmiles(smiles))


def open_stereo(smiles: str) -> bool:
    """Whether the structure has centres or double bonds whose configuration nobody has stated."""
    from rdkit import Chem

    found = Chem.FindPotentialStereo(Chem.MolFromSmiles(smiles))
    return any(x.specified == Chem.StereoSpecified.Unspecified for x in found)


def against_paper(row: dict | None, structure: dict) -> str:
    """Why the comparison with the paper stops a proposal, or nothing."""
    compared = structure_of(row["ailsa_proposal"]) if row and row["ailsa_proposal"] else None
    if not compared or compared["inchikey"] != structure["inchikey"]:
        return "this structure has not been compared with the paper"
    if row["verdict"] in AGREES:
        return ""
    return f"the comparison with the paper says: {row['verdict']}" + (f" ({row['note']})" if row.get("note") else "")


def judge(run: dict, reviews: dict[str, dict], row: dict | None, paper: dict | None) -> Case:
    """`row` is that of the sample in the index, `paper` that of the case in the comparison with the papers."""
    state, people, doubters = standing(run["proposed"], reviews)
    structure = structure_of(run["proposed"])
    case = Case(run["case"], run["sample"], WAITS, structure=structure, people=tuple(people))
    ours = bool(row and REMARK in row["review"])
    if ours and row["inchikey"]:
        if state != "confirmed" or doubters:
            case.what, case.why = DOUBTED, "somebody finds it incorrect" if state == "disputed" or doubters else "confirmations were taken back"
        elif not structure or structure["inchikey"] != row["inchikey"]:
            case.what, case.why = DOUBTED, "AILSA proposes another structure now"
        else:
            case.what = ENTERED
    elif state != "confirmed":
        case.why = "disputed" if state == "disputed" else f"{len(people)} of {NEEDED} confirmations"
    elif not row:
        case.what, case.why = KNOWN, "the sample is not in the index any more"
    elif row["inchikey"] or row["smiles"]:
        same = structure and row["inchikey"][:14] == structure["inchikey"][:14]
        case.what, case.why = KNOWN, "it was named in another way, with the same constitution" if same else "it was named in another way, with another structure"
    elif not structure:
        case.what, case.why = HELD, "the structure cannot be read"
    elif doubters:
        case.what, case.why = HELD, "a newcomer finds it incorrect: " + ", ".join(doubters)
    elif why := against_paper(paper, structure):
        case.what, case.why = HELD, why
    else:
        case.what = ENTER
    return case


def new_row(row: dict, case: Case, remark: str = "") -> dict:
    """The row in the index with the structure and where it comes from. The remark that it is missing goes, other remarks stay."""
    from app.modules.dataset.sources.acs import NO_NUMBER, NO_STRUCTURE

    lacks = NO_STRUCTURE.partition("{")[0]
    kept = [r for r in row["review"].split("; ") if r and r != NO_NUMBER and not r.startswith(lacks)]
    return {**row, **{k: case.structure[k] for k in FIELDS}, "review": "; ".join([remark or origin(case), *kept])}


def origin(case: Case) -> str:
    stereo = ", stereochemistry not determined" if open_stereo(case.structure["smiles"]) else ""
    return f"{REMARK} ({case.case}), confirmed by {' and '.join(case.people)}{stereo}"


def show(cases: list[Case]) -> None:
    for what, heading in HEADINGS.items():
        chosen = [c for c in cases if c.what == what]
        if not chosen:
            continue
        print(f"{heading}: {len(chosen)}")
        for c in chosen if what not in {WAITS, ENTERED} else []:
            about = f"  {c.structure['formula']}  {c.structure['smiles']}" if c.structure else ""
            print(f"  {c.case}  {c.sample}{about}  confirmed by {', '.join(c.people) or 'nobody'}" + (f"\n      {c.why}" if c.why else ""))


def write(s3, a, rows: dict[str, dict], chosen: list[Case], remark=origin) -> None:
    """`remark` says for a case where its structure comes from."""
    ids = {c.sample for c in chosen}
    proofs = [dict(zip(EVIDENCE_COLUMNS, [c.sample, "name", c.structure["inchikey"], "", "1", remark(c)])) for c in chosen]
    old = [p for p in read_table(s3, a.bucket, EVIDENCE)[0] if p["id"] in ids]
    merge_table(s3, a.bucket, EVIDENCE, old + proofs, ids, EVIDENCE_COLUMNS)
    merge_table(s3, a.bucket, ORIGINAL, [new_row(rows[c.sample], c, remark(c)) for c in chosen], ids, INDEX_COLUMNS)
    print(f"{len(ids)} samples written to the tables of {a.bucket}")


def without_compound(s3, bucket: str, samples: set[str]) -> bool:
    """Whether the tables of compounds do not know yet that these samples have one, also because an earlier run was cut off."""
    return any(link["sample_id"] in samples and not link["compound_id"] for link in read_table(s3, bucket, compounds.LINKS)[0])


def enter(a, rules, s3=None) -> int:
    s3 = s3 or connect()
    papers = read_papers(a.papers)
    reviews = read_reviews(s3, a.bucket)
    rows = {r["id"]: r for r in read_table(s3, a.bucket, ORIGINAL)[0]}
    runs = [r for r in read_json(s3, a.bucket, PROPOSALS).get("runs", []) if r["proposed"]]
    cases = [judge(r, reviews.get(r["case"], {}), rows.get(r["sample"]), papers.get(r["case"])) for r in runs]
    print(f"{len(cases)} proposals")
    show(cases)
    chosen = [c for c in cases if c.what == ENTER]
    if not a.apply:
        print("Nothing was changed." + (" Add --apply to enter the structures." if chosen else ""))
        return 0
    history.begin("ailsa enter", a.by, a.why or "structures proposed by AILSA and confirmed by two people")
    if chosen:
        write(s3, a, rows, chosen)
    if chosen or without_compound(s3, a.bucket, {c.sample for c in cases if c.what == ENTERED}):
        compounds.run(SimpleNamespace(bucket=a.bucket, look_up=False), None, s3=s3)
    return 0
