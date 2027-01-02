"""`matches enter`: give samples the compounds that `matches find` proposed and that two people have confirmed.

The rule is that of AILSA's proposals (see ailsa_confirmed.py): two different named people find the structure correct, and nobody finds it
incorrect. Newcomers cannot confirm, but if one of them finds it incorrect, it is left for you to decide. Only the structure is entered. The
index says where it comes from and who confirmed it, and the history of the sample keeps the same.

Without --apply the command only shows what it would do. Run it again whenever there are new confirmations.
"""

from __future__ import annotations

import collections
import gzip
import json
from types import SimpleNamespace

from app.modules import history
from app.modules.ailsa_confirmed import DOUBTED, ENTER, ENTERED, HELD, KNOWN, WAITS, Case, open_stereo, read_reviews, show, standing, structure_of, without_compound, write
from app.modules.dataset import compounds
from app.modules.dataset.importer import ORIGINAL
from app.modules.dataset.storage import connect
from app.modules.dataset.tables import read_table

PROPOSALS, REVIEWS = "matches/proposals.json.gz", "matches/reviews/"
REMARK = "structure proposed by comparing peak lists"


def read_proposals(data: bytes | None) -> dict:
    return json.loads(gzip.decompress(data)) if data else {"matches": []}


def judge(match: dict, reviews: dict[str, dict], row: dict | None) -> Case:
    """`row` is that of the sample in the index."""
    state, people, doubters = standing(match["proposed"], reviews)
    case = Case("match", match["sample"], WAITS, structure=structure_of(match["proposed"]), people=tuple(people))
    if row and row["inchikey"] and REMARK in row["review"]:
        case.what = ENTERED
        if state != "confirmed" or doubters or not case.structure or case.structure["inchikey"] != row["inchikey"]:
            case.what, case.why = DOUBTED, "somebody disagrees, or the proposal has changed"
    elif state != "confirmed":
        case.why = "disputed" if state == "disputed" else "not confirmed by two people"
    elif not row or row["inchikey"] or row["smiles"]:
        case.what, case.why = KNOWN, "it was named in another way" if row else "the sample is not in the index any more"
    elif not case.structure:
        case.what, case.why = HELD, "the structure cannot be read"
    elif doubters:
        case.what, case.why = HELD, "a newcomer finds it incorrect: " + ", ".join(doubters)
    else:
        case.what = ENTER
    return case


def enter(a, rules, s3=None) -> int:
    s3 = s3 or connect()
    try:
        matches = read_proposals(s3.get_object(Bucket=a.bucket, Key=PROPOSALS)["Body"].read())["matches"]
    except s3.exceptions.NoSuchKey:
        matches = []
    reviews = read_reviews(s3, a.bucket, REVIEWS)
    rows = {r["id"]: r for r in read_table(s3, a.bucket, ORIGINAL)[0]}
    origins = {m["sample"]: m["origin"] for m in matches}
    cases = [judge(m, reviews.get(m["sample"], {}), rows.get(m["sample"])) for m in matches]
    print(f"{len(cases)} proposals")
    show(cases)
    chosen = [c for c in cases if c.what == ENTER]
    if not a.apply:
        print("Nothing was changed." + (" Add --apply to enter the structures." if chosen else ""))
        return 0

    def remark(case: Case) -> str:
        stereo = ", stereochemistry not determined" if open_stereo(case.structure["smiles"]) else ""
        return f"{REMARK} (with {origins[case.sample]}), confirmed by {' and '.join(case.people)}{stereo}"

    history.begin("matches enter", a.by, a.why or "structures proposed by comparing peak lists and confirmed by two people")
    if chosen:
        write(s3, a, rows, chosen, remark)
    if chosen or without_compound(s3, a.bucket, {c.sample for c in cases if c.what == ENTERED}):
        compounds.run(SimpleNamespace(bucket=a.bucket, look_up=False), None, s3=s3)
    print(", ".join(f"{count} {what}" for what, count in collections.Counter(c.what for c in cases).items()))
    return 0
