"""A fixed group of compounds that every error is measured on, chosen once and kept in the bucket.

Two spectra are not independent if they belong to the same constitution or come from the same paper, where one series
of compounds is measured by the same people. So the group is made of whole papers and whole constitutions:

  - papers are drawn, and all their samples are tested;
  - of sources without papers (databases of single compounds), and of nmrshiftdb2, constitutions are drawn;
  - samples with the same raw signals, which NP-MRD took from BMRB, go together.

What is tested may not teach: `Group.out` says which shifts to leave out of a table that is judged. These are all shifts
of the tested constitutions, wherever they were measured, and all of the tested papers.

The draw depends on nothing but the names, so it does not change when data is added. The file is written once all the
same: a compound that joined the tests later might have been learned from before.
"""

from __future__ import annotations

import hashlib
import re
import sqlite3
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from app.modules.dataset.common import UsageError
from app.modules.dataset.compounds import INDEX, LINKS
from app.modules.dataset.storage import connect
from app.modules.dataset.tables import read_table, table_bytes

FILE = "hose/test-group.csv"
COLUMNS = ["kind", "id", "source"]
PAPER, CONSTITUTION, SAMPLE = "paper", "constitution", "sample"
SINGLE = {"bmrb", "chemotion", "johannes", "npmrd"}  # one compound after the other; their DOI is of the compound or the database
REFERENCE = "nmrshiftdb2"
PAPERS, COMPOUNDS_OF_DATABASES, ASSIGNED, OF_REFERENCE = 0.05, 0.05, 0.2, 0.04  # shares; more of the few that authors assigned
SAME_SIGNALS = re.compile(r"same raw signals as ((?:N[0-9A-Z]{8}(?:, | and )?)+)")


def paper(row: dict) -> str:
    """What the sample was published in, or nothing. The samples of an nmrXiv project count as one paper."""
    if row["source"] in SINGLE:
        return ""
    return re.sub(r"\.s\d+$", "", row["doi"]) if row["source"] == "nmrxiv" else row["doi"]


def drawn(name: str, share: float) -> bool:
    return int(hashlib.sha256(name.encode()).hexdigest()[:12], 16) < share * 16**12


@dataclass
class Group:
    papers: set[str] = field(default_factory=set)
    constitutions: set[str] = field(default_factory=set)
    samples: dict[str, str] = field(default_factory=dict)  # to test on, with their source
    papers_of: dict[str, str] = field(default_factory=dict)  # sample to paper, of all samples

    def out(self, constitution: str, sample: str = "") -> bool:
        """Whether a shift must stay out of a table that is tested with this group."""
        return constitution in self.constitutions or sample in self.samples or self.papers_of.get(sample, "") in self.papers

    def tests(self, constitution: str, sample: str = "") -> bool:
        """Whether to test on it. A tested constitution in a paper that is not in the group is neither tested nor learned from."""
        return sample in self.samples if sample else constitution in self.constitutions

    def rows(self) -> list[dict]:
        found = [(PAPER, p, "") for p in self.papers] + [(CONSTITUTION, c, "") for c in self.constitutions]
        return [dict(zip(COLUMNS, x)) for x in sorted(found + [(SAMPLE, s, source) for s, source in self.samples.items()])]


def choose(index: list[dict], members: dict[str, set[str]], assigned: set[str], reference: set[str]) -> Group:
    """`members` has the constitutions of each sample, `assigned` the samples that authors assigned, `reference` the
    constitutions of nmrshiftdb2."""
    rows = {r["id"]: r for r in index if members.get(r["id"])}
    group = Group(papers_of={sid: p for sid, r in rows.items() if (p := paper(r))})
    group.papers = {p for p in set(group.papers_of.values()) if drawn(p, PAPERS)}
    with_author = {c for sid in assigned for c in members.get(sid, ())}
    single = {c for sid in rows if sid not in group.papers_of for c in members[sid]}
    group.constitutions = {c for c in single if drawn(c, ASSIGNED if c in with_author else COMPOUNDS_OF_DATABASES)}
    group.constitutions |= {c for c in reference if drawn(c, OF_REFERENCE)}

    twins = defaultdict(set)
    for sid, r in rows.items():
        for other in re.findall(r"N[0-9A-Z]{8}", " ".join(SAME_SIGNALS.findall(r["note"]))):
            twins[sid].add(other)
            twins[other].add(sid)
    alone = {sid: members[sid] for sid in rows if sid not in group.papers_of}
    chosen = {sid for sid, p in group.papers_of.items() if p in group.papers}
    while True:
        new = {sid for sid, found in alone.items() if found & group.constitutions} | {t for sid in chosen for t in twins[sid] if t in alone}
        if new <= chosen:
            break
        chosen |= new
        group.constitutions |= {c for sid in chosen for c in members[sid]}
    group.constitutions |= {c for sid in chosen for c in members[sid]}
    group.samples = {sid: rows[sid]["source"] for sid in chosen}
    return group


def constitutions(skeletons: dict[str, str], links: list[dict]) -> dict[str, set[str]]:
    """The constitutions of each sample. `skeletons` are those of the compounds, as hose build numbers them."""
    members = defaultdict(set)
    for row in links:
        if row["compound_id"] in skeletons:
            members[row["sample_id"]].add(skeletons[row["compound_id"]])
    return members


def read(s3, bucket: str, index: list[dict]) -> Group | None:
    """The group in the bucket."""
    rows = read_table(s3, bucket, FILE)[0]
    if not rows:
        return None
    ids = {kind: {r["id"]: r["source"] for r in rows if r["kind"] == kind} for kind in (PAPER, CONSTITUTION, SAMPLE)}
    return Group(set(ids[PAPER]), set(ids[CONSTITUTION]), ids[SAMPLE], {r["id"]: p for r in index if (p := paper(r))})


def testgroup(a, rules, s3=None) -> int:
    s3 = s3 or connect()
    if read_table(s3, a.bucket, FILE)[0]:
        raise UsageError(f"{FILE} is there already. It is chosen once: errors measured on another group cannot be compared.")
    links, index = (read_table(s3, a.bucket, key)[0] for key in (LINKS, INDEX))
    db = sqlite3.connect(f"file:{Path(a.root) / 'corpus.sqlt'}?mode=ro", uri=True)
    assigned = {sid for sid, in db.execute("select distinct reference from shifts where origin = 'author'")}
    reference = {c for c, in db.execute("select distinct skeleton from shifts where origin = ?", (REFERENCE,))}
    skeletons = dict(db.execute("select compound_id, skeleton from compounds"))
    db.close()
    group = choose(index, constitutions(skeletons, links), assigned, reference)
    body = table_bytes(group.rows(), COLUMNS)
    (Path(a.root) / Path(FILE).name).write_bytes(body)
    print(f"{len(group.papers)} papers, {len(group.constitutions)} constitutions, {len(group.samples)} samples "
          f"({len(assigned & set(group.samples))} assigned by authors): "
          + ", ".join(f"{source} {n}" for source, n in Counter(group.samples.values()).most_common()))
    if a.upload:
        s3.put_object(Bucket=a.bucket, Key=FILE, Body=body)
    return 0
