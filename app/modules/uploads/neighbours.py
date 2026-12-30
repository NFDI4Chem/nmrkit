"""A hint for uploaded samples: do the spectra of two compounds of one paper fit better with their structures exchanged?

Samples of one upload are compared with each other, and with those of the dataset from the same paper if the person gave its DOI.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Iterable
from concurrent.futures import Executor

from app.modules.hose.testgroup import paper
from app.modules.quickcheck import exchanged
from app.modules.quickcheck.exchanged import Record
from app.modules.quickcheck.run import REPORTS

DOI = r"^(10\.\d{4,9}/\S+)?$"
SHORT = 30  # letters of a name that fits into the label


def of_upload(sample: dict, report: dict) -> Record | None:
    """The compound goes by its structure, as an upload has no compound ids."""
    found = exchanged.record(report, report["samples"][0])
    if found:
        found.sample, found.compound, found.name = sample["id"], report["inchikey"], sample["name"]
    return found


def of_dataset(doi: str, table: Callable[[str], Iterable[dict]], read: Callable[[str], bytes | None], pool: Executor) -> list[Record]:
    """The checked samples of the dataset from this paper, those with one compound. For nmrXiv the samples of a project count as one paper."""
    wanted = paper({"source": "nmrxiv" if doi.lower().startswith("10.57992/") else "", "doi": doi.lower()})
    samples = {row["id"] for row in table("original/index.csv") if paper({**row, "doi": (row.get("doi") or "").lower()}) == wanted}
    links = [row for row in table("original/compound-samples.csv") if row["sample_id"] in samples] if samples else []
    several = Counter(row["sample_id"] for row in links)
    single = {row["sample_id"] for row in links if several[row["sample_id"]] == 1}
    compounds = sorted({row["compound_id"] for row in links if row["sample_id"] in single})
    records = []
    for data in pool.map(lambda cid: read(f"{REPORTS}{cid}.json"), compounds):
        report = json.loads(data or b'{"samples": []}')
        records += [r for s in report["samples"] if s["sample_id"] in single and (r := exchanged.record(report, s))]
    return records


def exchanges(uploaded: list[Record], ours: list[Record]) -> dict[str, list[dict]]:
    """By sample of the upload, for those that can be compared, the partner it was perhaps exchanged with."""
    mine = {id(r) for r in uploaded}
    both = exchanged.complete([*uploaded, *ours])
    found: dict[str, list[dict]] = {r.sample: [] for r in both if id(r) in mine}
    for gain, a, b, _ in exchanged.pairs(both, lambda a, b: id(a) in mine or id(b) in mine):
        for own, other in ((a, b), (b, a)):
            if id(own) in mine:
                found[own.sample].append(hint(other, id(other) not in mine, gain))
    return found


def hint(other: Record, is_ours: bool, gain: float) -> dict:
    short = other.name if other.name and (len(other.name) <= SHORT or not is_ours) else other.sample
    where = f"sample {other.sample} of our dataset, from the same paper" if is_ours else "another sample of this upload"
    return {"with": other.sample, "name": other.name, "ours": is_ours, "sample": other.sample if is_ours else "", "compound": other.compound if is_ours else "",
            "gain": round(gain, 1), "label": f"Fits better exchanged with {short}",
            "text": f"The spectra of this sample and of {other.name or other.sample} ({where}) fit better with the two structures exchanged. Perhaps the two were mixed up. "
                    "This is only a hint: similar compounds can cause it too."}
