"""Samples whose compound nobody knows, for people to suggest one, and the formulas that the papers print for them.

`dataset challenge TABLE` stores these formulas in challenge/formulas.csv, where the dataset browser finds them. TABLE has
the columns sample_id, printed_formula, neutral_formula, grade and mass_fits ("yes" if a mass printed beside the formula
belongs to it, as the ion that the paper names). Grades A and B whose mass fits are kept, from nine atoms other than hydrogen
on: 41 of 45 (A) and 19 of 24 (B) were right where the papers were read by hand. `dataset paper-formulas` makes TABLE. A formula is also left out if it lacks an element that the sample has a spectrum of. The formulas are compound information, so they must never be copied to anonymised/.
"""

from __future__ import annotations

import collections
import csv
import re
from pathlib import Path

from app.modules.dataset import storage
from app.modules.dataset.common import UsageError
from app.modules.dataset.tables import read_table, table_bytes

FORMULAS = "challenge/formulas.csv"
TABLES = ["original/index.csv", "standardised/index.csv", "original/compound-samples.csv"]
COLUMNS = ["sample_id", "formula", "printed_formula", "grade"]
GRADES = {"A", "B"}
TELLING = {"19F": "F", "31P": "P", "11B": "B", "77Se": "Se", "29Si": "Si"}  # nuclei that few compounds have
IONS = {"Na", "K", "Li"}  # left from an ion in the mass spectrum
SMALLEST = 9  # atoms other than hydrogen; what is smaller was often another substance named near the number
ATOM = re.compile(r"([A-Z][a-z]?)(\d*)")
NUMBER = re.compile(r"no structure found for compound (.+?) of the paper")
OTHER_SPECTRA = "the structure found does not fit the spectra"  # they may be of another compound than the paper's


def elements(formula: str) -> set[str]:
    """The elements in a formula; none if it cannot be read."""
    if not formula or ATOM.sub("", formula):
        return set()
    return {element for element, _ in ATOM.findall(formula)}


def heavy_atoms(formula: str) -> int:
    return sum(int(count or 1) for element, count in ATOM.findall(formula) if element != "H")


def problem_with(row: dict, nuclei: str) -> str:
    """Why a formula cannot be shown, or nothing. `nuclei` as in the index: '1H;1H-13C'."""
    has = elements(row["neutral_formula"])
    if row["grade"] not in GRADES:
        return "too uncertain"
    if row["mass_fits"] != "yes":
        return "no mass in the paper confirms it"
    if not {"C", "H"} <= has or has & IONS:
        return "not the formula of a neutral compound"
    if heavy_atoms(row["neutral_formula"]) < SMALLEST:
        return "too small to be trusted"
    if any(element not in has for nucleus, element in TELLING.items() if nucleus in re.split(r"[;-]", nuclei)):
        return "lacks an element that there is a spectrum of"
    return ""


def unsolved(index: list[dict], bags: list[dict], links: list[dict], formulas: list[dict]) -> dict[str, dict]:
    """The samples with spectra but without a compound, each with its formula and its place in the paper, as far as they are known.

    `links` is original/compound-samples.csv: some compounds stand only there and in the compound table, not in the index.
    """
    known = {row["sample_id"]: row for row in formulas}
    with_bag = {row["id"] for row in bags}
    linked = {row["sample_id"] for row in links if row["compound_id"]}
    found = {}
    for row in index:
        review = row.get("review") or ""
        if row.get("inchikey") or row.get("smiles") or row["id"] in linked or row["id"] not in with_bag or OTHER_SPECTRA in review:
            continue
        number = NUMBER.search(review)
        formula = known.get(row["id"], {})
        found[row["id"]] = {"formula": formula.get("formula") or "", "grade": formula.get("grade") or "", "doi": row.get("doi") or "",
                            "number": number[1] if number else ""}
    return found


def publish(a, rules, s3=None) -> int:
    s3 = s3 or storage.connect()
    with open(Path(a.table), encoding="utf-8-sig", newline="") as f:
        given = list(csv.DictReader(f))
    if not given or not {"sample_id", "printed_formula", "neutral_formula", "grade", "mass_fits"} <= set(given[0]):
        raise UsageError(f"{a.table} lacks one of the columns sample_id, printed_formula, neutral_formula, grade and mass_fits")
    index, bags, links = (read_table(s3, a.bucket, table)[0] for table in TABLES)
    nuclei = {row["id"]: row.get("nuclei") or "" for row in bags}
    waiting = unsolved(index, bags, links, [])
    kept, left = [], collections.Counter()
    for row in given:
        sid = row["sample_id"]
        if problem := "has a compound by now, or no spectra" if sid not in waiting else problem_with(row, nuclei[sid]):
            left[problem] += 1
        else:
            kept.append({"sample_id": sid, "formula": row["neutral_formula"], "printed_formula": row["printed_formula"], "grade": row["grade"]})
    for problem, count in left.most_common():
        print(f"{count} formulas left out: {problem}")
    print(f"{len(kept)} of {len(waiting)} samples without a compound have a formula")
    if not a.dry_run:
        s3.put_object(Bucket=a.bucket, Key=FORMULAS, Body=table_bytes(kept, COLUMNS), ContentType="text/csv")
        print(f"written to {FORMULAS}")
    return 0
