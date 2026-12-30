"""How good predictions from the lookup table are, and how often automatic matching agrees with people.

Every prediction is made without any value of the same constitution, whatever its origin, so a compound is
never predicted from its own spectrum, nor from that of a stereoisomer. If the bucket has a test group (testgroup.py),
its signals are the tests, and the judged tables hold nothing of its compounds and papers.
"""

from __future__ import annotations

import random
from collections import defaultdict
from statistics import mean, median

from app.modules.hose import ranges
from app.modules.hose.codes import KINDS
from app.modules.hose.table import NUCLEI, Prediction, Table

TESTED = 40_000  # signals of nmrshiftdb2 that are predicted
AGREES = {"13C": 0.5, "1H": 0.05}  # ppm
RELIABLE = 4


def matching(by_author: list[dict], automatic: list[dict]) -> dict:
    """Automatic matches against what the authors say, for signals of the same sample that have both.

    `agree_on_one_scale` first removes the constant difference that a sample has if author and spectrum are referenced differently.
    """
    said = defaultdict(list)
    for s in by_author:
        said[s["compound_id"], s["sample_id"], s["nucleus"], s["atom"]].append(s["shift"])
    result = {}
    for nucleus in NUCLEI:
        by_sample = defaultdict(list)
        for s in automatic:
            if s["nucleus"] == nucleus and (there := said.get((s["compound_id"], s["sample_id"], nucleus, s["atom"]))):
                by_sample[s["sample_id"]].append(min((s["shift"] - x for x in there), key=abs))
        off = [abs(x) for found in by_sample.values() for x in found]
        level = [abs(x - (median(found) if len(found) >= 3 else 0)) for found in by_sample.values() for x in found]
        if off:
            result[nucleus] = {"compared": len(off), "agree": round(mean(x <= AGREES[nucleus] for x in off), 3),
                               "agree_on_one_scale": round(mean(x <= AGREES[nucleus] for x in level), 3),
                               "within": AGREES[nucleus], "median_difference": round(median(off), 3)}
    return result


def quality(table: Table, tested: list[tuple], nucleus: str, kinds: tuple[str, ...]) -> dict:
    found = [(p, ppm) for _, skeleton, codes, n, ppm in tested if n == nucleus
             if (p := table.predict(nucleus, codes, without=skeleton, kinds=kinds))]
    asked = sum(x[3] == nucleus for x in tested)
    if not found:
        return {"signals": asked, "predicted": 0.0}
    off = [abs(p.shift - ppm) for p, ppm in found]
    good = [o for o, (p, _) in zip(off, found) if p.spheres >= RELIABLE]
    return {"signals": asked, "predicted": round(len(found) / asked, 4), "mean_error": round(mean(off), 3),
            "median_error": round(median(off), 3), "with_4_spheres": round(len(good) / asked, 3),
            "mean_error_with_4_spheres": round(mean(good), 3) if good else None}


def known(table: Table, signals: list[tuple]) -> list[tuple[str, Prediction, float]]:
    """(nucleus, prediction without the own constitution, true shift), as ranges.py wants it."""
    return [(n, p, ppm) for _, skeleton, codes, n, ppm in signals if (p := table.predict(n, codes, without=skeleton))]


def with_ranges(table: Table, teaching: list[tuple], tests: dict[str, list[tuple]]) -> tuple[dict, list[dict]]:
    """The ranges of predictions, learned from the first signals, and the share of the tested shifts that they hold."""
    found = ranges.calibrate(known(table, teaching))
    return found, [{"tested_on": name, "nucleus": nucleus, "inside": ranges.covered(found, known(table, own)),
                    "median_range": round(median(widths), 3)}
                   for name, signals in tests.items() for nucleus in NUCLEI if (own := [s for s in signals if s[3] == nucleus])
                   if (widths := [found[key] for n, p, _ in known(table, own) if (key := ranges.place(n, p)) in found])]


def sample(signals: list[tuple]) -> list[tuple]:
    return random.Random(0).sample(signals, min(TESTED, len(signals)))


def predictions(tables: dict[str, Table], tests: dict[str, list[tuple]]) -> list[dict]:
    """The errors of each table on each set of assigned signals."""
    return [{"tested_on": test, "table": name, "nucleus": nucleus, "codes": label, **quality(table, signals, nucleus, kinds)}
            for test, signals in tests.items() if signals for name, table in tables.items() for nucleus in NUCLEI
            for label, kinds in (("3D and 2D", KINDS), ("2D", ("2D",)))]


def show(summary: dict) -> None:
    for name, count in summary["signals"].items():
        print(f"{count:8} signals: {name}")
    for nucleus, m in summary["matching_against_authors"].items():
        print(f"automatic matching, {nucleus}: {m['agree']:.0%} of {m['compared']} signals within {m['within']} ppm of the author's, "
              f"{m['agree_on_one_scale']:.0%} on the same scale")
    for r in summary["ranges"]:
        print(f"{r['tested_on']:30} {r['nucleus']}: {r['inside']:.0%} of the shifts lie in the range of the prediction, half of the ranges are below ± {r['median_range']} ppm")
    for r in summary["prediction"]:
        if r["predicted"]:
            print(f"{r['tested_on']:30} table {r['table']:12} {r['nucleus']:4} {r['codes']:10} mean error {r['mean_error']:.2f}, "
                  f"median {r['median_error']:.2f} ppm; {r['with_4_spheres']:.0%} with at least 4 spheres")
