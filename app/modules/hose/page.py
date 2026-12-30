"""The page about the lookup table for the dataset browser: one file, filled with the numbers of the table it describes.

`hose cumulative --upload` stores it as hose/lookup.html beside the table. The page is lookup.html in this folder, with
the figures put in as JSON, so nothing on it has to be updated by hand.
"""

from __future__ import annotations

import json
from pathlib import Path

from app.modules.hose.codes import SPHERES, cut
from app.modules.hose.multiplets import LEAST_SPHERES

PAGE = "lookup.html"
TEMPLATE = Path(__file__).with_name(PAGE)
SLOT = "/*FIGURES*/null"

# Ibuprofen, seen from the CH next to the acid group. Atoms: element, hydrogens, x, y, bonds to the CH. Bonds: two atoms, order.
EXAMPLE = {
    "code": "C-4;CCC/*C*C,=OO,/*C,*C,,/*C,*&/*&C/,C",
    "atoms": [["C", 3, -3.41, 1.43, 7], ["C", 1, -2.54, 0.93, 6], ["C", 3, -2.54, -0.07, 7], ["C", 2, -1.67, 1.43, 5], ["C", 0, -0.81, 0.93, 4],
              ["C", 1, 0.06, 1.43, 3], ["C", 1, 0.92, 0.93, 2], ["C", 0, 0.92, -0.07, 1], ["C", 1, 0.06, -0.57, 2], ["C", 1, -0.81, -0.07, 3],
              ["C", 1, 1.79, -0.57, 0], ["C", 3, 2.66, -0.07, 1], ["C", 0, 1.79, -1.57, 1], ["O", 0, 0.92, -2.07, 2], ["O", 1, 2.66, -2.07, 2]],
    "bonds": [[0, 1, 1], [1, 2, 1], [1, 3, 1], [3, 4, 1], [4, 5, 1], [5, 6, 2], [6, 7, 1], [7, 8, 2], [8, 9, 1], [7, 10, 1], [10, 11, 1], [10, 12, 1],
              [12, 13, 2], [12, 14, 1], [9, 4, 2]],
}


def example(db) -> list[dict]:
    """What the table knows about the example's carbon, for each number of spheres."""
    names = ("compounds", "shift", "low", "q1", "q3", "high")
    found = []
    for spheres in range(1, SPHERES + 1):
        code = cut(EXAMPLE["code"], spheres)
        row = db.execute(f"select {', '.join(f'measured_{n}' for n in names)} from cumulative where nucleus = '13C' and kind = '2D' "
                         "and spheres = ? and code = ? and measured_compounds > 0", (spheres, code)).fetchone()
        if row:
            found.append({"spheres": spheres, "code": code, **dict(zip(names, row))})
    return found


def example_multiplets(db) -> list[dict]:
    """How the hydrogen on the example's carbon is split, for each number of spheres."""
    found = []
    for spheres in range(LEAST_SPHERES, SPHERES + 1):
        row = db.execute("select multiplet_compounds, multiplets from cumulative where nucleus = '1H' and kind = '2D' and spheres = ? and code = ? "
                         "and multiplet_compounds > 0", (spheres, cut(EXAMPLE["code"], spheres))).fetchone()
        if row:
            found.append({"spheres": spheres, "compounds": row[0], "patterns": json.loads(row[1])})
    return found


def write(summary: dict, cumulative: dict) -> str:
    """The page, from the contents of summary.json and cumulative.json."""
    alone = [{**r, "table": "dataset"} for r in summary.get("prediction", []) if r["table"] == "dataset" and r["codes"] == "3D and 2D" and r.get("mean_error")]
    figures = {**cumulative, "prediction": alone + cumulative["prediction"], "matching": summary.get("matching_against_authors", {}),
               "contradictions": sum(summary.get("contradictions", {}).values()), "molecule": EXAMPLE}
    text = json.dumps(figures, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    template = TEMPLATE.read_text(encoding="utf-8")
    if SLOT not in template:
        raise ValueError(f"{TEMPLATE} has no place for the figures")
    return template.replace(SLOT, text)
