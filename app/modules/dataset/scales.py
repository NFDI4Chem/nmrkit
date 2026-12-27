"""Corrections of the shift scale, found by `dataset review` and listed in review/scales.csv.

A row says what to add to the shifts of one 1D spectrum to reach TMS. The files stay as they were received:
the amount goes into the shift filter of the viewer file, where it can be taken back.
"""

from __future__ import annotations

from pathlib import Path

from app.modules.dataset.bruker import parameter
from app.modules.dataset.common import read_text

SCALES = "review/scales.csv"
WRONG_LOCK = "locked on another solvent"
SAME_ZERO = 2e-8  # of the frequency at 0 ppm, or 0.02 ppm


def by_sample(rows: list[dict]) -> dict[str, list[dict]]:
    found: dict[str, list[dict]] = {}
    for row in rows:
        found.setdefault(row["id"], []).append(row)
    return found


def zeros(folder: Path, nuclei: list[str]) -> dict[str, float]:
    """The frequency at 0 ppm on each axis of a Bruker 2D spectrum, by nucleus."""
    out = {}
    for nucleus, name in zip(nuclei, ("procs", "proc2s")):
        path = folder / "pdata" / "1" / name
        try:
            out[nucleus] = float(parameter(read_text(path), "SF")) if path.is_file() else 0
        except (TypeError, ValueError):
            continue
    return out


def shifts_for(rows: list[dict], folders: dict[str, str], twod: dict[str, list[str]], payload: Path) -> tuple[dict[str, dict], list[str]]:
    """What nmr-cli should know about each experiment, and the experiments whose scale stays doubtful.

    `folders` maps the experiments, as the list names them, to their folders in the bag; `twod` holds the nuclei
    of the 2D ones. The list has 1D spectra only. A 2D spectrum of the same sample moves with them if it has the
    same frequency at 0 ppm. After a wrong lock it moves only if both the 1H and the 13C spectrum had that lock,
    because otherwise it may have been measured in another tube.
    """
    hints: dict[str, dict] = {}
    doubtful = {folders[r["experiment"]] for r in rows if r["certain"] != "yes" and r["experiment"] in folders}
    sure = [r for r in rows if r["certain"] == "yes"]
    for row in sure:
        if row["experiment"] in folders:
            hint = hints.setdefault(folders[row["experiment"]], {"shift": {}})
            hint["shift"][row["nucleus"]] = float(row["add_ppm"])
            if row["solvent"]:
                hint["solvent"] = row["solvent"]
    lock = {r["nucleus"]: float(r["add_ppm"]) for r in sure if r["reason"] == WRONG_LOCK}
    for folder, nuclei in twod.items():
        if lock:
            if {"1H", "13C"} <= lock.keys():
                hints[folder] = {"shift": {n: lock[n] for n in set(nuclei) & lock.keys()}}
            else:
                doubtful.add(folder)
            continue
        shift = {}
        for nucleus, zero in zeros(payload / folder, nuclei).items():
            same = {float(r["add_ppm"]) for r in sure if r["nucleus"] == nucleus and r["stored_sf"]
                    and abs(float(r["stored_sf"]) - zero) < SAME_ZERO * zero}
            if len(same) == 1:
                shift[nucleus] = same.pop()
        if shift:
            hints[folder] = {"shift": shift}
    return hints, sorted(doubtful)
