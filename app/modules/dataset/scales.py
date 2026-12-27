"""Corrections of the shift scale, found by `dataset review` and listed in review/scales.csv.

A row says what to add to the shifts of one 1D spectrum to reach TMS. The files stay as they were received:
the amount goes into the shift filter of the viewer file, where it can be taken back.
"""

from __future__ import annotations

from pathlib import Path
from statistics import median

from app.modules.dataset.bruker import parameter
from app.modules.dataset.common import read_text

SCALES = "review/scales.csv"
WRONG_LOCK = "locked on another solvent"
SAME_MAGNET = 5  # ppm; the frequencies at 0 ppm of spectra from one magnet differ by less
LEAST = 0.1  # ppm; not worth moving a 2D spectrum for


def by_sample(rows: list[dict]) -> dict[str, list[dict]]:
    found: dict[str, list[dict]] = {}
    for row in rows:
        found.setdefault(row["id"], []).append(row)
    return found


def zeros(folder: Path, nuclei: list[str]) -> dict[str, float]:
    """The frequency (MHz) at 0 ppm on each axis of a Bruker 2D spectrum, by nucleus.

    NMRium takes the base frequency for a raw signal without processing parameters."""
    out = {}
    for nucleus, sources in zip(nuclei, ((("pdata/1/procs", "SF"), ("acqus", "BF1")), (("pdata/1/proc2s", "SF"), ("acqu2s", "BF1")))):
        name, key = next((s for s in sources if (folder / s[0]).is_file()), (None, None))
        if name and (zero := number(parameter(read_text(folder / name), key))):
            out[nucleus] = zero
    return out


def number(text: str | None) -> float:
    try:
        return float(text or 0)
    except ValueError:
        return 0


def shift_of(zero: float, rows: list[dict]) -> float | None:
    """What to add on an axis with this frequency at 0 ppm, from the rows of the same nucleus.

    The lock keeps the field of a magnet constant, so TMS has the same frequency in all spectra of a tube.
    None if the rows are from another magnet or contradict each other.
    """
    found = []
    for row in rows:
        other = number(row["stored_sf"]) or number(row["bf1"])
        if other and abs(zero - other) / other * 1e6 < SAME_MAGNET:
            found.append(float(row["add_ppm"]) + (zero - other) / other * 1e6)
    return median(found) if found and max(found) - min(found) < 2 * LEAST else None


def shifts_for(rows: list[dict], folders: dict[str, str], twod: dict[str, list[str]], payload: Path) -> tuple[dict[str, dict], list[str]]:
    """What nmr-cli should know about each experiment, and the experiments whose scale stays doubtful.

    `folders` maps the experiments, as the list names them, to their folders in the bag; `twod` holds the nuclei
    of the 2D ones. The list has 1D spectra only, and a 2D spectrum of the same magnet is moved to fit them.
    After a wrong lock it moves only if both the 1H and the 13C spectrum had that lock, because otherwise it may
    have been measured in another tube.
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
    lock = {r["nucleus"] for r in sure if r["reason"] == WRONG_LOCK}
    for folder, nuclei in twod.items():
        axes = zeros(payload / folder, nuclei)
        shift = {n: shift_of(axes[n], [r for r in sure if r["nucleus"] == n]) for n in axes if any(r["nucleus"] == n for r in sure)}
        if lock and lock != {"1H", "13C"} or None in shift.values():
            doubtful.add(folder)
        elif shift := {n: round(add, 3) for n, add in shift.items() if add is not None and abs(add) >= LEAST}:
            hints[folder] = {"shift": shift}
    return hints, sorted(doubtful)
