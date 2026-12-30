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
UNCALIBRATED = "never calibrated"
SAME_MAGNET = 5  # ppm; the frequencies at 0 ppm of spectra from one magnet differ by less
LEAST = 0.1  # ppm; not worth moving a 2D spectrum for
LEAST_UNLISTED = {"1H": 0.04}  # ppm; if the list says nothing about the 1D spectra
LEAST_UNLISTED_OTHER = 0.3
MOST_UNLISTED_1H = 1  # ppm; beyond that one of the two was measured in another tube or calibrated on the wrong line


def by_sample(rows: list[dict]) -> dict[str, list[dict]]:
    found: dict[str, list[dict]] = {}
    for row in rows:
        found.setdefault(row["id"], []).append(row)
    return found


def zeros(folder: Path, nuclei: list[str]) -> dict[str, float]:
    """The frequency (MHz) at 0 ppm on each axis of a Bruker spectrum, by nucleus; "F1" is the second axis
    of a spectrum with the same nucleus on both. An axis of couplings has no such frequency and is left out.

    NMRium takes the base frequency for a raw signal without processing parameters."""
    out = {}
    for nucleus, sources in zip(nuclei, ((("pdata/1/procs", "SF"), ("acqus", "BF1")), (("pdata/1/proc2s", "SF"), ("acqu2s", "BF1")))):
        name, key = next((s for s in sources if (folder / s[0]).is_file()), (None, None))
        zero = number(parameter(read_text(folder / name), key)) if name else 0
        if not zero:
            continue
        if nucleus not in out:
            out[nucleus] = zero
        elif abs(zero - carrier(folder)) / zero * 1e6 > 0.01:  # J spectra have 0 Hz at the carrier
            out["F1"] = zero
    return out


def carrier(folder: Path) -> float:
    """The frequency (MHz) in the middle of the second axis."""
    return number(parameter(read_text(folder / "acqu2s"), "SFO1")) if (folder / "acqu2s").is_file() else 0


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


def uncalibrated(folder: Path, axis: str, nuclei: list[str]) -> bool:
    """Whether 0 ppm on an axis of a 2D spectrum is where the spectrometer puts it by default."""
    second = axis == "F1" or axis != nuclei[0]
    acquired, processed = ("acqu2s", "proc2s") if second else ("acqus", "procs")
    if not (folder / acquired).is_file():
        return False
    base = number(parameter(read_text(folder / acquired), "BF1"))
    file = folder / "pdata/1" / processed
    zero = number(parameter(read_text(file), "SF")) if file.is_file() else base
    return bool(base) and abs(zero - base) / base * 1e6 < 0.005


def default_of(rows: list[dict]) -> float | None:
    """What to add if nobody calibrated the spectrum: the default is off by the same ppm on every magnet."""
    found = [float(r["add_ppm"]) for r in rows if r["reason"] == UNCALIBRATED]
    return median(found) if found and max(found) - min(found) < 2 * LEAST else None


def same_solvent(one: Path, other: Path) -> bool:
    """Whether two spectra can come from the same tube, by the solvent that their files name."""
    labels = [parameter(read_text(f / "acqus"), "SOLVENT") if (f / "acqus").is_file() else None for f in (one, other)]
    return not all(labels) or labels[0] == labels[1]


def as_measured(folder: Path, nucleus: str) -> dict:
    """A 1D spectrum with a right scale, as a row of the list would say it."""
    return {"add_ppm": "0", "stored_sf": str(zeros(folder, [nucleus]).get(nucleus, "")), "bf1": ""}


def shifts_for(rows: list[dict], folders: dict[str, str], twod: dict[str, list[str]], payload: Path,
               oned: dict[str, str]) -> tuple[dict[str, dict], list[str]]:
    """What nmr-cli should know about each experiment, and the experiments whose scale stays doubtful.

    `folders` maps the experiments, as the list names them, to their folders in the bag; `twod` holds the nuclei
    of the 2D ones, `oned` the nucleus of the others. The list has 1D spectra only, and a 2D spectrum of the same
    magnet and in the same solvent is moved to fit them. After a wrong lock it moves only if both the 1H and the 13C spectrum had that lock, because otherwise it may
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
    for folder, nuclei in twod.items():
        here = [r for r in rows if r["experiment"] not in folders or same_solvent(payload / folders[r["experiment"]], payload / folder)]
        beside = {name: nucleus for name, nucleus in oned.items() if same_solvent(payload / name, payload / folder)}
        sure = [r for r in here if r["certain"] == "yes"]
        lock = {r["nucleus"] for r in sure if r["reason"] == WRONG_LOCK}
        axes = zeros(payload / folder, nuclei)
        same = len(nuclei) == 2 and nuclei[0] == nuclei[1]
        moves = {}
        listed = {r["nucleus"] for r in here}
        for axis, zero in axes.items():
            nucleus = nuclei[0] if axis == "F1" else axis
            if nucleus in listed:
                fitting, least = [r for r in sure if r["nucleus"] == nucleus], LEAST
            elif not uncalibrated(payload / folder, axis, nuclei):
                continue  # somebody set its zero, and the peaks mostly fit better without a change
            else:
                fitting = [as_measured(payload / name, nucleus) for name, n in beside.items() if n == nucleus]
                least = LEAST_UNLISTED.get(nucleus, LEAST_UNLISTED_OTHER)
            add = shift_of(zero, fitting)
            if add is None and nucleus in listed and uncalibrated(payload / folder, axis, nuclei):
                add = default_of(fitting)
            if nucleus == "1H" and nucleus not in listed and add and abs(add) > MOST_UNLISTED_1H:
                add = None
            if add is None and nucleus in listed and fitting:
                doubtful.add(folder)
            moves[axis] = round(add, 3) if add is not None and abs(add) >= least else 0
        if lock and lock != {"1H", "13C"}:
            doubtful.add(folder)
        if folder in doubtful or not any(moves.values()):
            continue
        shift = {axis: add for axis, add in moves.items() if add or axis == "F1"}
        if same and moves.get(nuclei[0]) and "F1" not in moves:
            shift["F1"] = 0  # couplings, or a zero of its own
        if shift.get("F1") == shift.get(nuclei[0]):
            shift.pop("F1", None)
        hints[folder] = {"shift": shift}
    return hints, sorted(doubtful)
