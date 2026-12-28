"""The peaks of a sample as its bag in standardised/ stores them.

Bags of version 4 and later hold peaks picked from the noise level, with solvent signals marked and the certain
scale corrections of the review done. So nothing has to be picked again, nor moved. nmrXiv's published bags are
kept as nmrXiv made them; for those the quick check picks the peaks itself. Bags built before nmr-cli picked the
downward lines of APT, DEPTQ and DEPT-135 list upward lines only; the others are read from the processed spectrum.
"""

from __future__ import annotations

import json
import re
from pathlib import PurePosixPath

from app.modules.dataset.bags import TAKEN, numbers
from app.modules.dataset.common import natural
from app.modules.dataset.storage import remote_files
from app.modules.quickcheck.downward import SAME, downward_lines, processed
from app.modules.quickcheck.peaks import NUCLEI, first

VERSION = 4  # of the bags
READER_VERSION = "6"  # raise it when bags have to be read again
CORRELATED = {"hsqc": ["13C", "1H"], "hmqc": ["13C", "1H"], "hmbc": ["13C", "1H"], "cosy": ["1H", "1H"]}


def is_usable(row: dict) -> bool:
    version = row.get("bag_version") or ""
    return version.isdigit() and int(version) >= VERSION


def names_of(sid: str, report: dict) -> dict[int, str]:
    """The number of each experiment in the bag, with the name nmr-cli gives it in the anonymised copy.

    Bags keep the numbers of the source; the review and nmr-cli know the experiments by those of the anonymised copy.
    """
    taken = {origin: value.split(", ")[0] for origin, value in report["experiments"].items() if TAKEN.match(value)}
    order = sorted(taken, key=lambda o: ("/" in taken[o], natural(PurePosixPath(taken[o]))))

    def name(experiment: str) -> str:
        path = PurePosixPath(experiment)
        return path.stem if path.suffix == ".jdx" else path.name if path.suffix else f"{sid}/{experiment}"

    return {number: name(taken[origin]) for number, origin in zip(numbers(order), order)}


def place(spectrum: dict, names: dict[int, str]) -> tuple[str, str]:
    """The name and the folder in the bag."""
    folder = PurePosixPath(spectrum["selector"]["files"][0]).parts[1]
    number = folder.split("_")[0]
    return names.get(int(number), folder) if number.isdigit() else folder, folder


def height(peaks: list[dict], key: str) -> float | None:
    """The strongest line of a signal, with its sign."""
    return max((p[key] for p in peaks or [] if isinstance(p.get(key), (int, float))), key=abs, default=None)


def nucleus_of(info: dict, folder: str) -> str | None:
    """The nucleus by the folder's name, which follows the source or, where that is wrong, bag-bucket's correction."""
    named = re.search(r"_(\d+)([a-z]+)$", folder)
    return f"{named[1]}{named[2].capitalize()}" if named else info.get("nucleus")


def correlations_of(spectrum: dict, names: dict[int, str], doubtful: set[str]) -> dict | None:
    """The peaks of an HSQC, HMQC, HMBC or COSY spectrum as [1H shift, 13C shift, height]; for a COSY the second is 1H too.

    In edited HSQC spectra the sign tells CH2 from CH and CH3.
    """
    info = spectrum["info"]
    nuclei = info.get("nucleus")
    if not isinstance(nuclei, list) or sorted(nuclei) != CORRELATED.get(info.get("experiment")):
        return None
    axes = ("x", "y") if nuclei[0] == "1H" else ("y", "x")
    name, folder = place(spectrum, names)
    signals = [s for z in (spectrum.get("zones") or {}).get("values") or [] for s in z.get("signals") or []]
    return {"name": name, "bag_folder": folder, "experiment": info["experiment"], "pulse_sequence": str(first(info.get("pulseSequence")) or ""),
            "solvent": str(first(info.get("solvent")) or ""), "doubtful_axis": folder in doubtful,
            "peaks": [[*(round(float(s[axis]["delta"]), 3) for axis in axes), height(s.get("peaks"), "z")] for s in signals]}


def spectrum_of(spectrum: dict, names: dict[int, str], doubtful: set[str]) -> dict | None:
    info = spectrum["info"]
    if info.get("dimension", 1) != 1 or not info.get("isFt"):
        return None
    files = spectrum["selector"]["files"]
    name, folder = place(spectrum, names)
    nucleus = nucleus_of(info, folder)
    if nucleus not in NUCLEI or str((spectrum.get("meta") or {}).get("ORIGIN")).startswith("SpinWorks"):  # its JCAMP-DX files name no usable zero
        return None
    added = sum(f["value"]["shift"] for f in spectrum.get("filters") or [] if f["name"] == "shiftX")
    signals = [s for r in (spectrum.get("ranges") or {}).get("values") or [] for s in r.get("signals") or []]
    signals = [(round(float(s["delta"]), 3), s) for s in signals if isinstance(s.get("delta"), (int, float))]
    heights = {}
    for shift, signal in signals:
        found = [h for h in (heights.get(shift), height(signal.get("peaks"), "y")) if h is not None]
        heights[shift] = max(found, key=abs, default=None)
    peaks = sorted(heights, reverse=True)
    result = {"nucleus": nucleus, "solvent": str(first(info.get("solvent")) or ""), "experiment": info.get("experiment") or "",
              "pulse_sequence": info.get("pulseSequence") or "", "frequency": first(info.get("originFrequency")),
              "name": name, "bag_folder": folder,
              "peaks": peaks, "intensities": [heights[p] for p in peaks],
              "marked": sorted({p for p, s in signals if s.get("kind") != "signal"}, reverse=True)}
    if added:
        result.update(added=round(added, 3), evidence="scale corrected in the standardised bag")
    elif not any(f.lower().endswith((".jdx", ".dx", "procpar")) for f in files):
        result["added"] = 0.0  # the review has looked at the solvent signal
    if folder in doubtful:
        result["doubtful_phase"] = True
    return result


def add_downward(result: dict, files: list[str], read) -> None:
    """Adds the 13C lines that point down and that the bag does not list, with their negative heights.

    `read` gives the bytes of a file in the bag.
    """
    real = next((f for f in files if f.endswith("/1r")), None)
    if result["nucleus"] != "13C" or not real or not (spectrum := processed(read(real), read(real[:-2] + "procs").decode("latin1"))):
        return
    shifts, heights = spectrum
    known = dict(zip(result["peaks"], result["intensities"]))
    listed = [p for p, tall in known.items() if (tall or 0) < 0] + result.get("marked", [])  # lines beside them belong to the same signal
    for shift, tall in downward_lines(shifts + result.get("added", 0.0), heights, str(first(result["pulse_sequence"])), result["peaks"]):
        if all(abs(shift - p) > SAME for p in listed) and shift not in known:
            known[shift] = tall
    result["peaks"] = sorted(known, reverse=True)
    result["intensities"] = [known[p] for p in result["peaks"]]


def bag_peaks(s3, bucket: str, row: dict) -> dict | None:
    """The 1D spectra in the bag of a sample. None if the bag has no viewer file of our own."""
    def read(key: str) -> dict:
        return json.loads(s3.get_object(Bucket=bucket, Key=key)["Body"].read())

    sid = row["id"]
    viewer = next((k for k in remote_files(s3, bucket, f"standardised/{sid}/") if k.endswith(f"/nmrxiv-meta/{sid}.nmrium")), None)
    if not viewer:
        return None
    names = names_of(sid, read(f"original/{sid}/anonymise-report.json"))
    phase, axis = (set(filter(None, (row.get(k) or "").split(";"))) for k in ("doubtful_phase", "doubtful_axis"))
    stored = read(viewer)["nmriumState"]["data"]["spectra"]
    spectra = [spectrum_of(s, names, phase) for s in stored]
    for spectrum, result in zip(stored, spectra):
        if result:
            add_downward(result, spectrum["selector"]["files"], lambda f: s3.get_object(Bucket=bucket, Key=f"standardised/{sid}/data/{f}")["Body"].read())
    correlations = [correlations_of(s, names, axis) for s in stored]
    return {"sample_id": sid, "manifest_sha256": row["manifest_sha256"], "reader_version": READER_VERSION,
            "picked_with": "nmr-cli, as stored in the standardised bag", "spectra": [s for s in spectra if s],
            "correlations": [c for c in correlations if c], "problems": []}
