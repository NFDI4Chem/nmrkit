"""The peaks of a sample as its bag in standardised/ stores them.

Bags of version 4 and later hold peaks picked from the noise level, with solvent signals marked and the certain
scale corrections of the review done. So nothing has to be picked again, nor moved. nmrXiv's published bags are
kept as nmrXiv made them; for those the quick check picks the peaks itself.
"""

from __future__ import annotations

import json
import re
from pathlib import PurePosixPath

from app.modules.dataset.bags import TAKEN, numbers
from app.modules.dataset.common import natural
from app.modules.dataset.storage import remote_files
from app.modules.quickcheck.peaks import NUCLEI, first

VERSION = 4  # of the bags
READER_VERSION = "4"  # raise it when bags have to be read again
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
    """The nucleus by the folder's name, which follows acqus. The viewer file calls some 13C spectra 1H (converted data without SF in procs).

    In converted JEOL data acqus itself calls every spectrum 1H; there the middle of the spectrum tells.
    """
    named = re.search(r"_(\d+)([a-z]+)$", folder)
    nucleus = f"{named[1]}{named[2].capitalize()}" if named else info.get("nucleus")
    if nucleus == "1H" and info.get("frequencyOffset") and info.get("baseFrequency"):
        middle = info["frequencyOffset"] / info["baseFrequency"]
        return "13C" if 60 < middle < 160 else "19F" if middle < -30 else nucleus
    return nucleus


def corrected_axis(spectrum: dict, nucleus: str):
    """A function that puts right a shift nmr-cli has read on a wrong axis, and what was wrong. None if the axis is right.

    Some kinds of files are read wrongly: Varian data converted to Bruker's format run the other way round, and JEOL
    spectra without x_sweep_clipped (Delta 4.3) are shown over the full width, though their edges have been cut off;
    Varian spectra whose zero is given by rfl and rfp alone, and converted Bruker spectra whose OFFSET is the middle and not
    the left edge, are displaced; Bruker 13C spectra with the SF of 1H in procs are squeezed.
    """
    info, meta, files = spectrum["info"], spectrum.get("meta") or {}, spectrum["selector"]["files"]
    if str(info.get("pulseSequence")).lower() == "s2pul" and any(PurePosixPath(f).name == "fid" for f in files) \
            and not any(PurePosixPath(f).name == "procpar" for f in files) and info.get("frequencyOffset"):
        centre = info["frequencyOffset"] / info["baseFrequency"]
        return lambda x: 2 * centre - x, "mirrored"
    left, right, width = meta.get("dataAxisStart"), meta.get("dataAxisStop"), info.get("spectralWidth")
    if any(f.lower().endswith(".jdf") for f in files) and not info.get("isFid") and not info.get("spectralWidthClipped") \
            and all(isinstance(v, (int, float)) for v in (left, right, width)) and left > right:
        stretched = width / (left - right)
        if stretched > 1.02:
            return lambda x: right + (x - right) / stretched, "stretched"
    middle = (info.get("frequencyOffset") or 0) / info["baseFrequency"] if info.get("baseFrequency") else None
    if middle is not None and any(PurePosixPath(f).name == "procpar" for f in files):
        rfl, rfp, width, reference = (first(meta.get(k)) for k in ("rfl", "rfp", "sw", "reffrq"))
        if rfl and width and reference and abs(moved := ((rfp or 0) - rfl + width / 2) / reference - middle) > 0.3:
            return lambda x: x + moved, "displaced"
    if all(isinstance(meta.get(k), (int, float)) and meta[k] for k in ("OFFSET", "SF", "BF1")) and abs((squeezed := meta["SF"] / meta["BF1"]) - 1) > 0.02:
        return lambda x: meta["OFFSET"] - (meta["OFFSET"] - x) * squeezed, "squeezed"
    if middle and isinstance(meta.get("OFFSET"), (int, float)) and width and abs(meta["OFFSET"] - middle) < 0.01 * width:
        lowest = -5 if nucleus == "13C" else -1.5  # some of these files are right, others show most signals below zero
        shifts = [s["delta"] for r in (spectrum.get("ranges") or {}).get("values") or [] for s in r.get("signals") or []]
        if sum(s < lowest for s in shifts) >= max(2, len(shifts) / 5):
            return lambda x: x + width / 2, "displaced"
    return None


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


def spectrum_of(spectrum: dict, names: dict[int, str], doubtful: set[str], corrected: set[str] = frozenset()) -> dict | None:
    """`corrected` names the folders whose axis bag-bucket has put right itself."""
    info = spectrum["info"]
    if info.get("dimension", 1) != 1 or not info.get("isFt"):
        return None
    files = spectrum["selector"]["files"]
    name, folder = place(spectrum, names)
    nucleus = nucleus_of(info, folder)
    if nucleus not in NUCLEI or str((spectrum.get("meta") or {}).get("ORIGIN")).startswith("SpinWorks"):  # its JCAMP-DX files name no usable zero
        return None
    added = sum(f["value"]["shift"] for f in spectrum.get("filters") or [] if f["name"] == "shiftX")
    axis = None if folder in corrected else corrected_axis(spectrum, nucleus)
    signals = [s for r in (spectrum.get("ranges") or {}).get("values") or [] for s in r.get("signals") or []]
    signals = [(float(s["delta"]), s) for s in signals if isinstance(s.get("delta"), (int, float))]
    if axis:  # the review found the correction in the bag on the right axis
        signals = [(axis[0](shift - added) + added, s) for shift, s in signals]
    signals = [(round(shift, 3), s) for shift, s in signals]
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
    if axis:
        result.update(axis_corrected=axis[1], added=round(added, 3), evidence=f"the axis in the standardised bag is {axis[1]}; put right here",
                      marked=[])  # solvent signals were looked for in the wrong place
    elif added:
        result.update(added=round(added, 3), evidence="scale corrected in the standardised bag")
    elif not any(f.lower().endswith((".jdx", ".dx", "procpar")) for f in files):
        result["added"] = 0.0  # the review has looked at the solvent signal
    if folder in doubtful:
        result["doubtful_phase"] = True
    return result


def bag_peaks(s3, bucket: str, row: dict) -> dict | None:
    """The 1D spectra in the bag of a sample. None if the bag has no viewer file of our own."""
    def read(key: str) -> dict:
        return json.loads(s3.get_object(Bucket=bucket, Key=key)["Body"].read())

    sid = row["id"]
    viewer = next((k for k in remote_files(s3, bucket, f"standardised/{sid}/") if k.endswith(f"/nmrxiv-meta/{sid}.nmrium")), None)
    if not viewer:
        return None
    names = names_of(sid, read(f"original/{sid}/anonymise-report.json"))
    phase, axis, corrected = (set(filter(None, (row.get(k) or "").split(";"))) for k in ("doubtful_phase", "doubtful_axis", "corrected_axis"))
    stored = read(viewer)["nmriumState"]["data"]["spectra"]
    spectra = [spectrum_of(s, names, phase, corrected) for s in stored]
    correlations = [correlations_of(s, names, axis) for s in stored]
    return {"sample_id": sid, "manifest_sha256": row["manifest_sha256"], "reader_version": READER_VERSION,
            "picked_with": "nmr-cli, as stored in the standardised bag", "spectra": [s for s in spectra if s],
            "correlations": [c for c in correlations if c], "problems": []}
