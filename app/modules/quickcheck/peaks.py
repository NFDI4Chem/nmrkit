"""The peaks of the 1D spectra of a sample, picked as nmrXiv does: with nmr-cli's automatic detection."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path, PurePosixPath

from app.modules.dataset.bruker import parameter
from app.modules.dataset.common import UsageError
from app.modules.dataset.reader import find_spectra
from app.modules.quickcheck.downward import SAME, downward_lines, processed, without_tiny

PICKER_VERSION = "5"  # raise it when peaks have to be picked again
TIMEOUT_SECONDS = 600
NUCLEI = ("13C", "1H")

# Solvent: name pattern, and the ranges in which its own signals lie, water included for 1H
SOLVENTS = [
    ("CDCl3", r"cdcl3|chloroform", {"13C": [(76.3, 78.0)], "1H": [(7.2, 7.32), (1.5, 1.66)]}),
    ("DMSO-d6", r"dmso|dimethylsul", {"13C": [(38.6, 41.0)], "1H": [(2.44, 2.58), (3.25, 3.45)]}),
    ("CD3OD", r"cd3od|meod|methanol", {"13C": [(47.8, 50.2)], "1H": [(3.26, 3.36), (4.7, 5.0)]}),
    ("D2O", r"d2o|deuteriumoxide|water", {"13C": [], "1H": [(4.6, 4.9)]}),
    ("acetone-d6", r"acetone", {"13C": [(28.6, 31.0), (205.0, 207.5)], "1H": [(2.0, 2.12), (2.78, 2.9)]}),
    ("pyridine-d5", r"pyridin|pyr|c5d5n", {"13C": [(122.5, 125.0), (134.6, 137.0), (148.9, 151.0)],
                                           "1H": [(8.65, 8.8), (7.5, 7.65), (7.15, 7.28), (4.8, 5.1)]}),
    ("C6D6", r"c6d6|benzene", {"13C": [(127.2, 129.0)], "1H": [(7.1, 7.22), (0.36, 0.46)]}),
    ("THF-d8", r"thf|tetrahydrofuran", {"13C": [(24.2, 26.2), (66.2, 68.3)], "1H": [(1.68, 1.8), (3.54, 3.64), (2.4, 2.52)]}),
    ("CD3CN", r"cd3cn|acetonitril", {"13C": [(0.4, 2.2), (117.6, 119.0)], "1H": [(1.9, 1.98), (2.08, 2.18)]}),
    ("CD2Cl2", r"cd2cl2|dichloromethane|methylenchlorid", {"13C": [(53.0, 54.7)], "1H": [(5.28, 5.36), (1.48, 1.58)]}),
    ("toluene-d8", r"tol", {"13C": [(19.6, 21.2), (124.8, 129.6), (137.0, 138.2)], "1H": [(2.04, 2.14), (6.9, 7.14)]}),
    ("DMF-d7", r"dmf|dimethylformamid", {"13C": [(29.0, 30.6), (34.0, 35.8), (162.2, 164.0)],
                                         "1H": [(2.7, 2.98), (7.98, 8.08), (3.4, 3.55)]}),
]

# Frequent impurities in CDCl3, 1H: water, grease, ethyl acetate, dichloromethane, acetone, diethyl ether
IMPURITIES = {"CDCl3": (0.88, 1.21, 1.26, 2.05, 2.17, 3.48, 4.12, 5.30)}

# 13C signals of the solvent that are split by deuterium: shift in ppm, distance of the lines in Hz
DEUTERIUM_SPLIT = {"CDCl3": (77.16, 32.0), "DMSO-d6": (39.52, 21.0), "CD3OD": (49.0, 21.4), "acetone-d6": (29.84, 19.4),
                   "C6D6": (128.06, 24.3), "CD2Cl2": (53.84, 27.2), "CD3CN": (1.32, 20.7), "THF-d8": (67.21, 22.0)}
SEARCH_PPM = 4.0


def solvent_lines(solvent: str, peaks: list[float], frequency: float | None) -> list[float]:
    """The lines of a solvent in a 13C spectrum, found by their even spacing even if the scale is shifted."""
    if solvent not in DEUTERIUM_SPLIT or not frequency:
        return []
    centre, coupling = DEUTERIUM_SPLIT[solvent]
    step = coupling / frequency
    near = sorted(p for p in peaks if abs(p - centre) < SEARCH_PPM)
    chains = []
    for start in near:
        chain = [start]
        while following := [p for p in near if abs(p - chain[-1] - step) < 0.12 * step]:
            chain.append(min(following, key=lambda p: abs(p - chain[-1] - step)))
        chains.append(chain)
    best = max(chains, key=len, default=[])
    return best if len(best) >= 3 else []


def recognise_solvent(name: str, peaks: list[float], frequency: float | None) -> str:
    """The solvent whose lines a 13C spectrum shows, for spectra that do not name theirs."""
    if solvent_ranges(name)[1]["13C"] or solvent_ranges(name)[0] == "D2O":
        return name
    found = {s: len(solvent_lines(s, peaks, frequency)) for s in DEUTERIUM_SPLIT}
    best = max(found, key=lambda s: found[s])
    return best if found[best] else name


def solvent_ranges(name: str | None) -> tuple[str, dict[str, list[tuple[float, float]]]]:
    plain = re.sub(r"[\s_\-]", "", (name or "").lower())
    for label, pattern, ranges in SOLVENTS:
        if re.search(pattern, plain):
            return label, ranges
    return name or "", {"13C": [], "1H": []}


def wanted_folders(names: list[str], read) -> list[str]:
    """The files needed for the 1D 13C and 1H spectra. `read` gives the text of one file."""
    keep = []
    for top in sorted({n.split("/")[0] for n in names if "/" in n}):
        files = [n for n in names if n.startswith(top + "/")]
        if top not in {"jcamp", "jeol"}:
            if any(n in files for n in (f"{top}/ser", f"{top}/acqu2s")):
                continue
            if f"{top}/acqus" in files and parameter(read(f"{top}/acqus"), "NUC1") not in NUCLEI:
                continue
        keep += files
    return keep


def first(value):
    return value[0] if isinstance(value, list) and value else value


def height(peaks: list[dict], key: str) -> float | None:
    """The strongest line of a signal, with its sign."""
    return max((p[key] for p in peaks or [] if isinstance(p.get(key), (int, float))), key=abs, default=None)


def shifts_of(spectrum: dict) -> list[float]:
    ranges = (spectrum.get("ranges") or {}).get("values") or []
    signals = [s for r in ranges for s in r.get("signals") or [] if isinstance(s.get("delta"), (int, float))]
    lines = [(round(float(s["delta"]), 3), height(s.get("peaks"), "y")) for s in signals]
    if (spectrum.get("info") or {}).get("nucleus") == "13C":
        lines = without_tiny(lines, {shift for (shift, _), s in zip(lines, signals) if s.get("kind", "signal") != "signal"})
    return sorted({shift for shift, _ in lines}, reverse=True)


def with_downward(peaks: list[float], folder: Path, pulse_sequence: str) -> list[float]:
    """The peaks of a 13C spectrum with the lines that point down and that nmr-cli leaves out. `folder` is Bruker's."""
    real = next((p for p in sorted(folder.glob("pdata/*/1r")) if p.with_name("procs").exists()), None)
    spectrum = processed(real.read_bytes(), real.with_name("procs").read_text(encoding="latin1")) if real else None
    if not spectrum:
        return peaks
    found = [shift for shift, _ in downward_lines(*spectrum, pulse_sequence, peaks)]
    return sorted({*peaks, *(p for p in found if all(abs(p - q) > SAME for q in peaks))}, reverse=True)


def pick_peaks(folder: Path, command: list[str]) -> dict:
    """The spectra with their peaks, and what went wrong."""
    output = folder.with_name(folder.name + ".peaks.json")
    try:
        result = subprocess.run([*command, "parse-spectra", "-p", "-d", "--dir-path", str(folder), "-o", str(output)],
                                capture_output=True, timeout=TIMEOUT_SECONDS)
        state = json.loads(output.read_text(encoding="utf-8")) if output.exists() else {}
    except FileNotFoundError:
        raise UsageError(f"{command[0]} not found. Install app/scripts/nmr-cli, or set NMR_CLI to the command that starts it")
    except subprocess.TimeoutExpired:
        return {"spectra": [], "problems": ["nmr-cli timed out"]}
    except ValueError:
        return {"spectra": [], "problems": ["nmr-cli gave no result"]}
    problems = [str(log.get("message", ""))[:200] for log in state.get("logs") or [] if log.get("levelLabel") in {"error", "fatal"}]
    if result.returncode:
        problems.append(f"nmr-cli failed: exit code {result.returncode}")
    spectra = []
    for spectrum in find_spectra(state) or []:
        info = spectrum.get("info") or {}
        nucleus = info.get("nucleus")
        if info.get("dimension", 1) != 1 or nucleus not in NUCLEI or not info.get("isFt"):
            continue
        pulse = info.get("pulseSequence") or ""
        peaks = shifts_of(spectrum)
        name = str((spectrum.get("display") or {}).get("name") or info.get("name") or "")
        if nucleus == "13C":
            peaks = with_downward(peaks, folder / PurePosixPath(name).name, str(first(pulse)))
        spectra.append({"nucleus": nucleus, "solvent": str(first(info.get("solvent")) or ""), "experiment": info.get("experiment") or "",
                        "pulse_sequence": pulse, "frequency": first(info.get("originFrequency")),
                        "name": name, "peaks": peaks})
    return {"spectra": spectra, "problems": problems}
