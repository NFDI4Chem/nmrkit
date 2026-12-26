"""What the raw signal itself says about the solvent, and moving a shift scale to match it."""

from __future__ import annotations

import contextlib
import re
from pathlib import Path

import numpy as np

from app.modules.dataset.bruker import parameter
from app.modules.dataset.common import Blocked, natural, read_text

# Solvents that can be recognised: shifts in ppm, and the C-D coupling of a 1:1:1 triplet in Hz.
CDCL3 = {"1H": 7.26, "13C": 77.16, "coupling": 32.0}
POINTS = 2**18
MIN_SIGNAL = 15  # times the median, about the noise level


def spectrum(exp: Path) -> tuple[np.ndarray, np.ndarray, float]:
    """Shifts, magnitudes and Hz per point of a 1D experiment. Phase and digital filter do not matter here."""
    text = read_text(exp / "acqus")

    def number(key: str) -> float:
        return float(parameter(text, key))

    kind = (">" if number("BYTORDA") else "<") + ("f8" if number("DTYPA") == 2 else "i4")
    raw = np.frombuffer((exp / "fid").read_bytes(), dtype=kind).astype(float)
    if len(raw) < 2048 or len(raw) % 2:
        raise ValueError("signal too short")
    fid = np.roll(raw[0::2] + 1j * raw[1::2], -max(int(float(parameter(text, "GRPDLY") or 0)), 0))[:POINTS]
    width = number("SW_h")
    broadening = 0.3 if parameter(text, "NUC1") == "1H" else 1.5
    fid = fid * np.exp(-np.pi * broadening * np.arange(len(fid)) / width)
    size = np.abs(np.fft.fftshift(np.fft.fft(fid, POINTS)))[::-1]
    hz = number("SFO1") * 1e6 + np.linspace(width / 2, -width / 2, POINTS)
    return hz / number("BF1") - 1e6, size, width / POINTS


def cdcl3_shift(exp: Path) -> float | None:
    """Where the CDCl3 triplet is in a 13C spectrum, or None. A wrong lock moves it by a few ppm."""
    ppm, size, step = spectrum(exp)
    gap = round(CDCL3["coupling"] / step)
    centre = np.where(np.abs(ppm - CDCL3["13C"]) < 9)[0]
    centre = centre[(centre >= gap) & (centre < len(size) - gap)]
    if not len(centre):
        return None
    lines = np.array([size[centre - gap], size[centre], size[centre + gap]])
    lowest = lines.min(axis=0)
    between = np.maximum(size[centre - gap // 2], size[centre + gap // 2])
    fits = np.where((lines.max(axis=0) < 1.6 * lowest) & (between < 0.3 * lowest), lowest, 0)
    best = int(fits.argmax())
    return float(ppm[centre[best]]) if fits[best] > MIN_SIGNAL * np.median(size) else None


def experiments(folder: Path, program: str, nucleus: str) -> list[Path]:
    """1D experiments with a raw signal, in order."""
    found = []
    for acqus in sorted(folder.glob("*/acqus"), key=natural):
        text = read_text(acqus)
        if (acqus.parent / "fid").exists() and parameter(text, "PULPROG").startswith(program) \
                and parameter(text, "NUC1") == nucleus:
            found.append(acqus.parent)
    return found


def solvent_findings(folder: Path) -> list[str]:
    found = []
    for exp in experiments(folder, "zg", "13C"):
        try:
            shift = cdcl3_shift(exp)
        except ValueError:
            continue
        labelled = parameter(read_text(exp / "acqus"), "SOLVENT") or "nothing"
        if shift is None:
            continue
        if labelled != "CDCl3":
            found.append(f"solvent given as {labelled}, but experiment {exp.name} shows CDCl3 at {shift:.2f} ppm")
        elif abs(shift - CDCL3["13C"]) > 1:
            found.append(f"CDCl3 is at {shift:.2f} ppm in experiment {exp.name}, expected {CDCL3['13C']}")
    return found


def readable(function, folders: list[Path]) -> list:
    """The results for all experiments that can be read."""
    results = []
    for exp in folders:
        with contextlib.suppress(ValueError):
            results.append(function(exp))
    return results


def solvent_offsets(folder: Path) -> dict[str, float]:
    """The ppm to add for each nucleus so that CDCl3 is where it belongs."""
    carbon = next((s for s in readable(cdcl3_shift, experiments(folder, "zgpg", "13C")) if s is not None), None)
    proton = next(iter(readable(spectrum, experiments(folder, "zg30", "1H"))), None)
    if carbon is None or proton is None:
        raise Blocked("cannot re-reference: needs a 13C spectrum that shows CDCl3 and a 1H spectrum")
    ppm, size, _ = proton
    moved = CDCL3["13C"] - carbon
    # 1H moves about 0.1 ppm less than 13C; the narrow window keeps aromatic signals out
    near = np.where(np.abs(ppm - (CDCL3["1H"] - moved + 0.1)) < 0.06)[0]
    if not len(near) or size[near].max() < MIN_SIGNAL * np.median(size):
        raise Blocked("cannot re-reference: no CDCl3 signal in the 1H spectrum")
    return {"1H": float(CDCL3["1H"] - ppm[near[size[near].argmax()]]), "13C": float(moved)}


def change(text: str, key: str, new) -> str:
    return re.sub(rf"(?m)^(##\${key}= )(\S+)$", lambda m: m[1] + repr(round(new(float(m[2])), 9)), text)


def move_scale(exp: Path, offsets: dict[str, float]) -> None:
    """Shift the axes of one experiment. The signal files are not touched."""
    for acquired, processed in (("acqus", "procs"), ("acqu2s", "proc2s"), ("acqu3s", "proc3s")):
        path = exp / acquired
        if not path.exists():
            continue
        text = read_text(path)
        nucleus = parameter(text, "NUC1")
        if nucleus not in offsets:
            raise Blocked(f"cannot re-reference: no solvent signal known for {nucleus}")
        factor = 1 - offsets[nucleus] * 1e-6
        base = float(parameter(text, "BF1"))
        text = change(text, "BF1", lambda v: v * factor)
        path.write_text(change(text, "O1", lambda v: v + base * (1 - factor) * 1e6), encoding="utf-8")
        for procs in exp.glob(f"pdata/*/{processed}"):
            text = change(read_text(procs), "SF", lambda v: v * factor)
            procs.write_text(change(text, "OFFSET", lambda v: v + offsets[nucleus]), encoding="utf-8")
