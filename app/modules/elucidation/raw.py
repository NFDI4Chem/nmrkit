"""Processes raw Bruker spectra, so that a person does not have to do it in TopSpin first.

nmrkit's own nmr-cli does the Fourier transforms, in the direct and the indirect axis, and the phase of 13C and 1H. Here the phases of the
others are corrected, and the result is written into the experiment as TopSpin would (pdata/1 with 1r or 2rr), for the same reader.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path

import numpy as np

from app.modules.elucidation import spectra

SECONDS = 120  # for all spectra of a sample
MEMORY = 1500  # MB for nmr-cli
TRIED = "tried_2"  # an empty file in a sample whose raw spectra have been here; raise the number when this program can do more
MOST_LINES = 40  # that decide about a phase
LEAST_SNR = 15
MAX_SLOPE = 200  # degrees across the spectrum
SLOPE_COST = 0.02  # for MAX_SLOPE: of two slopes that fit alike the smaller one is right
NEAR_CARBON = 90  # degrees by which the slope of a DEPT may differ from the 13C spectrum
WIDE_SLOPE = 600  # where the DEPT differs after all
GOOD_FIT = 0.9
LINE_BROADENING = 1.0  # Hz for 13C
WIDTHS_AGREE = 0.005
NEAR_LINE = 0.5  # ppm
AROMATIC = (118, 165)  # ppm of a CH; the =CH2 beside it lies lower
MOST_OFF = 5  # ppm between two references
MOST_SOLVENT_OFF = 1.5
MULTIPLETS = {  # Hz between the lines of a solvent in 13C, and their heights
    "CDCl3": (32.0, (1, 1, 1)), "DMSO": (21.0, (1, 3, 6, 7, 6, 3, 1)), "MeOD": (21.4, (1, 3, 6, 7, 6, 3, 1)), "Acetone": (19.4, (1, 3, 6, 7, 6, 3, 1)),
    "C6D6": (24.3, (1, 1, 1)), "CD2Cl2": (27.0, (1, 2, 3, 2, 1)), "CD3CN": (21.0, (1, 3, 6, 7, 6, 3, 1)),
}

one_at_a_time = threading.Lock()


def program() -> str | None:
    return shutil.which(os.environ.get("NMR_CLI", "nmr-cli"))


def process(root: Path) -> None:
    """Processes what has only raw data. What cannot be processed stays as it is, and counts as not processed."""
    try:
        process_all(root)
    except Exception:  # a full disk, for example; what is processed already can still be read
        if root.exists():  # else the sample was deleted meanwhile
            logging.getLogger(__name__).exception("cannot process the raw spectra")


def process_all(root: Path) -> None:
    if (root / TRIED).exists():
        return
    with one_at_a_time:
        waiting = [folder for folders in spectra.experiments(root, processed=False).values() for folder in folders
                   if spectra.kind_of(folder) != "apt"]  # nothing says which way is up in an APT, and wrong signs are worse than none
        cli = program()
        if waiting and not cli:
            logging.getLogger(__name__).warning("nmr-cli is missing, so raw spectra stay unread")
        if not waiting or not cli or (root / TRIED).exists():
            return
        # beside the sample: nmr-cli would make the folder of a sample again that is deleted meanwhile
        with tempfile.TemporaryDirectory(prefix=".upload-raw-", dir=root.parent) as work:
            transform(cli, waiting, Path(work))
            known = {"zero": known_zero(root)}
            order = ["dept90", "dept135", "13c"]  # these help with the others
            for number, folder in sorted(enumerate(waiting), key=lambda x: -order.index(k) if (k := spectra.kind_of(x[1])) in order else 1):
                try:
                    write(folder, Path(work) / str(number), known)
                except Exception:
                    if not root.exists():
                        return
                    logging.getLogger(__name__).exception("cannot process %s", folder.name)
        (root / TRIED).touch()


def transform(cli: str, folders: list[Path], work: Path) -> None:
    asked = "".join(json.dumps({"dir": str(folder.absolute()), "p": True, "processed": str((work / str(n)).absolute())}) + "\n" for n, folder in enumerate(folders))
    try:
        subprocess.run([cli, "serve-spectra"], input=asked.encode(), capture_output=True, timeout=SECONDS,
                       env=os.environ | {"NODE_OPTIONS": f"--max-old-space-size={MEMORY}"})
    except subprocess.TimeoutExpired:
        logging.getLogger(__name__).warning("nmr-cli did not finish")  # the spectra it did finish are used


def write(folder: Path, made: Path, known: dict) -> None:
    """Phases one spectrum and stores it as pdata/1 of its experiment. `known` is what the spectra before it tell about this one, and gets
    more here: `zero`, the frequency at 0 ppm for each nucleus; `phase`, that of the 13C spectrum; `signs`, ppm and heights of the DEPT-135."""
    if not (made / "1.json").exists():
        return
    zero = known["zero"]
    about = json.loads((made / "1.json").read_text())
    parts = {name: np.fromfile(made / f"1.{name}", "<f8").reshape(about["shape"]) for name in about["parts"]}
    two = len(about["shape"]) == 2
    if (folder / "acqu2s").exists() != two:
        return
    kind = spectra.kind_of(folder)
    ppm = np.linspace(*about["y" if two else "x"], about["shape"][0])
    if not two and kind != "1h" and "im" in parts:
        width = abs(about["x"][1] - about["x"][0]) * spectra.number(folder, "SFO1")
        parts["re"], parts["im"] = windowed(parts["re"], parts["im"], lambda points, _: np.exp(-np.pi * LINE_BROADENING * points / width))
    if two:
        data = phased_2d(parts, ppm, known.get("signs"), edited=kind == "hsqc")
    else:
        data = phased_1d(parts, ppm, about.get("phase"), known.get("phase")) if kind in ("dept135", "dept90") else parts["re"]
    if not np.isfinite(data).all() or not data.any():
        return
    if kind in ("dept135", "dept90", "hsqc"):
        data = upright(data, ppm, known.get("signs") if two else None, sure=not two and "phase" in known)
        if kind == "dept135":
            known["signs"] = ppm, data
    if kind == "13c" and about.get("phase"):
        known["phase"] = about["phase"]
    axes = [("procs", "acqus", "x"), ("proc2s", "acqu2s", "y")][:len(about["shape"])]
    states = {}
    for (name, acquired, axis), size in zip(axes, reversed(about["shape"])):
        states[name] = frequency(folder / acquired, about[axis], name == "procs") | {"SI": size, "XDIM": size}
        nucleus = np.atleast_1d(about["nucleus"])[0 if axis == "x" else 1]
        if kind == "13c" and nucleus not in zero:
            off = solvent_offset(data, about["x"], spectra.parameter(folder, "SOLVENT"), spectra.number(folder, "SFO1"))
            zero[nucleus] = states[name]["SF"] * (1 + off / 1e6)
        if nucleus in zero and abs(zero[nucleus] / states[name]["SF"] - 1) < MOST_OFF * 1e-6:
            states[name]["SF"] = zero[nucleus]
    power = int(np.floor(np.log2(2**29 / np.abs(data).max())))
    states["procs"] |= {"NC_proc": -power, "BYTORDP": 0, "DTYPP": 0}
    ready = Path(tempfile.mkdtemp(dir=made))
    for name, values in states.items():
        (ready / name).write_text("##TITLE= Parameter file\n##JCAMPDX= 5.0\n" + "".join(f"##${k}= {v}\n" for k, v in values.items()) + "##END=\n")
    turned = data[::-1, ::-1] if two else data[::-1]  # TopSpin stores the highest shift first
    np.rint(turned * 2.0**power).astype("<i4").tofile(ready / ("2rr" if two else "1r"))
    (ready / spectra.MADE_HERE).touch()
    ready.chmod(0o755)
    target = folder / "pdata" / "1"
    target.parent.mkdir(exist_ok=True)
    shutil.rmtree(target, ignore_errors=True)
    ready.rename(target)


def known_zero(root: Path) -> dict[str, float]:
    """The frequency at 0 ppm for each nucleus, from the spectra that were processed elsewhere and so may have been referenced."""
    return {nucleus: float(found[1]) for kind, nucleus in (("1h", "1H"), ("13c", "13C")) for folder in spectra.experiments(root).get(kind, [])[:1]
            if (procs := folder / "pdata" / "1" / "procs").exists() and (found := re.search(r"^##\$SF=\s*([\d.]+)", procs.read_text(errors="replace"), re.M))}


def solvent_offset(data: np.ndarray, ends: list[float], solvent: str, mhz: float) -> float:
    """How many ppm the lines of the solvent lie above their usual place; 0 if they are not found."""
    lines = spectra.solvent_of(solvent)
    pattern = next((v for k, v in MULTIPLETS.items() if solvent.lower().startswith(k.lower())), None)
    if not lines or not pattern:
        return 0.0
    ppm = np.linspace(*ends, len(data))
    noise = 1.4826 * float(np.median(np.abs(data - np.median(data)))) or 1.0
    coupling, heights = pattern
    centres = lines[0][0] + np.arange(-MOST_SOLVENT_OFF, MOST_SOLVENT_OFF, 0.005)
    away = (np.arange(len(heights)) - (len(heights) - 1) / 2) * coupling / mhz
    # the weakest line of the pattern, each relative to its share, tells the multiplet from a single strong line
    fits = np.min([np.interp(centres + a, ppm, data) / h for a, h in zip(away, heights)], axis=0)
    best = int(fits.argmax())
    return float(centres[best] - lines[0][0]) if fits[best] > LEAST_SNR * noise else 0.0


def frequency(file: Path, ends: list[float], direct: bool) -> dict[str, float]:
    """SF, the frequency at 0 ppm. The reader takes the width from the acquisition, so it has to be the one of the axis."""
    text = file.read_text(errors="replace")

    def value(name: str) -> float:
        return float(re.search(rf"^##\${name}=\s*(\S+)", text, re.M)[1])

    carrier = value("SFO1")
    width = value("SW_h") if direct else value("SW") * carrier
    sf = (carrier * 1e6 + width / 2) / (max(ends) + 1e6)
    if abs((max(ends) - min(ends)) * sf / width - 1) > WIDTHS_AGREE:
        raise ValueError("the axis has another width than the acquisition")
    return {"SF": sf, "SW_p": width, "OFFSET": max(ends)}


def tops(height: np.ndarray) -> tuple[np.ndarray, ...]:
    """Where the strongest separate lines are."""
    from scipy.ndimage import maximum_filter

    noise = 1.4826 * float(np.median(np.abs(height - np.median(height)))) or 1.0
    top = (height == maximum_filter(height, size=[max(5, n // 200) for n in height.shape])) & (height > np.median(height) + LEAST_SNR * noise)
    at = np.nonzero(top)
    strongest = np.argsort(-height[at])[:MOST_LINES]
    return tuple(a[strongest] for a in at)


def angles(pairs: list[tuple[np.ndarray, np.ndarray]], place: np.ndarray, most: int = MAX_SLOPE, signs: np.ndarray | None = None) -> tuple[float, float, float]:
    """The turn and its change across the spectrum, in radians, after which the lines are in the real part. Lines may point up or down,
    unless `signs` says for a line which way (1 or -1, 0 if not known). `place` runs from 0 to 1 along the axis. The third number says how well
    the lines fit, 1 at best."""
    size = np.sqrt(sum(a**2 + b**2 for a, b in pairs))
    weight = 1 / np.sqrt(np.maximum(size, 1e-300))  # so that a solvent does not decide alone
    # Re(z² e^2ia) is largest for the same turn as the sum of squares of the real parts, and takes pairs together
    square = sum((a + 1j * b)**2 for a, b in pairs) / np.maximum(size, 1e-300)**2 * (weight * size)
    if signs is None or not signs.any():
        signs = np.zeros(len(place))
    if len(place) < 3:
        most = 0
    slopes = np.radians(np.arange(-most, most + 1))
    sums = (square[None, :] * np.exp(2j * slopes[:, None] * place[None, :])).sum(1)
    quality = np.abs(sums) / np.abs(square).sum() - SLOPE_COST * np.abs(slopes) / np.radians(MAX_SLOPE)
    turns = -np.angle(sums) / 2
    line = pairs[0][0] + 1j * pairs[0][1]
    right = (line / np.sqrt(np.maximum(np.abs(line), 1e-300)) * signs)[None, :]
    agree = (right * np.exp(1j * (turns[:, None] + slopes[:, None] * place[None, :]))).real.sum(1) / (np.sqrt(np.abs(line)).sum() or 1)
    best = int((quality + np.abs(agree)).argmax())
    return float(turns[best] + (np.pi if agree[best] < 0 else 0)), float(slopes[best]), float(np.abs(sums[best]) / np.abs(square).sum())


def turned(a: np.ndarray, b: np.ndarray, turn: float, slope: float, axis: int) -> tuple[np.ndarray, np.ndarray]:
    shape = [1] * a.ndim
    shape[axis] = -1
    angle = (turn + slope * np.linspace(0, 1, a.shape[axis])).reshape(shape)
    cos, sin = np.cos(angle), np.sin(angle)
    return a * cos - b * sin, a * sin + b * cos


def phased_1d(parts: dict[str, np.ndarray], ppm: np.ndarray, used: dict | None = None, carbon: dict | None = None) -> np.ndarray:
    """A DEPT. `used` is the phase that nmr-cli gave it, `carbon` that of the 13C spectrum, which shows which way is up."""
    if "im" not in parts:
        return parts["re"]
    re, im = parts["re"], parts["im"]
    at = tops(np.hypot(re, im))
    if not len(at[0]):
        return re
    place = at[0] / (len(re) - 1)
    signs = expected(ppm[at[0]])
    if used and carbon:
        change = [np.radians(carbon.get(k, 0) - used.get(k, 0)) for k in ("ph0", "ph1")]
        re, im = turned(re, im, change[0] + change[1], -change[1], 0)  # nmr-cli counts ph1 from the other end
        turn, slope, fit = angles([(re[at], im[at])], place, NEAR_CARBON, signs)
        if fit < GOOD_FIT:
            turn, slope, _ = angles([(re[at], im[at])], place, WIDE_SLOPE, signs)
        elif not signs.any() and abs((turn + slope / 2 + np.pi / 2) % (2 * np.pi)) > np.pi:
            turn += np.pi
        return turned(re, im, turn, slope, 0)[0]
    turn, slope, _ = angles([(re[at], im[at])], place, signs=signs)
    return turned(re, im, turn, slope, 0)[0]


def phased_2d(parts: dict[str, np.ndarray], ppm: np.ndarray, dept: tuple | None, edited: bool) -> np.ndarray:
    """An HSQC in absorption, for the signs of an edited one; of the others the magnitude, as is usual for HMBC and COSY."""
    from scipy.ndimage import uniform_filter

    if len(parts) < 4:
        return np.sqrt(sum(p**2 for p in parts.values())) if parts["rr"].min() < -0.05 * parts["rr"].max() else parts["rr"]
    if not edited:
        return np.sqrt(sum(p**2 for p in parts.values()))
    parts = smoothed(parts)
    size = np.sqrt(sum(p**2 for p in parts.values()))
    at = tops(size)
    if not len(at[0]):
        return parts["rr"]
    rr, ri, ir, ii = (parts[k] for k in ("rr", "ri", "ir", "ii"))

    def around(part: np.ndarray) -> np.ndarray:
        """The whole of each line: a single point of a line this narrow has a phase of its own."""
        return uniform_filter(part, size=(5, 7), mode="constant")[at]

    # ir is imaginary in the direct axis, ri in the indirect one
    places = [a / (n - 1) for a, n in zip(at, rr.shape)]
    *turn, _ = angles([(around(rr), around(ir)), (around(ri), around(ii))], places[1])
    rr, ir = turned(rr, ir, *turn, 1)
    ri, ii = turned(ri, ii, *turn, 1)
    *turn, _ = angles([(around(rr), around(ri))], places[0], signs=expected(ppm[at[0]], dept))
    return turned(rr, ri, *turn, 0)[0]


def expected(places: np.ndarray, dept: tuple[np.ndarray, np.ndarray] | None = None) -> np.ndarray:
    """1 for lines of CH and CH3, -1 for CH2, 0 if not known. An aromatic carbon with a proton is always a CH; `dept` has ppm and heights
    of the DEPT-135."""
    signs = ((places > AROMATIC[0]) & (places < AROMATIC[1])).astype(float)
    if dept is None:
        return signs
    near = np.abs(dept[0][:, None] - places) < NEAR_LINE
    heights = np.array([dept[1][n][np.abs(dept[1][n]).argmax()] if n.any() else 0.0 for n in near.T])
    return np.where(signs, signs, np.sign(heights) * (np.abs(heights) > 0.1 * np.abs(dept[1]).max()))


def smoothed(parts: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Lets the signal end softly in both axes. The indirect one is measured so briefly that strong peaks have side lobes otherwise, and
    these look like protons on the neighbouring carbons."""
    out = dict(parts)
    for real, imaginary in (("rr", "ri"), ("ir", "ii")):
        out[real], out[imaginary] = windowed(out[real], out[imaginary], soft_end)
    for real, imaginary in (("rr", "ir"), ("ri", "ii")):
        out[real], out[imaginary] = (a.T for a in windowed(out[real].T, out[imaginary].T, soft_end))
    return out


def soft_end(points: np.ndarray, size: np.ndarray) -> np.ndarray:
    filled = np.flatnonzero(size > 0.02 * size.max())
    measured = int(filled.max()) + 1 if len(filled) else len(size)
    return np.where(points < measured, np.cos(np.pi / 2 * points / measured)**2, 0)


def windowed(real: np.ndarray, imaginary: np.ndarray, window) -> tuple[np.ndarray, np.ndarray]:
    """Goes back to the measured signal along the first axis and multiplies it by `window(points, size)`: the number of each point, and how
    strong the signal is there."""
    signal = np.fft.ifft(real + 1j * imaginary, axis=0)
    size = np.abs(signal).reshape(len(signal), -1).sum(1)
    n = len(size)
    points = np.arange(n)
    if size[1:n // 2].sum() < size[n // 2 + 1:].sum():  # it runs backwards
        points = -points % n
    factor = window(points, size[np.argsort(points)])
    spectrum = np.fft.fft(signal * factor.reshape(-1, *[1] * (signal.ndim - 1)), axis=0)
    return spectrum.real, spectrum.imag


def upright(data: np.ndarray, ppm: np.ndarray, signs: tuple[np.ndarray, np.ndarray] | None, sure: bool) -> np.ndarray:
    """CH and CH3 upwards. If no line tells (`expected`), the spectrum stays if it is `sure`, else the sum of the lines decides."""
    at = tops(np.abs(data))
    heights = data[at]
    agree = (np.sign(heights) * np.sqrt(np.abs(heights)) * expected(ppm[at[0]], signs)).sum()
    return data if (agree or (1 if sure else heights.sum())) >= 0 else -data
