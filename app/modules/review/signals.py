"""Facts taken from the signals themselves, not from what the files say about them."""

from __future__ import annotations

import struct

import numpy as np

from app.modules.dataset.jeol import nucleus, read_text_field, records, signal
from app.modules.review.solvents import SOLVENTS

SEARCH_PPM = 6.0
MAX_POINTS = 2**18
LINE = 8  # times the median of the magnitude spectrum; noise reaches about 4.5
SAME_LINE = 0.15  # ppm
MANY = 200
Range = tuple[float, float]
SPIKE = 10  # times the points after it
CLEAR_PROTON = 25  # times the median
PPM, SECOND = 26, 28  # units in JEOL files


def number(parameters: dict, key: str, default: float | None = None) -> float | None:
    try:
        return float(str(parameters.get(key, "")).split()[0])
    except (ValueError, IndexError):
        return default


def values(raw: bytes, big_endian: bool, double: bool) -> np.ndarray:
    kind = np.dtype((">" if big_endian else "<") + ("f8" if double else "i4"))
    return np.frombuffer(raw, dtype=kind, count=len(raw) // kind.itemsize).astype(float)


def read_fid(raw: bytes, acqus: dict) -> tuple[dict, np.ndarray | None]:
    """The complex signal without the points of the digital filter, and what is wrong with it."""
    x = values(raw, bool(number(acqus, "BYTORDA", 0)), number(acqus, "DTYPA", 0) == 2)
    z = x[: len(x) // 2 * 2][0::2] + 1j * x[: len(x) // 2 * 2][1::2]
    if len(z) < 256 or not np.isfinite(x).all() or not x.any():
        return {"empty": True}, None
    filtered = int(max(number(acqus, "GRPDLY", 0), 0))
    z = np.roll(z, -filtered) if filtered < len(z) else z
    facts = {}
    usual = np.median(np.abs(z[2:200]))
    if usual and np.abs(z[:2]).max() > SPIKE * usual:
        facts["spike"] = round(float(np.abs(z[:2]).max() / usual), 1)
        z = z.copy()
        z[:2] = 0
    return facts, z


def magnitude(z: np.ndarray, width: float, broadening: float, narrow: bool = False) -> np.ndarray:
    """Magnitude spectrum from high to low shift. `narrow` keeps strong lines from covering their neighbours."""
    points = min(max(2 ** int(np.ceil(np.log2(len(z) * 2))), 2**15), MAX_POINTS)
    z = z[:points]
    if narrow:
        z = z[: int(1.5 * width)]
        z = z * np.hanning(len(z))
    z = z * np.exp(-np.pi * broadening * np.arange(len(z)) / width)
    return np.abs(np.fft.fftshift(np.fft.fft(z, points)))[::-1]


def solvent_lines(ppm: np.ndarray, size: np.ndarray, step: float) -> dict[str, tuple[float, float]]:
    """Solvents whose deuterium pattern is in a 13C spectrum: {name: (ppm of the middle line, height over noise)}.

    `step` is the distance of two points in Hz. Only the spacing and the heights of the lines count, so a
    solvent is also found on a shifted scale.
    """
    noise = np.median(size)
    found = {}
    for name, s in SOLVENTS.items():
        gap, half = s.coupling / step, len(s.lines) // 2
        slack = max(int(0.12 * gap), 1)
        margin = int((half + 1) * gap) + slack + 2
        at = np.nonzero(np.abs(ppm - s.carbon) < SEARCH_PPM)[0]
        at = at[(at > margin) & (at < len(size) - margin)]
        if gap < 4 or len(at) < 10 or not noise:
            continue
        low = at[0] - margin
        part = size[low: at[-1] + margin + 1]
        highest = np.lib.stride_tricks.sliding_window_view(np.pad(part, slack, mode="edge"), 2 * slack + 1).max(axis=1)
        i = at - low
        lines = np.array([highest[i + round((n - half) * gap)] / h for n, h in enumerate(s.lines)])
        least = lines.min(axis=0)
        between = np.max([part[i + round((n - half + 0.5) * gap)] / min(s.lines[n], s.lines[n + 1])
                          for n in range(len(s.lines) - 1)], axis=0)
        outside = np.maximum(highest[i - int((half + 1) * gap)], highest[i + int((half + 1) * gap)])
        fits = (lines.max(axis=0) < 2 * least) & (between < 0.7 * least) & (outside < 0.8 * least * s.lines[0])
        score = np.where(fits, least, 0)
        if score.max() <= 0:
            continue
        near = np.nonzero(score > 0.93 * score.max())[0]
        middle = near[np.argmax(part[i[near]])]
        found[name] = (round(float(ppm[at[middle]]), 2), round(float(score.max() * s.lines[0] / noise), 1))
    return found


def count_lines(ppm: np.ndarray, size: np.ndarray, solvent: list[Range]) -> int:
    """Lines that clearly stand out from the noise, without those of the solvents."""
    level = LINE * np.median(size)
    top = (size[1:-1] > level) & (size[1:-1] >= size[:-2]) & (size[1:-1] > size[2:])
    at = np.nonzero(top)[0] + 1
    lines: list[int] = []
    for i in at[np.argsort(-size[at])]:  # strongest first; what is close to a stronger line belongs to it
        if not any(low < ppm[i] < high for low, high in solvent) and all(abs(ppm[i] - ppm[j]) > SAME_LINE for j in lines):
            lines.append(i)
        if len(lines) == MANY:
            break
    return len(lines)


def proton_range(ppm: np.ndarray, size: np.ndarray) -> list[float]:
    """Lowest and highest shift with a clear signal; tells whether a 1H scale can be right at all."""
    clear = ppm[size > CLEAR_PROTON * np.median(size)]
    return [round(float(clear.min()), 2), round(float(clear.max()), 2)] if len(clear) else []


def is_mirrored(raw: bytes, acqus: dict, real: np.ndarray, bins: int = 2048) -> bool:
    """Whether the raw signal gives the mirror image of the finished spectrum `real`. Varian data converted to Bruker files
    can turn the other way round; the finished spectrum is then the right one."""
    _, z = read_fid(raw, acqus)
    if z is None or len(real) < bins or not np.any(real):
        return False
    size = magnitude(z, number(acqus, "SW_h"), 1.0)
    if len(size) < bins:
        return False

    def outline(y: np.ndarray) -> np.ndarray:
        y, each = np.abs(y - np.median(y)), len(y) // bins
        y = np.sqrt(y[:each * bins].reshape(bins, each).max(axis=1))
        return (y - y.mean()) / (y.std() or 1)

    seen, wanted = outline(size), outline(real)
    straight, turned = (max(float(np.mean(np.roll(s, by) * wanted)) for by in range(-8, 9)) for s in (seen, seen[::-1]))
    return turned > straight + 0.1


def signal_facts(raw: bytes, acqus: dict, reference: float, mirrored: bool = False) -> dict:
    """Of the raw signal of a 1D experiment. `reference` is the frequency of 0 ppm in MHz."""
    facts, z = read_fid(raw, acqus)
    if mirrored and z is not None:
        z, facts["mirrored"] = z.conj(), True
    width, carrier = number(acqus, "SW_h"), number(acqus, "SFO1")
    if z is None or not width or not carrier or not reference:
        return facts
    carbon = acqus.get("NUC1") == "13C"
    size = magnitude(z, width, 1.5 if carbon else 0.3)
    facts["height"] = round(float(size.max() / np.median(size)), 1)
    hz = np.linspace(width / 2, -width / 2, len(size))
    ppm = (hz + (carrier - reference) * 1e6) / reference
    if acqus.get("NUC1") == "1H":
        facts["range"] = proton_range(ppm, magnitude(z, width, 0.3, narrow=True))
    if carbon:
        narrow = magnitude(z, width, 1.5, narrow=True)
        facts["solvents"] = solvent_lines(ppm, narrow, width / len(size))
        hidden = [(at - 0.9, at + 0.9) for at, _ in facts["solvents"].values()] + [(-3.0, 3.0)]  # and the reference
        facts["lines"] = count_lines(ppm, narrow, hidden)
    return facts


def real_part(raw: bytes, procs: dict) -> np.ndarray:
    return values(raw, procs.get("BYTORDP") == "1", procs.get("DTYPP") == "2")


def processed_facts(raw: bytes, procs: dict) -> dict:
    """Share of the area below the baseline in a processed 1D spectrum: next to nothing if the phase is right."""
    y = real_part(raw, procs)
    if not len(y) or not y.any():
        return {"empty": True}
    y = y - np.median(y)
    noise = 1.4826 * np.median(np.abs(y)) or np.abs(y).max() / 1e4
    above, below = y[y > 8 * noise].sum(), -y[y < -8 * noise].sum()
    height = float(np.abs(y).max() / noise)
    return {"height": round(height, 1), "negative": round(float(below / (above + below)), 3) if above + below else 0.0}


def jeol_facts(blob: bytes) -> dict:
    """Of a one-dimensional JEOL Delta file, which holds either the raw signal or the finished spectrum.

    In the header (always big-endian): 14 number format, 24 kind of axis, 32 unit of the axis, 176 points,
    208 and 240 first and last point with data, 272 and 336 the values of the axis there.
    """
    order = ">" if blob[8] == 0 else "<"
    text = {name: read_text_field(raw[16:32]) for name, kind, raw in records(blob) if kind == 0}
    values_of = {name: struct.unpack_from(order + "d", raw, 16)[0] for name, kind, raw in records(blob) if kind == 2}
    whole = {name: struct.unpack_from(order + "i", raw, 16)[0] for name, kind, raw in records(blob) if kind == 1}
    # frequencies are stored in Hz, or in MHz with the prefix in the unit; both are clear from the size
    frequency, width = values_of.get("x_freq", 0.0), values_of.get("x_sweep", 0.0)
    frequency = frequency / 1e6 if frequency > 1e5 else frequency
    axes = [nucleus(text.get(f"{axis}_domain", "")) for axis in "xyz"[:max(blob[12], 1)]]
    facts = {"format": "jeol", "nucleus": axes[0], "program": text.get("experiment", ""), "solvent": text.get("solvent", ""),
             "SFO1": frequency or None, "SW_h": width or None, "NS": whole.get("total_scans"),
             "TE": round(values_of["temp_get"] + 273.15, 1) if -200 < values_of.get("temp_get", -999) < 200 else None, "two_d": blob[12] > 1}
    if blob[12] > 1 or not frequency or not width or blob[24] not in (1, 3):
        return facts
    points, first, last = (struct.unpack_from(">I", blob, at)[0] for at in (176, 208, 240))
    kind = order + ("f4" if blob[14] >> 6 == 1 else "f8")
    data = np.frombuffer(signal(blob), kind).astype(float)
    parts = [data[i * points: (i + 1) * points][first: last + 1] for i in range(2 if blob[24] == 3 else 1)]
    if len(parts[0]) < 256 or not np.isfinite(data).all() or not data.any():
        return {**facts, "signal": {"empty": True}}
    z = parts[0] + 1j * parts[1] if len(parts) == 2 else parts[0]
    carbon = axes[0] == "13C"
    if blob[33] == PPM:
        start, stop = (struct.unpack_from(">d", blob, at)[0] for at in (272, 336))
        size, ppm, facts["finished"] = np.abs(z), np.linspace(start, stop, len(z)), True
        width = abs(start - stop) * frequency
    elif blob[33] == SECOND and len(parts) == 2:
        size = magnitude(z.conj(), width, 1.5 if carbon else 0.3, narrow=carbon)  # JEOL turns the other way
        ppm = values_of.get("x_offset", 0.0) + np.linspace(width / 2, -width / 2, len(size)) / frequency
    else:
        return facts
    found = {"height": round(float(size.max() / (np.median(size) or 1)), 1)}
    if carbon:
        found["solvents"] = solvent_lines(ppm, size, width / len(size))
        hidden = [(at - 0.9, at + 0.9) for at, _ in found["solvents"].values()] + [(-3.0, 3.0)]
        found["lines"] = count_lines(ppm, size, hidden)
    if axes[0] == "1H":
        found["range"] = proton_range(ppm, size)
    return {**facts, "signal": found}
