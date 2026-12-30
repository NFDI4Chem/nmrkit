"""From a folder of Bruker spectra to one short table that a language model can read.

AILSA's peak pickers return thousands of peaks for an HMBC. Here they are matched with the carbon lines and with the protons
of the HSQC, by the rules of AILSA's nmr-analysis reference. What is left out is counted, and what is uncertain is marked:
the decisions stay with whoever reads the table.
"""

from __future__ import annotations

import re
import warnings
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median

import numpy as np

SOLVENTS = {  # name in TopSpin: (13C shift, half the width of its multiplet, 1H of the rest) for each carbon
    "CDCl3": [(77.16, 0.6, 7.26)], "DMSO": [(39.52, 0.9, 2.50)], "MeOD": [(49.0, 0.9, 3.31)],
    "Acetone": [(29.84, 0.9, 2.05), (206.26, 0.4, None)], "C6D6": [(128.06, 0.6, 7.16)], "CD2Cl2": [(53.84, 0.9, 5.32)],
    "CD3CN": [(1.32, 0.9, 1.94), (118.26, 0.4, None)], "Pyr": [(123.87, 0.8, 7.22), (135.91, 0.8, 7.58), (150.35, 0.8, 8.74)],
}
LEAST_POINTS = 4096  # of a 1D spectrum
SNR = 5.0
NEAR_DEPT = 0.3  # ppm between a 13C line and the same line in a DEPT
NEAR_HSQC = 1.0
NEAR_PROTON = 0.05
LEAK = (1.5, 0.3)  # ppm of 13C and 1H around an HSQC peak where an HMBC peak is a one-bond remainder
ONE_BOND = (110, 260)  # Hz, coupling of a proton with its own carbon
MOST_CANDIDATES = 4  # carbons that one HMBC peak may belong to
STRONGEST = 12  # HMBC peaks given for each proton
NARROW = 4  # Hz, a singlet a third up its height
MADE_HERE = "made_here"  # an empty file beside a spectrum that raw.py processed


@dataclass
class Carbon:
    n: int
    ppm: float
    height: float
    snr: float
    dept135: str = ""
    dept90: str = ""
    apt: str = ""
    protons: list[float] = field(default_factory=list)
    hsqc_sign: str = ""

    def hydrogens(self, seen: set[str]) -> str:
        """What the spectra say about the number of hydrogens; `seen` are the experiments that exist."""
        if self.dept135 == "-" or not self.dept135 and self.hsqc_sign == "-":
            return "CH2"
        if self.dept135 == "+" or self.protons:
            if self.ppm > 90:
                return "CH"
            if "dept90" in seen:
                return "CH" if self.dept90 else "CH3"
            return "CH or CH3" if self.dept135 or self.hsqc_sign else "CH, CH2 or CH3"
        return "C" if seen & {"dept135", "hsqc"} else "unknown"


def formula_of(text: str) -> dict[str, int]:
    """C7H5NO3 to {"C": 7, ...}."""
    text = re.sub(r"\s", "", text)
    if not re.fullmatch(r"([A-Z][a-z]?\d*)+", text):
        raise ValueError(f"cannot read the formula {text!r}, write it like C7H5NO3")
    counts: dict[str, int] = defaultdict(int)
    for element, number in re.findall(r"([A-Z][a-z]?)(\d*)", text):
        counts[element] += int(number or 1)
    return dict(counts)


def unsaturation(counts: dict[str, int]) -> float:
    """Rings plus double bonds."""
    ones = sum(counts.get(e, 0) for e in ("H", "F", "Cl", "Br", "I"))
    return (2 * counts.get("C", 0) + 2 + counts.get("N", 0) + counts.get("P", 0) - ones) / 2


def parameter(folder: Path, name: str) -> str:
    found = re.search(rf"^##\${name}=\s*<?([^>\n]*)>?", (folder / "acqus").read_text(errors="replace"), re.M)
    return found[1].strip() if found else ""


def made_here(folders: list[Path]) -> bool:
    return any((f / "pdata" / "1" / MADE_HERE).exists() for f in folders)


def number(folder: Path, name: str) -> float:
    return float(parameter(folder, name))


def kind_of(folder: Path) -> str:
    """1h, 13c, dept135, dept90, apt, hsqc, hmbc, cosy, or an empty text for what is not used here."""
    program, nucleus = parameter(folder, "PULPROG").lower(), parameter(folder, "NUC1")
    if (folder / "acqu2s").exists():
        for words, kind in ((("hmbc",), "hmbc"), (("hsqc", "hmqc"), "hsqc"), (("cosy",), "cosy")):
            if any(w in program for w in words):
                return kind if parameter(folder, "NUC1") == "1H" else ""
        return ""
    if nucleus == "13C":
        if "dept" in program and "deptq" not in program:
            return "dept90" if "90" in program else "dept135" if "135" in program else ""
        if "deptq" in program:
            return "apt"
        return "apt" if "jmod" in program or "apt" in program else "13c"
    return "1h" if nucleus == "1H" and not (folder / "ser").exists() else ""


def is_spectrum(name: str, size: int, two: bool) -> bool:
    """Whether a file in pdata is the spectrum of its experiment. TopSpin also writes 1r files into 2D experiments (projections), and small
    ones into pdata/700 and up of any experiment (profiles of shaped pulses)."""
    return name == "2rr" if two else name == "1r" and size >= LEAST_POINTS * 4


def experiments(root: Path, processed: bool = True) -> dict[str, list[Path]]:
    """The experiments of each kind with a spectrum, or with `processed` False those that only have raw data."""
    found: dict[str, list[Path]] = defaultdict(list)
    for acqus in sorted(root.rglob("acqus"), key=lambda p: (len(p.parts), p.parent.name.zfill(9))):
        folder = acqus.parent
        two = (folder / "acqu2s").exists()
        if processed == any(is_spectrum(f.name, f.stat().st_size, two) for f in folder.glob("pdata/*/*r")):
            if kind := kind_of(folder):
                found[kind].append(folder)
    return found


def lines_of(folder: Path) -> list:
    from ailsa.processing.peak_picker import AdaptivePeakPicker
    from app.modules.elucidation.reader import BrukerReader

    spectrum = BrukerReader.read_1d(folder)
    negative = bool(np.min(spectrum.data) < -0.05 * np.max(np.abs(spectrum.data)))
    peaks = AdaptivePeakPicker.pick_peaks(spectrum, detect_negative=negative, snr_floor=SNR, use_snr=True).peaks
    return [p for p in peaks if p.snr]


def without_satellites(peaks: list) -> list:
    """Without the feet and satellites of much stronger lines."""
    return [p for p in peaks if not any(abs(p.position - q.position) <= near and abs(q.intensity) >= times * abs(p.intensity)
                                        for q in peaks if q is not p for near, times in ((0.05, 5), (0.35, 15)))]


@dataclass
class Peak:
    f1_position: float
    f2_position: float
    intensity: float
    snr: float


def peaks_2d(spectrum, least: float, negative: bool = False) -> list[Peak]:
    """All local maxima above `least` times the noise.

    Not AILSA's picker: it gives one peak for each connected region, so that in an HMBC the ridge of noise at a strong
    methyl group joins its peaks and all but the strongest are lost.
    """
    from scipy.ndimage import maximum_filter

    data = np.asarray(spectrum.data, float)
    noise = 1.4826 * float(np.median(np.abs(data - np.median(data)))) or 1.0
    found = []
    for way in (1, -1) if negative else (1,):
        height = way * data
        top = (height == maximum_filter(height, size=(5, 9))) & (height > least * noise)
        found += [Peak(float(spectrum.f1_ppm_scale[a]), float(spectrum.f2_ppm_scale[b]), float(data[a, b]), float(height[a, b] / noise))
                  for a, b in zip(*np.nonzero(top))]
    return found


def strong_half(peaks: list) -> float:
    """The middle height of the lines that are not much weaker than the strongest one."""
    heights = [abs(p.intensity) for p in peaks]
    return median(h for h in heights if h >= 0.1 * max(heights)) if heights else 0.0


def solvent_of(name: str) -> list[tuple]:
    return next((lines for key, lines in SOLVENTS.items() if name.lower().startswith(key.lower())), [])


def carbon_lines(peaks: list, solvent: list[tuple]) -> tuple[list, dict[str, list[float]]]:
    """The lines of the compound, and what was taken out and why."""
    out: dict[str, list[float]] = defaultdict(list)
    kept = []
    for p in peaks:
        if any(abs(p.position - ppm) <= wide for ppm, wide, _ in solvent):
            out["solvent"].append(round(p.position, 2))
        elif abs(p.position) <= 1:
            out["reference"].append(round(p.position, 2))
        else:
            kept.append(p)
    clean = without_satellites(kept)
    limit = 0.04 * strong_half(clean)
    lines = [p for p in clean if p.intensity >= limit]
    out["weak"] = [round(p.position, 2) for p in clean if p.intensity < limit]
    return sorted(lines, key=lambda p: -p.position), {k: sorted(v, reverse=True) for k, v in out.items() if v}


def nearest(carbons: list[Carbon], ppm: float, near: float) -> Carbon | None:
    best = min(carbons, key=lambda c: abs(c.ppm - ppm), default=None)
    return best if best and abs(best.ppm - ppm) <= near else None


def sign(value: float) -> str:
    return "+" if value > 0 else "-"


def add_dept(carbons: list[Carbon], folder: Path, kind: str, solvent: list[tuple]) -> list[float]:
    """Writes the signs to the carbons. Returns lines that no carbon has."""
    peaks, _ = signed_lines(folder, solvent)
    limit, extra = 0.08 * strong_half(peaks), []
    ratios = [abs(p.intensity) / c.height for p in peaks if abs(p.intensity) > limit and (c := nearest(carbons, p.position, NEAR_DEPT)) and c.height]
    leak = 0.2 * median(ratios) if ratios else 0  # a carbon without hydrogens is much weaker here than in the 13C spectrum
    if kind == "dept90" and ratios:  # only CH belong here; what is left of CH2 and CH3 is several times weaker
        leak = max(leak, 0.4 * max(ratios))
    for p in sorted(peaks, key=lambda p: abs(p.intensity)):  # the strongest last, so that it decides
        if abs(p.intensity) < limit:
            continue
        if carbon := nearest(carbons, p.position, NEAR_DEPT):
            if abs(p.intensity) < leak * carbon.height:
                continue
            setattr(carbon, kind, sign(p.intensity))
        else:
            extra.append(round(p.position, 2))
    high = [c for c in carbons if c.ppm > 100 and getattr(c, kind)]
    if kind == "dept135" and high and all(c.dept135 == "-" for c in high):  # =CH2 aside, these are CH
        for c in carbons:
            c.dept135 = {"-": "+", "+": "-"}.get(c.dept135, "")
    return extra


def signed_lines(folder: Path, solvent: list[tuple]) -> tuple[list, int]:
    peaks = [p for p in lines_of(folder) if not any(abs(p.position - ppm) <= wide for ppm, wide, _ in solvent)]
    clean = without_satellites(peaks)
    return clean, len(peaks) - len(clean)


def add_hsqc(carbons: list[Carbon], folder: Path, solvent: list[tuple]) -> tuple[list[list[float]], list[list[int]]]:
    """Writes proton shifts to the carbons. Returns peaks that fit no carbon, and carbons too close for the HSQC."""
    from app.modules.elucidation.reader import BrukerReader

    spectrum = BrukerReader.read_2d(folder)
    edited = bool(spectrum.data.min() < -0.05 * np.abs(spectrum.data).max())
    peaks = peaks_2d(spectrum, SNR, edited)
    peaks = [p for p in peaks if abs(p.intensity) > 0.02 * max(abs(q.intensity) for q in peaks)]
    peaks = [p for p in peaks if not any(h and abs(p.f1_position - c) < 1.5 and abs(p.f2_position - h) < 0.1 for c, _, h in solvent)]
    if edited:  # the foot of a strong peak with the other sign looks like a CH2
        peaks = [p for p in peaks if not any(sign(p.intensity) != sign(q.intensity) and abs(q.intensity) > 5 * abs(p.intensity)
                                             and abs(p.f2_position - q.f2_position) <= NEAR_PROTON for q in peaks)]
    top = max((abs(p.intensity) for p in peaks), default=0)
    offs = [p.f1_position - c.ppm for p in peaks if abs(p.intensity) > 0.2 * top and (c := nearest(carbons, p.f1_position, 2.0))]
    off = median(offs) if len(offs) >= 3 and max(offs) - min(offs) < 1.0 else 0.0
    of: dict[int, list] = defaultdict(list)
    extra = []
    for p in peaks:
        if carbon := nearest(carbons, p.f1_position - off, NEAR_HSQC):
            of[carbon.n].append(p)
        elif abs(p.intensity) > 0.05 * top:
            extra.append([round(p.f1_position - off, 1), round(p.f2_position, 2)])
    usual = median(max(abs(p.intensity) for p in found) for found in of.values()) if of else 0
    depts = any(c.dept135 for c in carbons)
    for carbon in carbons:
        found = of.get(carbon.n)
        if not found or depts and not carbon.dept135 and max(abs(p.intensity) for p in found) < 0.25 * usual:
            continue
        best = max(found, key=lambda p: abs(p.intensity))
        if carbon.ppm > 100 and best.f2_position < 4 or carbon.ppm < 50 and best.f2_position > 6:
            continue
        carbon.hsqc_sign = sign(best.intensity) if edited else ""
        # A CH2 can have two protons; anything else on the same carbon is a foot of the strongest peak.
        others = [p for p in found if sign(p.intensity) == sign(best.intensity) and abs(p.intensity) > 0.3 * abs(best.intensity)
                  and abs(p.f2_position - best.f2_position) > NEAR_PROTON]
        other = max(others, key=lambda p: abs(p.intensity), default=None) if carbon.hsqc_sign != "+" else None
        carbon.protons = sorted((round(p.f2_position, 2) for p in (best, other) if p), reverse=True)
    step = abs(float(spectrum.f1_ppm_scale[1] - spectrum.f1_ppm_scale[0]))
    close = [[a.n, b.n] for a, b in zip(carbons, carbons[1:]) if a.ppm - b.ppm < 2 * step and (a.protons or b.protons)]
    return extra, close


def owner_of(carbons: list[Carbon], ppm: float) -> tuple[int | None, bool]:
    """The carbon with the proton nearest to a shift, and whether two carbons are equally near."""
    near = sorted((min(abs(h - ppm) for h in c.protons), c.n) for c in carbons if c.protons)
    near = [x for x in near if x[0] <= NEAR_PROTON]
    if len(near) > 1 and near[1][0] - near[0][0] < 0.02:
        return None, True
    return (near[0][1], False) if near else (None, False)


def one_bond_doublets(carbons: list[Carbon], peaks: list, signals: list[dict]) -> None:
    """A proton without HSQC peak, such as an aldehyde outside its window: the HMBC shows it as a doublet at its own carbon."""
    strong = sorted((p for p in peaks if p.snr > 50), key=lambda p: -p.snr)
    for signal in signals:
        ppm = signal["ppm"]
        if signal["H"] < 0.5:  # an impurity, or noise that lies midway between two real signals
            continue
        if owner_of(carbons, ppm)[0] or owner_of(carbons, ppm)[1]:
            continue
        for p in strong:
            away = p.f2_position - ppm
            carbon = nearest(carbons, p.f1_position, 1.0)
            if 0.07 < away < 0.35 and carbon and not carbon.protons and any(
                    abs(q.f2_position - (ppm - away)) < 0.03 and abs(q.f1_position - p.f1_position) < 0.5 and q.snr > 0.4 * p.snr for q in strong):
                carbon.protons = [ppm]
                break


def one_bond_halves(carbons: list[Carbon], peaks: list, mhz: float) -> set[int]:
    """Peaks that are half of a one-bond doublet: at a carbon, J/2 beside its own proton, with the other half opposite.

    Such a half can lie exactly on another proton (two methyl groups 0.1 ppm apart) and then looks like a real correlation.
    """
    halves = set()
    for c in carbons:
        at = [p for p in peaks if abs(p.f1_position - c.ppm) <= LEAK[0]]
        for h in c.protons:
            for p in at:
                away = p.f2_position - h
                if ONE_BOND[0] <= 2 * abs(away) * mhz <= ONE_BOND[1] and any(
                        abs(q.f2_position - (h - away)) * mhz < 8 and 1 / 4 < q.snr / p.snr < 4 for q in at):
                    halves.add(id(p))
    return halves


def hmbc_links(carbons: list[Carbon], folder: Path, signals: list[dict]) -> tuple[list[dict], list[dict], int]:
    """HMBC peaks by proton, peaks at protons that no carbon has (OH, NH), and the number of peaks left out."""
    from app.modules.elucidation.reader import BrukerReader

    peaks = peaks_2d(BrukerReader.read_2d(folder), SNR)
    steps = np.diff(sorted({p.f1_position for p in peaks}))
    step = max(0.3, float(min((s for s in steps if s > 1e-3), default=0.3)))  # zero filling makes the grid finer than the resolution
    near = 1.0 if step <= 0.3 else 1.5 if step <= 0.5 else 2.5
    one_bond_doublets(carbons, peaks, signals)
    halves = one_bond_halves(carbons, peaks, float(parameter(folder, "SFO1") or 400))
    peaks = [p for p in peaks if id(p) not in halves]
    loose = [s["ppm"] for s in signals if owner_of(carbons, s["ppm"]) == (None, False)]
    columns: dict[int | float, list] = defaultdict(list)
    for p in peaks:
        owner, shared = owner_of(carbons, p.f2_position)
        if owner:
            columns[owner].append(p)
        elif not shared and (ppm := min(loose, key=lambda x: abs(x - p.f2_position), default=None)) and abs(ppm - p.f2_position) <= NEAR_PROTON:
            columns[ppm].append(p)
    by_number = {c.n: c for c in carbons}
    links, free, used = [], [], 0
    for key, column in columns.items():
        own = by_number.get(key) if isinstance(key, int) else None
        hits, noise = {}, []
        for p in column:
            close = sorted((c for c in carbons if abs(c.ppm - p.f1_position) <= near), key=lambda c: abs(c.ppm - p.f1_position))
            if not close:
                noise.append(p.snr)
            elif own and abs(own.ppm - p.f1_position) <= LEAK[0] and any(abs(h - p.f2_position) <= LEAK[1] for h in own.protons) and close[0] is own:
                continue
            else:
                # a carbon much nearer than the next one owns the peak
                first = abs(close[0].ppm - p.f1_position)
                to = tuple(sorted(c.n for c in close if abs(c.ppm - p.f1_position) <= first + 1.5 * step and c is not own))
                if to and len(to) <= MOST_CANDIDATES and p.snr > hits.get(to, 0):
                    hits[to] = p.snr
        floor = 2 * float(np.quantile(noise, 0.95)) if noise else 0
        top = max(hits.values(), default=0)
        good = sorted(((to, snr) for to, snr in hits.items() if snr >= max(floor, 0.02 * top)), key=lambda x: -x[1])[:STRONGEST]
        if not good:
            continue
        listed = [{"to": list(to), "height": round(100 * snr / top)} for to, snr in good]
        if own:
            links.append({"proton_on": own.n, "ppm": own.protons, "snr": round(top), "peaks": listed})
            used += len(listed)
        else:
            free.append({"ppm": key, "snr": round(top), "peaks": listed})
    return sorted(links, key=lambda x: x["proton_on"]), sorted(free, key=lambda x: -x["snr"])[:4], len(peaks) - used


def singlets(ppms: list[float], ppm: np.ndarray, data: np.ndarray, mhz: float) -> set[float]:
    """Those of the shifts whose signal is one narrow line. Such a proton mostly has no coupled proton on the next carbon: what the COSY shows
    for it is then a coupling over four or five bonds, which can be as strong there. Neighbours that couple with less than 4 Hz, such as
    H3 and H4 of a furan, are taken for singlets too, so the pairs that are left out must be named."""
    found = set()
    for at in ppms:
        near = np.abs(ppm - at) < 0.02
        if not near.any() or data[near].max() <= 0:
            continue
        centre = ppm[near][data[near].argmax()]
        around = np.abs(ppm - centre) * mhz < 12
        high = ppm[around & (data > 0.35 * data[near].max())]
        if (high.max() - high.min()) * mhz < NARROW:
            found.add(at)
    return found


def without_far_pairs(strength: dict[tuple[int, int], float], methyls: set[int]) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """The pairs that can be bonds, and those that cannot: two methyl groups, and the weakest side of each triangle.
    Three carbons that are all bonded to each other are a cyclopropane; far more often one coupling goes over four bonds."""
    kept = {pair for pair in strength if not methyls.issuperset(pair)}
    for pair in sorted(kept, key=lambda x: (strength[x], x)):
        a, b = pair
        near = lambda n: {m for x in kept if n in x for m in x} - {a, b}  # noqa: E731
        if near(a) & near(b):  # the weakest pairs come first, so the other two sides are stronger
            kept.discard(pair)
    return sorted(kept), sorted(set(strength) - kept)


def triangles(pairs: Iterable[Iterable[int]], methyls: set[int]) -> list[list[int]]:
    """Three carbons that all couple with each other. A pair of two methyl groups is no side, because it is never a bond."""
    sides = {tuple(sorted(p)) for p in pairs if not methyls.issuperset(p)}
    return sorted([a, b, c] for a, b in sides for c in {m for p in sides for m in p} if c > b and (a, c) in sides and (b, c) in sides)


def cosy_pairs(carbons: list[Carbon], folder: Path, proton: Path | None = None, methyls: set[int] = frozenset()) -> tuple[list[list[int]], list[list[int]], list[list[int]]]:
    """Pairs of carbons whose protons couple, those left out because a proton is a singlet in the 1H spectrum, and those
    left out because the carbons cannot all be bonded. Only peaks that fit one pair, on both sides of the diagonal."""
    from app.modules.elucidation.reader import BrukerReader

    peaks = peaks_2d(BrukerReader.read_2d(folder), SNR)
    top = max((p.intensity for p in peaks), default=0)
    peaks = [p for p in peaks if p.intensity > 0.005 * top]
    of = lambda ppm: owner_of(carbons, ppm)[0]  # noqa: E731
    seen: dict[tuple[int, int], float] = {}
    for p in peaks:
        if (a := of(p.f1_position)) and (b := of(p.f2_position)) and a != b:
            seen[a, b] = max(seen.get((a, b), 0), p.intensity)
    alone: set[int] = set()
    if proton:
        lines = BrukerReader.read_1d(proton)
        single = singlets([h for c in carbons for h in c.protons], np.asarray(lines.ppm_scale), np.asarray(lines.data, float), number(proton, "SFO1"))
        alone = {c.n for c in carbons if c.protons and single.issuperset(c.protons)}
    pairs = [list(pair) for pair in sorted(seen) if pair[0] < pair[1] and pair[::-1] in seen]
    kept, far = without_far_pairs({(a, b): min(seen[a, b], seen[b, a]) for a, b in pairs if not alone & {a, b}}, methyls)
    return [list(p) for p in kept], [p for p in pairs if alone & set(p)], [list(p) for p in far]


def proton_signals(folder: Path, hydrogens: int, solvent: list[tuple]) -> list[dict]:
    """Ranges of the 1H spectrum with their integrals, which add up to the hydrogens of the formula."""
    from app.modules.elucidation.reader import BrukerReader

    spectrum = BrukerReader.read_1d(folder)
    data, ppm = np.asarray(spectrum.data, float), np.asarray(spectrum.ppm_scale, float)
    data = data - np.median(data)
    noise = 1.4826 * np.median(np.abs(data))
    inside = (ppm > 0.3) & (ppm < 16)
    above = np.flatnonzero((data > max(10 * noise, 0.004 * data[inside].max())) & inside)
    if not len(above):
        return []
    step = abs(ppm[1] - ppm[0])
    parts = np.split(above, np.flatnonzero(np.diff(above) > 0.03 / step) + 1)
    wide = int(0.01 / step)
    found = []
    for part in parts:
        centre = float((ppm[part] * data[part]).sum() / data[part].sum())
        if not any(h and abs(centre - h) < 0.03 for _, _, h in solvent):
            found.append((centre, float(data[max(0, part[0] - wide):part[-1] + wide].sum())))
    total = sum(area for _, area in found)
    return [{"ppm": round(c, 2), "H": round(a / total * hydrogens, 1)} for c, a in found if a / total * hydrogens >= 0.15]


def without_carbons(found: dict[str, list[Path]], raw: list[str], formula: str, counts: dict[str, int]) -> dict:
    """What can still be said about a sample without a readable 13C spectrum: which spectra it has, and its protons."""
    why = "The 13C spectrum of this sample could not be processed." if "13c" in raw else "This sample has no 13C spectrum."
    answer = {
        "problem": f"{why} The carbons are missing, so solve_structure cannot be used with these spectra.",
        "next": "The person can upload the sample again with 13C, HSQC and HMBC, processed in TopSpin if they are there already, or give the 13C shifts with their types and the HMBC correlations in the chat.",
        "formula": formula, "rings_plus_double_bonds": unsaturation(counts), "processed": sorted(found), "not_processed": raw}
    if "1h" in found:
        name = parameter(found["1h"][0], "SOLVENT")
        answer |= {"solvent": name, "proton_signals": proton_signals(found["1h"][0], counts.get("H", 0), solvent_of(name))}
    return answer


def read(root: Path, formula: str) -> dict:
    """Everything a solver needs to know about a sample, in a few kilobytes."""
    counts = formula_of(formula)
    warnings.filterwarnings("ignore", message="Error reading the pulse program")
    found = experiments(root)
    if "13c" not in found:
        return without_carbons(found, sorted(set(experiments(root, processed=False)) - set(found)), formula, counts)
    solvent_name = parameter(found["13c"][0], "SOLVENT")
    solvent = solvent_of(solvent_name)
    best = max((lines_of(f) for f in found["13c"]), key=lambda peaks: max((p.snr for p in peaks), default=0))
    lines, removed = carbon_lines(best, solvent)
    top = max((p.intensity for p in lines), default=1)
    carbons = [Carbon(n, round(p.position, 2), round(100 * p.intensity / top), round(p.snr)) for n, p in enumerate(lines, 1)]
    notes: list[str] = []
    if raw := sorted(set(experiments(root, processed=False)) - set(found)):
        notes.append(f"measured, but could not be processed, so they are not used: {', '.join(raw)}")
    if here := sorted(k for k, folders in found.items() if made_here(folders)):
        notes.append(f"processed by this server from the raw data: {', '.join(here)}")
    if solvent_name and not solvent:
        notes.append(f"the lines of the solvent {solvent_name} are not known here and may be among the carbons")
    seen = set(found)
    for kind in ("dept135", "dept90", "apt"):
        if kind in found and (extra := add_dept(carbons, found[kind][0], kind, solvent)) and kind != "apt":
            notes.append(f"lines in the {kind.upper()} without a 13C line: {extra[:6]}")
    if "hsqc" in found:
        extra, close = add_hsqc(carbons, found["hsqc"][0], solvent)
        if extra:
            notes.append(f"HSQC peaks (13C, 1H) without a 13C line: {extra[:6]}")
        if close:
            notes.append(f"the HSQC cannot tell these neighbouring carbons apart, so their protons may be exchanged or shared: {close}")
    signals = proton_signals(found["1h"][0], counts.get("H", 0), solvent) if "1h" in found else []
    links, free, left_out = hmbc_links(carbons, found["hmbc"][0], signals) if "hmbc" in found else ([], [], 0)
    methyls = {c.n for c in carbons if c.hydrogens(set(found)) == "CH3"}
    pairs, doubtful, far = cosy_pairs(carbons, found["cosy"][0], found.get("1h", [None])[0], methyls) if "cosy" in found else ([], [], [])
    if doubtful:
        notes.append(f"COSY pairs left out, because a proton of each is a singlet, so the coupling is probably over four or five bonds: {doubtful[:10]}")
    if far:
        threes = triangles([*pairs, *far], methyls)
        notes.append(f"COSY pairs left out, because they would bond two methyl groups or close a three-membered ring: {far[:10]}"
                     + (f". Of the three pairs among each of these carbons the weakest was left out: {threes[:5]}. The false one can also be another of the three: if the best structure fits badly, "
                        "put this one back and leave out another. In a cyclopropane all three are real." if threes else ""))
    want = counts.get("C", 0)
    if len(carbons) < want:
        notes.append(f"{want} carbons in the formula, {len(carbons)} lines: look for equivalent carbons (tall lines) or missing ones")
    elif len(carbons) > want:
        notes.append(f"{want} carbons in the formula, {len(carbons)} lines: some lines are impurities or noise")
    return {
        "formula": formula, "rings_plus_double_bonds": unsaturation(counts), "solvent": solvent_name,
        "experiments": {k: len(v) for k, v in found.items()},
        "carbons": [{k: v for k, v in {
            "n": c.n, "ppm": c.ppm, "height": c.height, "type": c.hydrogens(seen), "protons": c.protons, "apt": c.apt}.items() if v not in ("", [])}
            for c in carbons],
        "removed_13C_lines": removed,
        "proton_signals": signals,
        "hmbc": links, "hmbc_of_other_protons": free, "hmbc_peaks_left_out": left_out,
        "cosy": pairs,
        "notes": notes,
    }
