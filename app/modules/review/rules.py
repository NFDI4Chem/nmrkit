"""The rules: what an experienced spectroscopist expects, why it matters, and how to put it right.

A rule only points at something. Whether a sample is changed is decided by whoever owns that part of the dataset.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from app.modules.review.solvents import OD_LINE, SOLVENTS, lock_shift, standard_name

ERROR, WARNING, NOTE = "error", "warning", "note"


@dataclass(frozen=True)
class Rule:
    level: str
    title: str
    why: str
    fix: str


RULES = {
    "wrong-lock": Rule(
        ERROR, "Locked on another solvent than the one chosen",
        "The spectrometer sets 0 ppm from the solvent the user picks. If another one is in the tube, every shift is off by the "
        "difference of the two lock signals, about 5 ppm between CDCl3 and DMSO, in 1H and 13C alike.",
        "Correct the solvent and move the scale of all spectra of the sample onto the solvent's 13C signal, as done for the first source."),
    "wrong-solvent": Rule(
        ERROR, "Another solvent than the label says",
        "Shifts depend on the solvent, and the solvent's own signals are taken for signals of the compound.",
        "Correct the solvent. The scale is right."),
    "solvent-absent": Rule(
        WARNING, "The solvent of the label does not show in the 13C spectrum",
        "A deuterated organic solvent always shows in 13C. Without it, the sample was probably in D2O and the label is a leftover.",
        "Look the solvent up at the source; do not use the label."),
    "not-calibrated": Rule(
        WARNING, "Scale never calibrated",
        "The software's default scale is off by a fixed amount for each solvent. A spectroscopist calibrates on the solvent or TMS first.",
        "Move the 13C scale onto the solvent signal. For solvents without a visible signal use the 1H scale and the IUPAC ratio."),
    "scale-off": Rule(
        ERROR, "13C scale calibrated to a wrong value",
        "The solvent signal is not where it belongs. Often TopSpin's automatic referencing took another signal near 0 ppm for TMS: "
        "with silicone grease (1.19 ppm) CDCl3 then reads 76.0.",
        "Calibrate on the solvent signal, after a look at the spectrum."),
    "dss-scale": Rule(
        NOTE, "13C on the DSS scale",
        "Biochemists put 0 ppm of 13C on DSS, chemists on TMS. The same carbon reads about 2.7 ppm higher on the DSS scale.",
        "Keep the data, record the reference, and convert to one scale wherever shifts of several sources are compared."),
    "two-scales": Rule(
        WARNING, "1H and 13C are not on the same scale",
        "Both nuclei share one magnetic field, so the zero of 13C follows from that of 1H (IUPAC, ratio 0.25145020). Here it does not.",
        "Calibrate both nuclei on the same reference."),
    "several-solvents": Rule(
        WARNING, "One sample, several solvents",
        "One tube holds one solution. Spectra in different solvents belong to different samples, and their shifts must not be mixed.",
        "Correct labels that are only leftovers; otherwise split the sample by solvent."),
    "wrong-nucleus-frequency": Rule(
        ERROR, "Reference frequency belongs to another nucleus",
        "The ppm scale is then meaningless.", "Take the reference frequency from the acquisition parameters."),
    "nucleus-name": Rule(
        WARNING, "Nucleus missing or not named as usual",
        "Programs that look for 1H or 13C skip the spectrum.", "Work the nucleus out from the frequency and write it as 1H, 13C and so on."),
    "temperature": Rule(
        NOTE, "Impossible temperature",
        "No solution is measured there: the temperature unit was off or the value was never set.", "Treat the temperature as unknown."),
    "mirrored-signal": Rule(
        ERROR, "Raw signal is the mirror image of the finished spectrum",
        "Varian data converted to Bruker files can turn the other way round. Processed again, all shifts are wrong.",
        "Take the complex conjugate of the raw signal before the Fourier transform."),
    "empty-signal": Rule(
        ERROR, "Signal file without a signal", "There is nothing to process.", "Leave the spectrum out."),
    "no-signal": Rule(
        WARNING, "Nothing above the noise",
        "Peaks picked from such a spectrum are noise, and missing peaks mean nothing.", "Leave it out of peak lists and training."),
    "phase": Rule(
        WARNING, "Large negative signals in a spectrum that should have none",
        "The phase is wrong, or it is an edited experiment under a plain name. Integrals and picked peaks are not reliable.",
        "Phase it again; if CH and CH2 have opposite signs, name it as an edited experiment."),
    "first-point-spike": Rule(
        NOTE, "First point of the raw signal is a spike",
        "Processing the raw signal as it is lifts the whole baseline. The spectra processed at the instrument are fine.",
        "Use the processed spectrum, or replace the first point (backward linear prediction) before the Fourier transform."),
    "narrow-window": Rule(
        WARNING, "13C window too narrow for the compound",
        "A carbonyl carbon lies outside the measured range. It is missing, or folded back to a wrong place.",
        "Mark the spectrum as incomplete, so that a missing carbon is not held against the structure."),
    "second-axis": Rule(
        ERROR, "2D spectrum with a displaced second axis",
        "The diagonal of a 1H,1H spectrum must join equal shifts. All its cross peaks are assigned to wrong protons.",
        "Process again with the right quadrature method (States-TPPI and TPPI need the half-width shift)."),
    "2d-offset": Rule(
        WARNING, "2D axis does not agree with the 1D spectrum",
        "The same proton or carbon must have the same shift in both.", "Calibrate the 2D spectrum on the 1D spectrum of the same sample."),
    "missed-peaks": Rule(
        WARNING, "Stored 13C peaks miss most of the carbons",
        "The spectrum shows the signals, but fewer than half of the expected carbons are in the stored peak list. The automatic "
        "threshold follows the strongest line, often the solvent.",
        "Pick again with a threshold set by the noise, after taking the solvent out."),
    "2d-noise": Rule(
        WARNING, "Far more HSQC peaks than the compound has CH groups",
        "Most of these stored peaks are noise or ridges, not correlations.", "Raise the threshold, drop t1 ridges, and accept only peaks that meet a 1H and a 13C signal."),
    "integral-scale": Rule(
        NOTE, "1H integrals not scaled to the number of hydrogens",
        "Integrals are read as numbers of hydrogens. Here they add up to 100 whatever the compound.",
        "Leave out solvent, water and reference signals, then scale to the hydrogens of the formula."),
    "same-signal-two-compounds": Rule(
        ERROR, "One measurement under two compounds",
        "The raw signals are identical to the last bit, so at least one of the compounds has a wrong spectrum.",
        "Compare with both structures; withhold the sample that does not fit, and tell the source."),
    "same-signal-two-samples": Rule(
        NOTE, "One measurement counted as two samples",
        "It is no second, independent measurement, and must not be on both sides of a training split.",
        "Keep one for training and statistics, link the other to it."),
    "element": Rule(
        ERROR, "Spectrum of an element the compound does not have",
        "The structure, the label or the sample is wrong, or a counter-ion or reference was left out.", "Check structure and sample; add the missing part."),
    "stray-fragment": Rule(
        ERROR, "Loose pieces in the structure",
        "A methyl label that is not bonded reads as methane. Formula, hydrogen count and InChIKey are wrong, and the compound counts as a new one.",
        "Correct the structure from the name or the source, then rebuild the compound table."),
    "open-valence": Rule(
        ERROR, "Atoms with open valences in the structure",
        "An oxygen drawn without its hydrogen or bond makes the structure a radical, and predictions for it are wrong.",
        "Correct the structure. Leave it if the compound is a stable radical."),
    "formula": Rule(
        ERROR, "Formula and structure disagree", "One of them belongs to another compound.", "Check against the source."),
    "placeholder": Rule(
        ERROR, "Placeholder instead of a compound",
        "The same structure is listed beside unrelated compounds and never by itself, so nobody measured it.",
        "Take it out of the samples and the compound table."),
}

GAMMA = {"1H": 1.0, "13C": 0.25145020, "15N": 0.10132912, "19F": 0.94094011, "31P": 0.40480742, "29Si": 0.19867187, "11B": 0.32083974, "2H": 0.15350609}
ELEMENT = {"19F": "F", "31P": "P", "29Si": "Si", "11B": "B"}
PLAIN = ("zg", "udeft", "s2pul", "s1pul", "carbon", "single_pulse", "single pulse")  # pulse programs in which every carbon, and so the solvent, shows upright
SHOWS_SOLVENT = (*PLAIN, "jmod", "apt", "deptq")
COMMON = ("CDCl3", "DMSO-d6", "CD3OD", "acetone-d6", "CD2Cl2")  # solvents people have set by default
VISIBLE = 12  # solvent line over noise
CALIBRATED = 0.6  # ppm; 13C of the same solvent differs by up to 0.5 between good laboratories
CLOSE = 0.35
DSS = -2.66  # ppm between the 13C zeros of TMS and DSS


@dataclass
class Finding:
    id: str
    rule: str
    detail: str
    experiment: str = ""
    value: float | None = None


def recognised(fact: dict) -> tuple[str, float] | None:
    """The solvent a 13C spectrum shows, and by how many ppm it is out of place."""
    label = standard_name(fact.get("solvent"))
    named = lock_shift(label)
    options = []
    for name, (ppm, height) in ((fact.get("signal") or {}).get("solvents") or {}).items():
        if height < VISIBLE:
            continue
        s = SOLVENTS[name]
        off = ppm - s.carbon
        moved = named - s.lock if named is not None else 0.0
        reasons = min(abs(off), abs(off - s.default), abs(off - s.default - moved), abs(off - s.default + DSS), abs(off + DSS))
        # three carbons may stand like the lines of a solvent by chance, so a visible labelled solvent is hard to overrule
        likely = height * (1.0 if reasons < CALIBRATED else 0.12) * (10.0 if name == label else 1.0)
        options.append((likely, reasons, name, off))
    if not options:
        return None
    _, reasons, name, off = max(options)
    return (name, off) if name == label or reasons < CALIBRATED else None


def calibrated(fact: dict) -> bool:
    """Whether anybody moved the scale: the reference frequency is then no longer the spectrometer's own."""
    return bool(fact.get("SF")) and abs(fact["SF"] / fact["BF1"] - 1) > 1e-8


def chosen_lock(solvent: str, off: float, fact: dict) -> str:
    """The solvent the spectrometer was set to, if a wrong one explains where the scale lies. Needed where the label
    has been corrected since."""
    if abs(off) < 1.5 or calibrated(fact):
        return ""
    s = SOLVENTS[solvent]
    misses = {name: abs(off - s.default - (lock_shift(name) - s.lock)) for name in (*COMMON, *([OD_LINE] if solvent == "CD3OD" else []))
              if name != solvent}
    best = min(misses, key=misses.get)
    return best if misses[best] < CLOSE else ""


def carbon_scale(name: str, fact: dict) -> tuple[Finding | None, str]:
    """What the solvent signal of one 13C spectrum says, and the solvent to believe."""
    label = standard_name(fact.get("solvent"))
    if not fact.get("program", "").lower().startswith(SHOWS_SOLVENT):
        return None, label
    seen = recognised(fact)
    if seen is None:
        clear = (fact.get("signal") or {}).get("height", 0) > 60
        if label in SOLVENTS and clear and fact["program"].lower().startswith(PLAIN):
            return Finding("", "solvent-absent", f"labelled {fact['solvent']}, but no such signal in the 13C spectrum", name), ""
        return None, label
    solvent, off = seen
    s = SOLVENTS[solvent]
    where = f"{solvent} at {s.carbon + off:.2f} ppm instead of {s.carbon:.2f}"
    if label and solvent != label:
        moved = lock_shift(label) - s.lock
        if abs(moved) > 0.7 and abs(off) > CALIBRATED and abs(off - s.default - moved) < CLOSE:
            return Finding("", "wrong-lock", f"labelled {fact['solvent']}, but shows {where}", name, round(off, 2)), solvent
        return Finding("", "wrong-solvent", f"labelled {fact['solvent']}, but shows {where}", name, round(off, 2)), solvent
    if abs(off) > CALIBRATED:
        if abs(off - s.default) < CLOSE:
            return Finding("", "not-calibrated", where, name, round(off, 2)), solvent
        if min(abs(off + DSS), abs(off - s.default + DSS)) < CLOSE:
            return Finding("", "dss-scale", where, name, round(off, 2)), solvent
        if chosen := chosen_lock(solvent, off, fact):
            return Finding("", "wrong-lock", f"{where}, as if locked on {chosen}", name, round(off, 2)), solvent
        if not calibrated(fact):
            return Finding("", "not-calibrated", where, name, round(off, 2)), solvent
        return Finding("", "scale-off", where, name, round(off, 2)), solvent
    return None, solvent


def shared_scale(experiments: dict) -> Finding | None:
    """Whether 13C and 1H, measured on one instrument, have their zeros at the same field."""
    first = {}
    for name, f in experiments.items():
        if f.get("SF") and f.get("BF1") and not f.get("two_d") and f["nucleus"] in ("1H", "13C") and abs(f["SF"] / f["BF1"] - 1) < 2e-5:
            first.setdefault(f["nucleus"], (name, f))
    if len(first) < 2:
        return None
    (_, proton), (name, carbon) = first["1H"], first["13C"]
    ratio = GAMMA["13C"]
    fields = (carbon["BF1"] / proton["BF1"] / ratio - 1) * 1e6
    if min(abs(fields), abs(fields - DSS)) > 0.4:  # another instrument, so the fields may differ
        return None
    off = (carbon["SF"] / proton["SF"] / ratio - 1) * 1e6
    if abs(off - DSS) < CLOSE:
        return Finding("", "dss-scale", f"the zero of 13C is {off:.2f} ppm from the one that 1H gives", name, round(off, 2))
    if abs(off) > 1:
        return Finding("", "two-scales", f"the zero of 13C is {off:.2f} ppm from the one that 1H gives", name, round(off, 2))
    return None


def check_settings(name: str, f: dict) -> list[Finding]:
    found = []
    nucleus = f.get("nucleus") or ""
    if nucleus not in GAMMA and f.get("SFO1"):
        found.append(Finding("", "nucleus-name", f"nucleus given as '{nucleus}' at {f['SFO1']:.1f} MHz", name))
    if f.get("SF") and f.get("BF1") and abs(f["SF"] / f["BF1"] - 1) > 1e-3:
        found.append(Finding("", "wrong-nucleus-frequency", f"{nucleus} at {f['BF1']:.2f} MHz, but referenced to {f['SF']:.2f} MHz", name))
    if f.get("TE") is not None and not 150 <= f["TE"] <= 450:
        found.append(Finding("", "temperature", f"{f['TE']:.0f} K", name, f["TE"]))
    return found


def check_signal(name: str, f: dict) -> list[Finding]:
    found = []
    signal, processed = f.get("signal") or {}, f.get("processed") or {}
    program = f.get("program", "").lower()
    if signal.get("empty") or processed.get("empty"):
        found.append(Finding("", "empty-signal", "only zeros, or not readable", name))
    elif signal.get("height") is not None and signal["height"] < 7 and processed.get("height", 0) < 12:
        found.append(Finding("", "no-signal", f"highest point {signal['height']:.0f} times the median, {f.get('NS') or 0:.0f} scans", name, signal["height"]))
    if signal.get("mirrored"):
        found.append(Finding("", "mirrored-signal", "low and high shifts are exchanged", name))
    if program.startswith("zg") and f["nucleus"] in ("1H", "13C") and processed.get("height", 0) > 50 and processed["negative"] > 0.25:
        found.append(Finding("", "phase", f"{processed['negative']:.0%} of the area is below the baseline", name, processed["negative"]))
    if signal.get("spike", 0) > 20:
        found.append(Finding("", "first-point-spike", f"{signal['spike']:.0f} times the points after it", name, signal["spike"]))
    return found


def check_picked(picked: list[dict], structure, experiments: dict) -> list[Finding]:
    found = []
    expected = structure.carbons if structure and structure.mol else 0
    plain = [p for p in picked if p["nucleus"] == "13C" and p.get("signals") and p.get("program", "").lower().startswith(PLAIN)]
    seen = max(((f.get("signal") or {}).get("lines", 0) for f in experiments.values()
                if f["nucleus"] == "13C" and f.get("program", "").lower().startswith(PLAIN)), default=0)
    if plain and expected >= 5:
        best = max(plain, key=lambda p: p["signals"])
        if best["signals"] < expected / 2 and seen >= 0.7 * expected and seen > 1.5 * best["signals"]:
            found.append(Finding("", "missed-peaks", f"{best['signals']} peaks stored, {seen} lines in the spectrum, {expected} different carbons",
                                 best["name"], best["signals"]))
    for p in picked:
        name = p["name"]
        if "diagonal" in p:
            found.append(Finding("", "second-axis", f"the diagonal lies {p['diagonal']:+.2f} ppm away", name, p["diagonal"]))
        for axis in ("F2", "F1"):
            if axis in p and "diagonal" not in p:
                found.append(Finding("", "2d-offset", f"{p['type']}: {axis} has to move by {p[axis]:+.2f} ppm to meet the 1D spectrum", name, p[axis]))
        if structure and p["type"] == "hsqc" and p["zones"] > max(10, 3 * structure.protonated_carbons):
            found.append(Finding("", "2d-noise", f"{p['zones']} peaks for {structure.protonated_carbons} CH groups", name, p["zones"]))
        if structure and structure.hydrogens and "integral" in p and abs(p["integral"] - 100) < 0.5 and abs(structure.hydrogens - 100) > 1:
            found.append(Finding("", "integral-scale", f"integrals add up to {p['integral']:.0f}, the compound has {structure.hydrogens} H", name))
    return found


def check_sample(facts: dict, structure=None) -> list[Finding]:
    """All findings about one sample. `structure` only for samples of exactly one compound."""
    found, solvents = [], {}
    for name, f in facts["experiments"].items():
        found += check_settings(name, f) + check_signal(name, f)
        solvents[name] = standard_name(f.get("solvent"))
        if f["nucleus"] == "13C" and not f.get("two_d") and "signal" in f:
            finding, solvents[name] = carbon_scale(name, f)
            if finding:
                found.append(finding)
        if structure and structure.mol and ELEMENT.get(f["nucleus"]) and not structure.elements.get(ELEMENT[f["nucleus"]]):
            found.append(Finding("", "element", f"{f['nucleus']} spectrum, but no {ELEMENT[f['nucleus']]} in the structure", name))
        need = structure.lowest_window() if structure and structure.mol else None
        if need and f["nucleus"] == "13C" and not f.get("two_d") and f.get("SW_h") and f.get("SFO1") and f.get("BF1") \
                and f.get("program", "").lower().startswith("zg"):
            top = ((f["SFO1"] - f["BF1"]) * 1e6 + f["SW_h"] / 2) / f["BF1"]
            if top < need[1]:
                found.append(Finding("", "narrow-window", f"ends at {top:.0f} ppm, but the compound has a {need[0]} carbon", name, round(top)))
    scale = shared_scale(facts["experiments"])
    if scale and not any(recognised(f) for f in facts["experiments"].values()):  # the solvent signal is the better judge
        found.append(scale)
    relabelled = {x.experiment: solvents[x.experiment] for x in found if x.rule in ("wrong-lock", "wrong-solvent")}
    if len(set(relabelled.values())) == 1:  # the other spectra of the tube carry the same wrong label
        wrong = {standard_name(facts["experiments"][n].get("solvent")) for n in relabelled}
        solvents = {n: next(iter(relabelled.values())) if s in wrong else s for n, s in solvents.items()}
    named = sorted({s for s in solvents.values() if s})
    if len(named) > 1:
        found.append(Finding("", "several-solvents", ", ".join(named)))
    found += check_picked(facts.get("picked") or [], structure, facts["experiments"])
    for x in found:
        x.id = facts["id"]
    return found


def shared_signals(samples: list[dict], compounds: dict[str, set[str]]) -> list[Finding]:
    """Raw signals that more than one sample has. `compounds` gives the constitutions in each sample; stereochemistry
    does not count, because sources often leave it out."""
    where: dict[str, list[tuple[str, str]]] = {}
    for facts in samples:
        for name, f in facts["experiments"].items():
            if f.get("checksum") and not (f.get("signal") or {}).get("empty"):
                where.setdefault(f["checksum"], []).append((facts["id"], name))
    pairs: dict[tuple[str, tuple[str, ...]], list[str]] = {}
    for places in where.values():
        ids = {sid for sid, _ in places}
        for sid, name in places if len(ids) > 1 else []:
            pairs.setdefault((sid, tuple(sorted(ids - {sid}))), []).append(name)
    found = []
    for (sid, others), names in pairs.items():
        known = [o for o in others if compounds.get(sid) and compounds.get(o) and not compounds[sid] & compounds[o]]
        rule = "same-signal-two-compounds" if known else "same-signal-two-samples"
        found.append(Finding(sid, rule, f"{len(names)} raw signals are also in {' '.join(known or others)}", ";".join(names), len(names)))
    return found


def placeholders(links: list[dict]) -> dict[str, list[str]]:
    """Compounds that at least five samples list, never alone and each time beside something else: {compound id: samples}.

    Natural products that come from the same extracts are together again and again; a placeholder has no such company.
    """
    in_sample: dict[str, set[str]] = {}
    for x in links:
        if x["compound_id"]:
            in_sample.setdefault(x["sample_id"], set()).add(x["compound_id"])
    samples_of: dict[str, list[str]] = {}
    for sid, together in in_sample.items():
        for cid in together:
            samples_of.setdefault(cid, []).append(sid)
    found = {}
    for cid, ids in samples_of.items():
        company = Counter(c for sid in ids for c in in_sample[sid] - {cid})
        if len(ids) >= 5 and all(len(in_sample[sid]) > 1 for sid in ids) and max(company.values()) <= len(ids) / 3:
            found[cid] = sorted(ids)
    return found
