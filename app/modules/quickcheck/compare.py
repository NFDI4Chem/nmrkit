"""Compare measured with predicted shifts, and say what follows.

The limits were set with a control: the same spectra compared with structures of other compounds of
about the same size. docs/src/modules/quickcheck.md has the numbers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from statistics import mean, median
from typing import NamedTuple

from app.modules.quickcheck.peaks import DEUTERIUM_SPLIT, IMPURITIES, recognise_solvent, solvent_lines, solvent_ranges
from app.modules.quickcheck.review import is_dept

FITS, LOOK, MISMATCH, UNCLEAR = "fits", "look at it", "does not fit", "cannot tell"


class Limits(NamedTuple):
    """In ppm, by nucleus."""
    good: dict[str, float]  # a good match
    accepted: dict[str, float]  # still acceptable
    mean: dict[str, float]  # mean deviation of a structure that fits


NMRSHIFTDB2 = Limits({"13C": 3.0, "1H": 0.3}, {"13C": 6.0, "1H": 0.6}, {"13C": 2.5, "1H": 0.25})  # as nmr-cli's validate-assignments
OWN = Limits({"13C": 2.0, "1H": 0.2}, {"13C": 4.0, "1H": 0.4}, {"13C": 2.0, "1H": 0.2})  # for our own prediction, which is closer
# What a structure must reach to fit
FOUND, EXPLAINED = 0.7, 0.85
HALF = 0.5
MISSING_TO_REJECT = 2  # signals; a single one that is off, in a very small compound, is worth a look but proves nothing
ENOUGH_PEAKS = 0.3  # peaks per predicted signal, below which a spectrum says too little
RELIABLE_SPHERES = 4  # predictions from fewer spheres are rough
SAME_PEAK = {"13C": 0.3, "1H": 0.02}
REFERENCE = {"13C": 0.3, "1H": 0.1}  # around 0 ppm: TMS or a similar standard
SHIFTED_SCALE = 0.3  # ppm by which a 13C scale must be off to be corrected


@dataclass
class Signal:
    """One group of equivalent atoms."""
    atoms: list[int]  # numbers in the structure, from 1; for 1H the atoms that carry the hydrogens
    predicted: float
    low: float
    high: float
    spheres: int
    hydrogens: int = 0
    observed: float | None = None
    status: str = "not found"
    hose: str = ""  # the code behind the prediction
    table: float | None = None  # what the lookup table and CSP5 say, if `predicted` joins both
    csp5: float | None = None


class Measured(NamedTuple):
    peaks: list[float]
    solvent: str = ""
    frequency: float | None = None
    added: float | None = None  # ppm that the review adds to the shifts, already done; None if it does not know the spectrum
    evidence: str = ""
    marked: tuple[float, ...] = ()  # peaks known to come from the solvent, water or the reference


@dataclass
class Comparison:
    verdict: str
    reason: str
    signals: list[Signal] = field(default_factory=list)
    unexplained: list[float] = field(default_factory=list)
    solvent_peaks: list[float] = field(default_factory=list)
    peaks: list[float] = field(default_factory=list)
    mean_deviation: float | None = None
    offset: float | None = None  # median of measured minus predicted
    moved: float = 0.0  # ppm added to the measured shifts, to bring them onto the TMS scale
    moved_because: str = ""
    impurities: list[float] = field(default_factory=list)
    found: float = 0.0  # share of the predicted signals that were found
    explained: float = 0.0  # share of the measured peaks that the structure explains


def predicted_signals(structure, prediction: dict[int, dict], nucleus: str) -> list[Signal]:
    """Predictions for equivalent atoms are joined. Hydrogens on O, N and S are left out, as they can be anywhere."""
    groups: dict[int, list[tuple[int, dict]]] = {}
    for atom, p in prediction.items():
        carrier = atom if nucleus == "13C" else structure.parents.get(atom)
        if carrier is None or structure.mol.GetAtomWithIdx(carrier).GetAtomicNum() != 6:
            continue
        groups.setdefault(structure.groups[carrier], []).append((carrier, p))
    signals = []
    for members in groups.values():
        atoms = sorted({a for a, _ in members})

        def joined(source: str) -> float | None:
            values = [p[source] for _, p in members if p.get(source) is not None]
            return round(mean(values), 2) if values else None

        signals.append(Signal([a + 1 for a in atoms], round(mean(p["shift"] for _, p in members), 2),
                              min(p["low"] for _, p in members), max(p["high"] for _, p in members),
                              min(p["spheres"] for _, p in members),
                              structure.mol.GetAtomWithIdx(atoms[0]).GetTotalNumHs(), hose=members[0][1].get("hose", ""),
                              table=joined("table"), csp5=joined("csp5")))
    return sorted(signals, key=lambda s: -s.predicted)


def room(spheres: int) -> float:
    """Rough predictions get more room."""
    return 1 if spheres >= RELIABLE_SPHERES else 1.5 if spheres == 3 else 2


def distance(signal: Signal, peak: float, nucleus: str, limits: Limits = NMRSHIFTDB2) -> float:
    """How far off a peak is, in units of the accepted tolerance."""
    return abs(peak - signal.predicted) / (limits.accepted[nucleus] * room(signal.spheres))


def match(signals: list[Signal], peaks: list[float], nucleus: str, limits: Limits = NMRSHIFTDB2) -> None:
    """Give each signal a peak, both in order of shift, so that as many as possible fit as well as possible."""
    signals = sorted(signals, key=lambda s: s.predicted)
    peaks = sorted(peaks)
    # best[i][j]: lowest cost for the first i signals and j peaks; a signal without a peak costs 1
    best = [[float(i)] * (len(peaks) + 1) for i in range(len(signals) + 1)]
    for i, signal in enumerate(signals, 1):
        for j, peak in enumerate(peaks, 1):
            d = distance(signal, peak, nucleus, limits)
            best[i][j] = min(best[i - 1][j] + 1, best[i][j - 1], best[i - 1][j - 1] + (d * d if d <= 1 else 2))
    i, j = len(signals), len(peaks)
    while i and j:
        if best[i][j] == best[i][j - 1]:
            j -= 1
        elif best[i][j] == best[i - 1][j] + 1:
            i -= 1
        else:
            i, j = i - 1, j - 1
            signals[i].observed = peaks[j]
    for signal in signals:
        if signal.observed is None and peaks:  # two signals can lie on top of each other
            near = min(peaks, key=lambda p: abs(p - signal.predicted))
            if distance(signal, near, nucleus, limits) <= 0.5:
                signal.observed = near
        if signal.observed is not None:
            signal.status = "good" if distance(signal, signal.observed, nucleus, limits) <= 0.5 else "far"


def merge_peaks(spectra: list[dict], nucleus: str) -> Measured:
    """The peaks of the richest spectrum. For 13C, DEPT spectra add what the plain spectrum does not show."""
    def own(s: dict) -> int:
        ranges = solvent_ranges(s["solvent"])[1][nucleus]
        return sum(not any(a <= p <= b for a, b in ranges) for p in s["peaks"])

    spectra = [s for s in spectra if s["nucleus"] == nucleus]
    plain = [s for s in spectra if not is_dept(s)] or spectra
    if not plain:
        return Measured([])
    main = max(plain, key=own)
    peaks, marked = list(main["peaks"]), set(main.get("marked", ()))
    for other in spectra:
        same_state = ("added" in other) == ("added" in main)  # either both scales are corrected already, or neither
        if is_dept(other) and other is not main and same_state and solvent_ranges(other["solvent"])[0] == solvent_ranges(main["solvent"])[0]:
            peaks += [p for p in other["peaks"] if all(abs(p - q) > SAME_PEAK[nucleus] for q in peaks)]
            marked.update(other.get("marked", ()))
    solvent = recognise_solvent(main["solvent"], peaks, main["frequency"]) if nucleus == "13C" else main["solvent"]
    return Measured(sorted(peaks, reverse=True), solvent, main["frequency"], main.get("added"), main.get("evidence", ""),
                    tuple(sorted(marked)))


def set_scale(peaks: list[float], solvent: str, frequency: float | None, correct: bool = True) -> tuple[list[float], list[float], float]:
    """Own peaks, solvent peaks and the shift that was added to the 13C scale so that the solvent is where it belongs."""
    label, ranges = solvent_ranges(solvent)
    lines = solvent_lines(label, peaks, frequency)
    second = []
    for other in set(DEUTERIUM_SPLIT) - {label}:  # a mixture of solvents
        row = solvent_lines(other, peaks, frequency)
        if len(row) >= 4:  # shorter rows can be chance
            second += [p for p in peaks if row[0] <= p <= row[-1]]
    moved = round(DEUTERIUM_SPLIT[label][0] - median(lines), 2) if lines else 0.0
    if not correct or abs(moved) < SHIFTED_SCALE:
        moved = 0.0
    peaks = [round(p + moved, 3) for p in peaks]
    lines = [round(p + moved, 3) for p in lines + second]
    hidden = [p for p in peaks if p in lines or any(a <= p <= b for a, b in ranges["13C"])]
    return [p for p in peaks if p not in hidden], hidden, moved


def compare(signals: list[Signal], others: list[Signal], measured: Measured, nucleus: str, exchangeable: int = 0,
            missed: bool = False, limits: Limits = NMRSHIFTDB2) -> Comparison:
    """`others` are the signals of further compounds in the same sample; they may explain peaks too.

    `exchangeable` is the number of hydrogens on O, N and S. They may cause as many peaks, anywhere.
    `missed` tells that the review saw many more signals in the spectrum than were picked.
    """
    label, by_nucleus = solvent_ranges(measured.solvent)
    ranges = by_nucleus[nucleus]
    peaks = [p for p in measured.peaks if abs(p) > REFERENCE[nucleus]]
    moved, because = measured.added or 0.0, measured.evidence
    if nucleus == "13C":
        own, hidden, corrected = set_scale(peaks, measured.solvent, measured.frequency, measured.added is None)
        if corrected:
            moved, because = corrected, f"{label} was not where it belongs"
    else:
        hidden = [p for p in peaks if any(a <= p <= b for a, b in ranges)]
        own = [p for p in peaks if p not in hidden]
    hidden += [p for p in own if p in measured.marked]
    own = [p for p in own if p not in measured.marked]
    match(signals, own, nucleus, limits)
    for s in signals:
        if s.observed is None and any(distance(s, p, nucleus, limits) <= 0.5 for p in hidden):
            s.status = "under solvent"
    used = {s.observed for s in signals}
    unexplained = [p for p in own if p not in used and all(distance(s, p, nucleus, limits) > 0.5 for s in [*signals, *others])]
    impurities = [p for p in unexplained if nucleus == "1H" and any(abs(p - q) <= 0.03 for q in IMPURITIES.get(label, ()))]
    unexplained = [p for p in unexplained if p not in impurities]
    free = max(0, len(unexplained) - exchangeable)
    result = Comparison(UNCLEAR, "", signals, unexplained, hidden, own, moved=moved, moved_because=because, impurities=impurities)
    visible = [s for s in signals if s.status != "under solvent"]
    matched = [s for s in signals if s.observed is not None]
    result.found = len(matched) / len(visible) if visible else 0.0
    result.explained = 1 - free / len(own) if own else 0.0
    if matched:
        result.mean_deviation = round(mean(abs(s.observed - s.predicted) for s in matched), 2)
    sure = [s.observed - s.predicted for s in matched if s.spheres >= RELIABLE_SPHERES]
    if len(sure) >= 4:
        result.offset = round(median(sure), 2)
    result.verdict, result.reason = judge(result, len(visible), len(matched), limits.mean[nucleus])
    if missed and result.verdict != FITS and len(own) < HALF * len(visible):
        result.verdict, result.reason = UNCLEAR, f"too few peaks to judge: the spectrum shows more signals than were picked. {result.reason}"
    return result


def judge(r: Comparison, expected: int, matched: int, mean_deviation: float) -> tuple[str, str]:
    counts = f"{matched} of {expected} expected signals found, {len(r.unexplained)} of {len(r.peaks)} peaks unexplained"
    if not expected:
        return UNCLEAR, "nothing to compare: no shifts could be predicted"
    if not r.peaks:
        return UNCLEAR, "no peaks found apart from the solvent"
    if r.explained >= EXPLAINED and r.found >= FOUND and r.mean_deviation <= mean_deviation:
        return FITS, counts
    if len(r.peaks) < ENOUGH_PEAKS * expected:
        return UNCLEAR, f"too few peaks: {counts}"
    if expected - matched >= MISSING_TO_REJECT and (r.found < FOUND and r.explained < FOUND or r.found < HALF and r.explained < EXPLAINED):
        return MISMATCH, counts
    if r.found < HALF and expected - matched >= MISSING_TO_REJECT:
        return UNCLEAR, f"many signals missing, probably a weak spectrum: {counts}"
    if r.found >= FOUND and r.explained >= EXPLAINED:
        return LOOK, f"{counts}, but on average {r.mean_deviation} ppm away"
    return LOOK, counts


def judge_sample(carbon: Comparison | None, proton: Comparison | None) -> str:
    """13C decides, because 1H shifts of different structures are often alike. 1H decides where 13C says nothing."""
    verdicts = [c.verdict if c else UNCLEAR for c in (carbon, proton)]
    if verdicts[0] == UNCLEAR:
        return verdicts[1]
    if verdicts[0] == FITS and verdicts[1] == MISMATCH:
        return LOOK
    if verdicts[0] == MISMATCH and verdicts[1] == FITS:
        return LOOK
    return verdicts[0]


def judge_compound(samples: list[str]) -> str:
    """A structure that fits one sample stands, unless another contradicts it. Samples that say nothing do not count."""
    known = set(samples) - {UNCLEAR}
    if not known:
        return UNCLEAR
    if MISMATCH in known:
        return MISMATCH if known == {MISMATCH} else LOOK
    return FITS if FITS in known else LOOK
