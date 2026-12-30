"""What DEPT and HSQC spectra say about a 13C peak: how many hydrogens the carbon has, and where they are.

The CH2 carbons of a DEPT-135 point down, but not every file shows the sign: of some only the positive peaks were read,
of others the size. Those without a negative peak say little about CH2. No observation is certain: peaks are missed, and a DEPT-90 often shows CH3 and CH2 as well. So each
one counts by how often it was seen for carbons with 0, 1, 2 and 3 hydrogens in 1,200 samples whose authors assigned
the spectra. APT spectra are not used, there were too few to learn from.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

SEEN = {
    "DEPT-135": {"absent": (0.92, 0.04, 0.50, 0.04), "weak": (0.04, 0.02, 0.30, 0.05), "positive": (0.04, 0.94, 0.20, 0.91)},
    "signed DEPT-135": {"absent": (0.94, 0.03, 0.03, 0.03), "weak": (0.03, 0.01, 0.02, 0.02), "positive": (0.02, 0.93, 0.05, 0.92),
                        "negative": (0.01, 0.03, 0.90, 0.03)},
    "DEPT-90": {"absent": (0.93, 0.03, 0.33, 0.52), "weak": (0.05, 0.04, 0.27, 0.28), "positive": (0.02, 0.93, 0.40, 0.20)},
    "edited HSQC": {"absent": (0.95, 0.12, 0.03, 0.04), "negative": (0.01, 0.02, 0.91, 0.04), "positive": (0.04, 0.86, 0.06, 0.92)},
    "HSQC": {"absent": (0.95, 0.08, 0.05, 0.05), "present": (0.05, 0.92, 0.95, 0.95)},
}
SAME_DEPT, SAME_HSQC = 0.3, 0.6  # ppm in 13C; an HSQC has fewer points
NEARER = 0.15  # ppm by which another 13C peak may be closer to an HSQC peak
WEAK = 0.15  # of the strongest DEPT peak
ONE_BOND = {"hsqc", "hmqc"}
FEWEST = 2  # peaks; spectra with fewer say nothing


@dataclass
class Evidence:
    """-log of the probability of what was seen, for 0 to 3 hydrogens, less that of the best number."""
    against: list[float] = field(default_factory=lambda: [0.0] * 4)
    hydrogens: list[float] = field(default_factory=list)  # 1H shifts that the HSQC shows for the carbon


def dept_kind(spectrum: dict) -> str | None:
    program = (spectrum["experiment"] + spectrum["pulse_sequence"]).lower()
    if "dept" not in program or "deptq" in program or len(spectrum["peaks"]) < FEWEST:
        return None
    if "135" in program:
        return "signed DEPT-135" if any((h or 0) < 0 for h in spectrum.get("intensities") or []) else "DEPT-135"
    return "DEPT-90" if "90" in program else None


def in_dept(spectrum: dict, peak: float) -> str:
    heights = [h or 0.0 for h in spectrum.get("intensities") or [1.0] * len(spectrum["peaks"])]
    near = [h for p, h in zip(spectrum["peaks"], heights) if abs(p - peak) <= SAME_DEPT]
    if not near:
        return "absent"
    height = max(near, key=abs)
    if abs(height) < WEAK * max(map(abs, heights)):
        return "weak"
    return "negative" if height < 0 and dept_kind(spectrum) == "signed DEPT-135" else "positive"


def is_edited(correlation: dict) -> bool:
    return "ed" in correlation["pulse_sequence"].lower() and any((height or 0) < 0 for *_, height in correlation["peaks"])


def evidence(peaks: list[float], spectra: list[dict], correlations: list[dict]) -> dict[float, Evidence]:
    """For each 13C peak. `spectra` and `correlations` are those of the sample, on one scale."""
    carbon = [s for s in spectra if s["nucleus"] == "13C"]
    depts: dict[str, dict] = {}
    if any("dept" not in (s["experiment"] + s["pulse_sequence"]).lower() for s in carbon):  # else nothing shows what the DEPT lacks
        for s in carbon:
            if kind := dept_kind(s):
                depts.setdefault(kind, s)
    usable = [c for c in correlations if c["experiment"] in ONE_BOND and not c["doubtful_axis"] and len(c["peaks"]) >= FEWEST]
    hsqc = max(usable, key=lambda c: (is_edited(c), len(c["peaks"])), default=None)
    found = {}
    for peak in peaks:
        seen, result = [(kind, in_dept(s, peak)) for kind, s in depts.items()], Evidence()
        if hsqc:
            close = [c for c in hsqc["peaks"] if abs(c[1] - peak) <= SAME_HSQC]
            near = [c for c in close if abs(c[1] - peak) <= min(abs(c[1] - p) for p in peaks) + NEARER]
            result.hydrogens = [c[0] for c in near]
            if near or not close:  # a peak that is nearer to a neighbour leaves it open
                if is_edited(hsqc):
                    seen.append(("edited HSQC", "absent" if not near else "negative" if all((c[2] or 1) < 0 for c in near) else "positive"))
                else:
                    seen.append(("HSQC", "present" if near else "absent"))
        against = [-sum(math.log(SEEN[kind][state][n]) for kind, state in seen) for n in range(4)]
        result.against = [a - min(against) for a in against]
        found[peak] = result
    return found
