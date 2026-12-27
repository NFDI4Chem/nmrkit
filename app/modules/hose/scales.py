"""Bring the picked peaks onto one scale (TMS) and leave out spectra that cannot be trusted.

`dataset review` lists both in the bucket: review/scales.csv says what to add to the shifts of a spectrum, and
review/disputed.csv which spectra sit under two compounds. Each spectrum is moved once: by the list if it is there,
otherwise by its own solvent signal, as the quick check does. No spectrum is changed in the bucket.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from statistics import median

from app.modules.dataset.tables import read_table
from app.modules.quickcheck.compare import set_scale
from app.modules.quickcheck.peaks import recognise_solvent

SCALES, DISPUTED = "review/scales.csv", "review/disputed.csv"
NO_SOLVENT_CARBON = {"D2O", "H2O+D2O", "H2O"}  # nothing in the 13C spectrum shows where its scale should be


def experiment(sample: str, name: str) -> str:
    """The spectrum's folder or file in the sample, from the name nmr-cli gives it."""
    if name.startswith(sample + "/"):
        return name[len(sample) + 1:]
    return f"jeol/{name}" if name.lower().endswith(".jdf") else f"jcamp/{name}.jdx"


class Scales:
    def __init__(self, scales: list[dict], disputed: list[dict]) -> None:
        self.listed = {(r["id"], r["experiment"]): r for r in scales}
        self.disputed: dict[str, set[str]] = defaultdict(set)
        for r in disputed:
            self.disputed[r["id"]].add(r["experiment"])
        self.counts: Counter = Counter()

    @classmethod
    def read(cls, s3, bucket: str) -> Scales:
        scales, disputed = (read_table(s3, bucket, key)[0] for key in (SCALES, DISPUTED))
        if not scales:
            print(f"{SCALES} is missing: scales are corrected by the solvent signal only. See dataset review", flush=True)
        return cls(scales, disputed)

    def apply(self, sample: str, spectra: list[dict]) -> list[dict]:
        """The spectra to use, with their peaks on the TMS scale."""
        kept, unlisted = [], []
        for spectrum in spectra:
            name = experiment(sample, spectrum["name"])
            row = self.listed.get((sample, name))
            if name in self.disputed.get(sample, ()):
                self.counts["left out: under two compounds"] += 1
            elif row and row["certain"] != "yes":
                self.counts["left out: scale uncertain"] += 1
            elif row:
                self.counts["moved by the review's list"] += 1
                kept.append(moved(spectrum, float(row["add_ppm"]), row["solvent"]))
            elif spectrum["nucleus"] == "13C" and spectrum["solvent"] in NO_SOLVENT_CARBON:
                self.counts["left out: 13C in water, scale unknown"] += 1
            elif spectrum["nucleus"] == "13C":
                unlisted.append(spectrum)
            else:
                kept.append(spectrum)
        steps = [set_scale(s["peaks"], recognise_solvent(s["solvent"], s["peaks"], s["frequency"]), s["frequency"])[2] for s in unlisted]
        known = [step for step in steps if step]
        for spectrum, step in zip(unlisted, steps):
            if not step and known and "dept" in (spectrum["experiment"] + spectrum["pulse_sequence"]).lower():
                step = median(known)  # a DEPT spectrum shows no solvent; it was measured with the others
            self.counts["moved by the solvent signal"] += bool(step)
            kept.append(moved(spectrum, step))
        return kept


def moved(spectrum: dict, step: float, solvent: str = "") -> dict:
    return {**spectrum, "peaks": [round(p + step, 3) for p in spectrum["peaks"]], "solvent": solvent or spectrum["solvent"]}
