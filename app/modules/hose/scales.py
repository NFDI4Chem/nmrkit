"""Leave out spectra whose shifts cannot be trusted, and bring the others onto one scale (TMS).

The review's lists are read and applied by the quick check, see quickcheck/review.py. The lookup table is stricter,
because it keeps the shifts themselves: it also leaves out spectra whose scale is uncertain.
"""

from __future__ import annotations

from collections import Counter

from app.modules.dataset.tables import read_table
from app.modules.quickcheck.review import SCALES, Review, experiment_of

NO_SOLVENT_CARBON = {"D2O", "H2O+D2O", "H2O"}  # nothing in the 13C spectrum shows where its scale should be


class Scales:
    def __init__(self, review: Review, uncertain: set[tuple[str, str]]) -> None:
        self.review, self.uncertain = review, uncertain
        self.disputed = {sample for sample, _ in review.disputed}
        self.counts: Counter = Counter()

    @classmethod
    def read(cls, s3, bucket: str) -> Scales:
        rows = read_table(s3, bucket, SCALES)[0]
        if not rows:
            print(f"{SCALES} is missing: scales are corrected by the solvent signal only. See dataset review", flush=True)
        return cls(Review.read(s3, bucket), {(r["id"], r["experiment"]) for r in rows if r["certain"] != "yes"})

    def apply(self, sample: str, picked: dict) -> list[dict]:
        """The spectra to use. Those without `added` are not known to the review; compare() moves them by their solvent."""
        folders = any(s["name"].startswith(f"{sample}/") for s in picked["spectra"])
        certain = [s for s in picked["spectra"]  # an axis put right by the reader is no longer what the review saw
                   if "axis_corrected" in s or (sample, experiment_of(s["name"], sample, folders)) not in self.uncertain]
        known = self.review.apply(sample, {**picked, "spectra": certain})["spectra"]
        self.counts["left out: under two compounds"] += len(certain) - len(known)
        self.counts["left out: doubtful phase"] += sum(bool(s.get("doubtful_phase")) for s in known)
        known = [s for s in known if not s.get("doubtful_phase")]
        kept = [s for s in known if "evidence" in s or s["nucleus"] != "13C" or s["solvent"] not in NO_SOLVENT_CARBON]
        self.counts["left out: scale uncertain"] += len(picked["spectra"]) - len(certain)
        self.counts["left out: 13C in water, scale unknown"] += len(known) - len(kept)
        self.counts["moved by the review's list"] += sum("evidence" in s for s in kept)
        return kept
