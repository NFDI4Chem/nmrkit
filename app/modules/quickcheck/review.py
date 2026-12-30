"""What `dataset review` found out about the spectra, as far as the quick check has to follow it.

  review/scales.csv     what to add to the shifts of a spectrum, used where it is certain
  review/disputed.csv   spectra that sit under two compounds, left out
  review/findings.csv   samples whose stored 13C peaks miss most of the carbons, by the rule missed-peaks
"""

from __future__ import annotations

from dataclasses import dataclass, field

from app.modules.dataset.tables import read_table

SCALES, DISPUTED, FINDINGS = "review/scales.csv", "review/disputed.csv", "review/findings.csv"
MISSED = "missed-peaks"
SHARED = {"never calibrated", "locked on another solvent", "DSS scale"}  # reasons that concern all spectra of an instrument


def experiment_of(name: str, sid: str, folders: bool) -> str:
    """The experiment as the review names it: 3, jcamp/3.jdx or jeol/3.jdf.

    nmr-cli calls Bruker folder 3 `<sample>/3`, and both jcamp/3.jdx and Varian folder 3 just `3`.
    `folders` tells that the sample has Bruker folders, so that `3` can only be JCAMP-DX.
    """
    if name.startswith(f"{sid}/"):
        return name[len(sid) + 1:]
    if name.endswith(".jdf"):
        return f"jeol/{name}"
    return f"jcamp/{name}.jdx" if folders else name


def is_dept(spectrum: dict) -> bool:
    return "dept" in (spectrum["experiment"] + spectrum["pulse_sequence"]).lower()


def kind(spectrum: dict) -> tuple:
    """The same for a spectrum and its exported copy."""
    return spectrum["nucleus"], spectrum["frequency"], spectrum["pulse_sequence"]


def moved(spectrum: dict, row: dict) -> dict:
    added = float(row["add_ppm"])
    return {**spectrum, "peaks": [round(p + added, 3) for p in spectrum["peaks"]], "added": added,
            "solvent": row["solvent"] or spectrum["solvent"], "evidence": f"{row['reason']}: {row['evidence']}"}


@dataclass
class Review:
    scales: dict[tuple[str, str], dict] = field(default_factory=dict)
    disputed: dict[tuple[str, str], str] = field(default_factory=dict)
    missed: set[str] = field(default_factory=set)

    @classmethod
    def read(cls, s3, bucket: str) -> Review:
        """Empty if the bucket has not been reviewed."""
        scales, disputed, findings = (read_table(s3, bucket, key)[0] for key in (SCALES, DISPUTED, FINDINGS))
        return cls({(r["id"], r["experiment"]): r for r in scales if r["certain"] == "yes"},
                   {(r["id"], r["experiment"]): r["also_in"] for r in disputed},
                   {r["id"] for r in findings if r["rule"] == MISSED})

    def apply(self, sid: str, peaks: dict) -> dict:
        """The peaks of a sample without disputed spectra, on the corrected scale and under the solvent that was found.

        A spectrum with `added` has been dealt with; the comparison does not correct its scale again.
        """
        folders = any(s["name"].startswith(f"{sid}/") for s in peaks["spectra"])
        kept, disputed, copied = [], {}, {}
        for spectrum in peaks["spectra"]:
            experiment = experiment_of(spectrum["name"], sid, folders)
            names = [f"jcamp/{experiment}.jdx", experiment] if experiment.isdigit() and not folders else [experiment]
            if also := next((self.disputed[sid, n] for n in names if (sid, n) in self.disputed), ""):
                disputed[experiment] = also
                copied[kind(spectrum)] = also
                continue
            row = next((r for n in names if (r := self.scales.get((sid, n))) and r["nucleus"] == spectrum["nucleus"]), None)
            if row and "added" in spectrum:  # moved in the bag already
                spectrum = {**spectrum, "solvent": row["solvent"] or spectrum["solvent"]}
            elif row:
                spectrum = moved(spectrum, row)
            elif "added" in spectrum:
                pass
            elif self.scales and not spectrum["name"].isdigit():  # the review reads no signals from JCAMP-DX and Varian files
                spectrum = {**spectrum, "added": 0.0}
            kept.append((spectrum, row))
        for spectrum, _ in kept:  # the JCAMP-DX copy of a disputed spectrum is the same measurement
            if spectrum["name"].isdigit() and kind(spectrum) in copied:
                disputed[f"jcamp/{spectrum['name']}.jdx"] = copied[kind(spectrum)]
        kept = [(s, r) for s, r in kept if not (s["name"].isdigit() and kind(s) in copied)]
        # A DEPT is not always listed, but shares the scale of the 13C spectrum measured beside it
        shared = {(s["frequency"], r["stored_solvent"]): r for s, r in kept
                  if r and s["nucleus"] == "13C" and "bag_folder" not in s and r["reason"] in SHARED and not s["name"].isdigit()}
        spectra = [moved(s, r) if not row and "bag_folder" not in s and s["nucleus"] == "13C" and is_dept(s) and not s["name"].isdigit()
                   and (r := shared.get((s["frequency"], s["solvent"]))) else s for s, row in kept]
        return {**peaks, "spectra": spectra, "disputed": disputed, "missed": sid in self.missed}
