"""What has to be added to the shifts of a spectrum to bring it onto the TMS scale.

Only a list is written, review/scales.csv; no spectrum is changed. Whoever uses shifts adds `add_ppm` of the rows
that are `certain`. The reference frequency of the file is kept in each row.
"""

from __future__ import annotations

import re

from app.modules.review.rules import CLOSE, DSS, PLAIN, SHOWS_SOLVENT, calibrated, carbon_scale, chosen_lock, recognised, shared_scale
from app.modules.review.solvents import SOLVENTS, lock_shift, standard_name

COLUMNS = ["id", "experiment", "nucleus", "add_ppm", "certain", "reason", "evidence", "stored_solvent", "solvent", "stored_sf", "bf1"]
WORTH = 0.3  # ppm; good laboratories differ by as much for one solvent
CLEAR = 30  # solvent line over noise, for a scale that is off for no known reason
LOWEST, HIGHEST = -0.7, 17.0  # ppm; where 1H signals of ordinary compounds end
LIKELY = 3.0  # nearly every 1H spectrum has a signal below this
FAR = 3.0  # ppm; an unexplained offset beyond this may be a chance pattern
REASONS = {"not-calibrated": "never calibrated", "wrong-lock": "locked on another solvent", "dss-scale": "DSS scale",
           "scale-off": "calibrated to a wrong value", "wrong-solvent": "never calibrated"}
MEASURED = "measured by hand"


def with_measured(rows: list[dict], measured: list[dict], facts: dict) -> list[dict]:
    """Put in the scales that somebody measured in the spectra, from review/measured.csv. They replace the command's own
    row for the spectrum. Needed for 1H, for Varian and for JCAMP-DX, whose solvent signal the command does not look for."""
    known = {}
    for row in measured:
        spectrum = facts.get(row["id"], {}).get("experiments", {}).get(row["experiment"])
        if spectrum is None or spectrum["nucleus"] != row["nucleus"]:
            print(f"review/measured.csv: no {row['nucleus']} spectrum {row['experiment']} in {row['id']}, left out")
            continue
        known[row["id"], row["experiment"]] = {
            **row, "reason": row.get("reason") or MEASURED, "stored_solvent": spectrum.get("solvent", ""),
            "stored_sf": spectrum.get("SF") or "", "bf1": spectrum.get("BF1") or ""}
    kept = [row for row in rows if (row["id"], row["experiment"]) not in known]
    return sorted([*kept, *known.values()], key=lambda row: row["id"])


def same_scale(one: dict, other: dict) -> bool:
    """Same instrument, same lock solvent and the same zero."""
    if not one.get("BF1") or not other.get("BF1"):
        return False
    if calibrated(one) and calibrated(other) and abs(one["SF"] / other["SF"] - 1) < 1e-7:
        return True  # set to one zero by hand; the label may be a leftover, and BF1 may differ a little
    if one.get("solvent") != other.get("solvent"):
        return False
    if one.get("SF") and other.get("SF"):
        return abs(one["SF"] / other["SF"] - 1) < 1e-7
    return one["BF1"] == other["BF1"] and abs((one.get("SF") or one["BF1"]) / (other.get("SF") or other["BF1"]) - 1) < 1e-7  # nobody calibrated


def proton_needs(fact: dict, ppm: float) -> bool | None:
    """Whether the 1H signals make sense only after the move (None: cannot be told). The 1H spectrum may have been
    measured in another tube, and the solvent cannot tell: a wrong lock puts its signal just where the chosen solvent
    would have it."""
    reach = (fact.get("signal") or {}).get("range")
    if not reach:
        return None
    low, high = reach
    if low + ppm < LOWEST or high + ppm > HIGHEST:
        return False
    if ppm < 0 or low < LOWEST:
        return True
    return False if low < LIKELY else None


def corrections(facts: dict, note: str = "") -> list[dict]:
    """Rows for one sample. `note` is what its source states about the reference."""
    rows, seen, locks = [], False, set()

    def add(name: str, f: dict, ppm: float, certain: bool, reason: str, evidence: str, solvent: str = "") -> None:
        rows.append({"id": facts["id"], "experiment": name, "nucleus": f["nucleus"], "add_ppm": round(ppm, 2), "certain": "yes" if certain else "no",
                     "reason": reason, "evidence": evidence, "stored_solvent": f.get("solvent", ""), "solvent": solvent,
                     "stored_sf": f.get("SF") or "", "bf1": f.get("BF1") or ""})

    flat = {n: f for n, f in facts["experiments"].items() if not f.get("two_d")}
    solvent_in = {n: recognised(f) for n, f in flat.items() if f["nucleus"] == "13C" and f.get("program", "").lower().startswith(SHOWS_SOLVENT)}
    carbons = {n: f for n, f in flat.items() if f["nucleus"] == "13C"}
    for name, f in carbons.items():
        found = solvent_in.get(name)
        if not found:
            continue
        seen = True
        solvent, off = found
        s = SOLVENTS[solvent]
        if abs(off) < WORTH:
            continue
        height = f["signal"]["solvents"][solvent][1]
        finding, _ = carbon_scale(name, f)
        rule = finding.rule if finding else "not-calibrated" if abs(off - s.default) < 0.1 else ""
        if rule == "wrong-lock":
            label = standard_name(f.get("solvent"))
            locks.add((label if label and label != solvent else chosen_lock(solvent, off, f), solvent))
        explained = min(abs(off - s.default), abs(off + DSS), abs(off - s.default + DSS)) < CLOSE or rule == "wrong-lock"
        certain = explained or (abs(off) < FAR and height > CLEAR and f["program"].lower().startswith(PLAIN))
        reason = REASONS.get(rule, "small calibration error")
        if rule == "wrong-solvent" and abs(off - s.default) >= CLOSE:
            reason = "calibrated on another solvent or value"
        add(name, f, -off, certain, reason, f"{solvent} at {s.carbon + off:.2f} instead of {s.carbon:.2f} ppm, {height:.0f} times the noise", solvent)
    if len(locks) == 1:
        label, solvent = next(iter(locks))
        moved = lock_shift(label) - SOLVENTS[solvent].lock
        for name, f in flat.items():
            if f["nucleus"] == "1H" and standard_name(f.get("solvent")) in (label, solvent):
                own = (f["SF"] / f["BF1"] - 1) * 1e6 if f.get("SF") and f.get("BF1") else 0.0  # what calibration has already moved
                needs = proton_needs(f, own - moved)
                if needs is False:
                    continue
                sure = abs(own) < WORTH and needs is True
                add(name, f, own - moved, sure, REASONS["wrong-lock"], f"the 13C spectrum of the sample shows {solvent}"
                    + (", and the 1H signals agree" if sure else ", but the 1H spectrum may be of another tube"), solvent)
    scale = shared_scale(facts["experiments"])
    if not seen and scale and scale.rule == "dss-scale":
        add(scale.experiment, carbons[scale.experiment], DSS, True, REASONS["dss-scale"],
            f"13C and 1H zeros differ by {scale.value:.2f} ppm, as DSS and TMS do")
    elif not seen and re.search(r"13C DSS", note):
        for name, f in carbons.items():
            add(name, f, DSS, False, REASONS["dss-scale"], "stated by the source, not confirmed by the spectra")
    done = {row["experiment"] for row in rows}
    for known in [row for row in rows if row["nucleus"] == "13C" and row["certain"] == "yes"]:
        for name, f in carbons.items():  # a DEPT shows no solvent, but shares the scale of the 13C spectrum beside it
            if name not in done and not solvent_in.get(name) and same_scale(f, carbons[known["experiment"]]):
                add(name, f, known["add_ppm"], True, known["reason"], f"same scale as {known['experiment']}", known["solvent"])
                done.add(name)
    return rows
