"""Describe each peak of an HMBC by what is known before the structure is: the sample's spectra and its formula.

Nothing here may look at a structure or an assignment, because the result is meant for structure elucidation.
"""

from __future__ import annotations

import re

import numpy as np

from app.modules.hose.links import FEWEST, TOLERANCE, aligned
from app.modules.hose.multiplicity import ONE_BOND, is_edited
from app.modules.quickcheck.compare import merge_peaks

H, C = TOLERANCE["1H"], TOLERANCE["13C"]  # ppm between a 2D and a 1D spectrum
FAR = {"1H": 0.5, "13C": 10.0}  # ppm; beyond this it does not matter how far the next peak is
HALF_COUPLING = (55.0, 90.0)  # Hz; one-bond couplings of 110 to 180 Hz leave a pair of peaks this far from the HSQC peak
DIAGONAL = 0.08  # ppm in a COSY
VALENCES = {"C": 4, "Si": 4, "N": 3, "P": 3, "B": 3, "H": 1, "F": 1, "Cl": 1, "Br": 1, "I": 1}

NAMES = [
    "height_of_strongest", "height_of_median", "height_of_weakest", "rank", "negative", "peaks", "peaks_per_carbon",
    "height_in_row", "height_in_column", "in_row", "in_column",
    "delta_h", "delta_c", "carbon_off", "carbon_marked", "carbon_height", "carbon_hsqc_off", "carbon_sign", "hydrogen_off",
    "hydrogen_marked", "hydrogen_height", "hydrogen_hsqc_off", "own_carbon", "own_sign", "own_height", "own_choices",
    "one_bond_off", "one_bond_hertz", "coupling_twin", "cosy_to_carbon", "cosy_steps", "returned", "carbon_shift_gap",
    "carbons", "hydrogens", "hetero", "unsaturation", "carbons_seen", "frequency", "filtered", "phase_sensitive"]


def atoms_of(formula: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for symbol, n in re.findall(r"([A-Z][a-z]?)(\d*)", formula.split(".")[0]):
        counts[symbol] = counts.get(symbol, 0) + int(n or 1)
    return counts


def unsaturation(atoms: dict[str, int]) -> float:
    return 1 + sum(n * (VALENCES.get(symbol, 2) - 2) for symbol, n in atoms.items()) / 2


def richest(correlations: list[dict], kinds: set[str]) -> dict | None:
    """The spectrum with most peaks; an edited HSQC before others."""
    usable = [c for c in correlations if c["experiment"] in kinds and not c["doubtful_axis"] and len(c["peaks"]) >= FEWEST]
    return max(usable, key=lambda c: (c["experiment"] in ONE_BOND and is_edited(c), len(c["peaks"])), default=None)


def table(correlation: dict | None) -> np.ndarray:
    """Rows of 1H shift, second shift and height."""
    rows = [[p[0], p[1], p[2] or 0.0] for p in correlation["peaks"]] if correlation else []
    return np.array(rows, float).reshape(-1, 3)


def nearest(values: np.ndarray, others: np.ndarray, far: float) -> tuple[np.ndarray, np.ndarray]:
    """How far the next of `others` is and which it is. Without others the distance is not known."""
    if not len(others):
        return np.full(len(values), np.nan), np.full(len(values), -1)
    away = np.abs(values[:, None] - others[None, :])
    return away.min(axis=1).clip(max=far), away.argmin(axis=1)


def one_dimension(spectra: list[dict], nucleus: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Shifts, heights compared with the median, and whether each is a solvent signal."""
    merged = merge_peaks(spectra, nucleus)
    heights = {p: abs(h or 0.0) for s in spectra if s["nucleus"] == nucleus for p, h in zip(s["peaks"], s.get("intensities") or [])}
    shifts = np.array(merged.peaks, float)
    height = np.array([heights.get(p, np.nan) for p in merged.peaks], float)
    middle = np.nanmedian(height) if np.isfinite(height).any() else np.nan
    return shifts, np.log10(np.maximum(height, 1e-9) / middle) if middle else height * np.nan, np.isin(shifts, merged.marked)


def same_place(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Which peaks share the 1H shift, and which the 13C shift."""
    return np.abs(points[:, None, 0] - points[None, :, 0]) <= H, np.abs(points[:, None, 1] - points[None, :, 1]) <= C


def describe(picked: dict, formula: str) -> tuple[np.ndarray, np.ndarray] | None:
    """The peaks of the sample's richest HMBC as [1H shift, 13C shift, height], and a row of NAMES for each.

    `picked` are the peaks as the quick check stores them. None if the sample has no usable HMBC and HSQC.
    """
    spectra = picked["spectra"]
    (carbon, carbon_height, carbon_marked), (proton, proton_height, proton_marked) = (one_dimension(spectra, n) for n in ("13C", "1H"))
    correlations = aligned(picked.get("correlations", []), {"13C": list(carbon), "1H": list(proton)})
    chosen, one_bond, cosy = (richest(correlations, kinds) for kinds in ({"hmbc"}, ONE_BOND, {"cosy"}))
    if not chosen or not one_bond:
        return None
    points, direct, coupled = table(chosen), table(one_bond), table(cosy)
    edited = is_edited(one_bond)
    coupled = np.vstack([coupled, coupled[:, [1, 0, 2]]])
    coupled = coupled[np.abs(coupled[:, 0] - coupled[:, 1]) > DIAGONAL]
    frequency = next((s["frequency"] for s in spectra if s["nucleus"] == "1H" and s["frequency"]), None)
    hertz = float(frequency) if frequency else np.nan
    atoms = atoms_of(formula)
    n, (dh, dc), height = len(points), points[:, :2].T, np.abs(points[:, 2])
    strongest = height.max() or 1.0
    log = np.log10(np.maximum(height, strongest * 1e-9))
    row, column = same_place(points)
    found: dict[str, np.ndarray | float] = {
        "height_of_strongest": log - log.max(), "height_of_median": log - np.median(log), "height_of_weakest": log - log.min(),
        "rank": (height[:, None] < height[None, :]).mean(axis=1), "negative": points[:, 2] < 0, "peaks": n,
        "peaks_per_carbon": n / max(atoms.get("C", 0), 1),
        "height_in_row": log - np.where(row, log, -np.inf).max(axis=1), "height_in_column": log - np.where(column, log, -np.inf).max(axis=1),
        "in_row": row.sum(axis=1), "in_column": column.sum(axis=1), "delta_h": dh, "delta_c": dc,
        "carbons": atoms.get("C", 0), "hydrogens": atoms.get("H", 0),
        "hetero": sum(k for symbol, k in atoms.items() if symbol not in ("C", "H")), "unsaturation": unsaturation(atoms),
        "carbons_seen": (~carbon_marked).sum() / max(atoms.get("C", 0), 1), "frequency": hertz,
        "filtered": "lp" in chosen["pulse_sequence"].lower(), "phase_sensitive": "et" in chosen["pulse_sequence"].lower()}

    # what lies at both ends of the peak
    ends = (("carbon", dc, carbon, carbon_height, carbon_marked, FAR["13C"]),
            ("hydrogen", dh, proton, proton_height, proton_marked, FAR["1H"]))
    for name, values, others, heights, marked, far in ends:
        off, which = nearest(values, others, far)
        there = np.isfinite(off)
        found[f"{name}_off"] = off
        found[f"{name}_marked"] = np.where(there, marked[which] if len(others) else 0, np.nan)
        found[f"{name}_height"] = np.where(there, heights[which] if len(others) else 0, np.nan)
    gaps = np.sort(np.abs(dc[:, None] - carbon[None, :]), axis=1) if len(carbon) > 1 else np.full((n, 2), np.nan)
    found["carbon_shift_gap"] = (gaps[:, 1] - gaps[:, 0]).clip(max=FAR["13C"])  # small if the carbon could be another one as well
    at_carbon, at_hydrogen = np.abs(dc[:, None] - direct[None, :, 1]) <= C, np.abs(dh[:, None] - direct[None, :, 0]) <= H
    found["carbon_hsqc_off"] = nearest(dc, direct[:, 1], FAR["13C"])[0]
    found["hydrogen_hsqc_off"], own = nearest(dh, direct[:, 0], FAR["1H"])
    signs = np.sign(direct[:, 2]) if edited else np.full(len(direct), np.nan)
    found["carbon_sign"] = np.where(at_carbon.any(axis=1), signs[np.abs(dc[:, None] - direct[None, :, 1]).argmin(axis=1)], 0)
    found["own_carbon"] = direct[own, 1]
    found["own_sign"] = signs[own]
    strength = np.log10(np.maximum(np.abs(direct[:, 2]), 1e-9))
    found["own_height"] = (strength - np.median(strength))[own]
    found["own_choices"] = at_hydrogen.sum(axis=1)

    # peaks of directly bonded pairs, as one or as two halves
    beside = np.where(at_carbon, np.abs(dh[:, None] - direct[None, :, 0]), np.inf)
    found["one_bond_off"] = beside.min(axis=1).clip(max=FAR["1H"])
    found["one_bond_hertz"] = (beside.min(axis=1) * hertz).clip(max=FAR["1H"] * 1000)
    halves = (beside * hertz >= HALF_COUPLING[0]) & (beside * hertz <= HALF_COUPLING[1])
    mirrored = 2 * direct[None, :, 0] - dh[:, None]
    twin = np.zeros_like(halves)
    for peak, bonded in np.argwhere(halves):
        twin[peak, bonded] = ((np.abs(mirrored[peak, bonded] - dh) <= H) & column[peak]).any()
    found["coupling_twin"] = halves.any(axis=1) + twin.any(axis=1).astype(int)

    # other ways that lead from the hydrogen to the carbon
    steps = np.abs(dh[:, None] - coupled[None, :, 0]) <= H  # peak by COSY peak that starts at its hydrogen
    ends = np.abs(coupled[:, None, 1] - direct[None, :, 0]) <= H  # COSY peak by HSQC peak at its other end
    known = np.nan if cosy is None else 0.0
    found["cosy_to_carbon"] = ((steps.astype(int) @ ends.astype(int) > 0) & at_carbon).any(axis=1) + known
    neighbours = np.abs(coupled[:, None, 1] - dh[None, :]) <= H  # COSY peak by HMBC peak that starts at its other end
    found["cosy_steps"] = ((steps.astype(int) @ neighbours.astype(int) > 0) & column).sum(axis=1) + known
    back_h = np.abs(direct[:, None, 0] - dh[None, :]) <= H  # HSQC peak by HMBC peak: a hydrogen of the carbon starts it
    back_c = np.abs(direct[:, None, 1] - dc[None, :]) <= C  # ... and it ends at the carbon that carries the hydrogen
    found["returned"] = ((at_carbon.astype(int) @ back_h.astype(int) > 0) & (at_hydrogen.astype(int) @ back_c.astype(int) > 0)).any(axis=1)
    return points, np.column_stack([np.broadcast_to(np.asarray(found[name], float), n) for name in NAMES])


def at_signals(rows: np.ndarray) -> np.ndarray:
    """The simple rule for descriptions: both ends of the peak are at signals of the sample, and the carbon is not the solvent."""
    column = {name: rows[:, NAMES.index(name)] for name in ("carbon_off", "carbon_marked", "hydrogen_off", "hydrogen_hsqc_off")}
    return (column["carbon_off"] <= C) & (column["carbon_marked"] != 1) & (np.fmin(column["hydrogen_off"], column["hydrogen_hsqc_off"]) <= H)
