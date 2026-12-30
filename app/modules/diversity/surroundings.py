"""How different the surroundings of the carbons are, and how much of a compound is known already.

A HOSE code describes the surroundings of an atom sphere by sphere. The more spheres of a new atom are already known
from other compounds, the better its shift can be looked up. `depth` is that number of spheres, from 0 to 6.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable
from math import log2
from pathlib import Path
from statistics import mean, median

import numpy as np

from app.modules.hose.codes import SPHERES, cut
from app.modules.hose.table import Table

STEREO, FLAT = 0, 1  # place of the codes in a pair
MANY = "+"  # instead of a skeleton: several constitutions have the code


class Known:
    """The surroundings a set of atoms covers; remembers if only one constitution has them, so that it can be left out."""

    def __init__(self, atoms: Iterable[tuple[str, tuple[str, str]]], kind: int) -> None:
        self.kind = kind
        self.codes: list[dict[str, str]] = [{} for _ in range(SPHERES + 1)]
        for skeleton, pair in set((s, p[kind]) for s, p in atoms):
            for spheres in range(1, SPHERES + 1):
                code = cut(pair, spheres)
                if self.codes[spheres].setdefault(code, skeleton) != skeleton:
                    self.codes[spheres][code] = MANY

    def learn(self, found: Iterable[tuple[int, str, str]]) -> None:
        """Adds (spheres, code, skeleton), with MANY as skeleton if several constitutions have the code."""
        for spheres, code, skeleton in found:
            if self.codes[spheres].setdefault(code, skeleton) != skeleton:
                self.codes[spheres][code] = MANY

    def depth(self, pair: tuple[str, str], skeleton: str) -> int:
        """Spheres in common with an atom of any other constitution."""
        depth = 0
        for spheres in range(1, SPHERES + 1):
            if self.codes[spheres].get(cut(pair[self.kind], spheres), skeleton) == skeleton:
                break
            depth = spheres
        return depth


def published(path: Path, atoms: Iterable[tuple[str, tuple[str, str]]]) -> list[tuple[int, str, str]]:
    """What the Parquet file that `hose cumulative` makes of NMRexp knows about the 2D surroundings of `atoms`, for Known.learn.

    Only codes of these atoms are read, because the file has those of a million compounds.
    """
    import duckdb

    codes = {pair[FLAT] for _, pair in atoms}
    db, found = duckdb.connect(), []
    for spheres in range(1, SPHERES + 1):
        db.execute("create or replace table wanted as select unnest(?) as code", [sorted({cut(code, spheres) for code in codes})])
        short = f"array_to_string(list_slice(string_split(code, '/'), 1, {spheres}), '/')"  # as codes.cut
        found += [(spheres, code, first if first == last else MANY) for code, first, last in db.execute(
            f"select code, min(skeleton), max(skeleton) from (select {short} as code, skeleton from read_parquet(?) where nucleus = '13C') "
            "semi join wanted using (code) group by code", [str(path)]).fetchall()]
    return found


def spread(atoms: list[tuple[str, tuple[str, str]]], kind: int, reference: Known | None) -> list[dict]:
    """Per number of spheres: atoms, different codes, those of a single constitution, and how evenly the atoms spread."""
    rows = []
    for spheres in range(1, SPHERES + 1):
        counts, holders = Counter(), defaultdict(set)
        for skeleton, pair in atoms:
            code = cut(pair[kind], spheres)
            counts[code] += 1
            holders[code].add(skeleton)
        total = sum(counts.values())
        entropy = -sum(c / total * log2(c / total) for c in counts.values())
        ranked = sorted(counts.values(), reverse=True)
        running = np.cumsum(ranked) / total
        rows.append({"spheres": spheres, "atoms": total, "codes": len(counts), "single": sum(len(h) == 1 for h in holders.values()),
                     "effective": round(2 ** entropy), "half": int(np.searchsorted(running, 0.5)) + 1,
                     "atoms_by_frequency": frequency(ranked),
                     **({"new": sum(c not in reference.codes[spheres] for c in counts)} if reference else {})})
    return rows


FREQUENCIES = (1, 2, 5, 10, 50, 200)  # lower ends of the classes


def frequency(ranked: list[int]) -> list[int]:
    """How many codes occur on one atom, on 2 to 4, 5 to 9, 10 to 49, 50 to 199, and more."""
    ends = (*FREQUENCIES[1:], float("inf"))
    return [sum(low <= c < high for c in ranked) for low, high in zip(FREQUENCIES, ends)]


def growth(compounds: list[list[tuple[str, str]]], kind: int, spheres: int, stops: list[int], runs: int = 3) -> list[int]:
    """Different codes among so many carbons, compounds added in random order; the mean of a few orders.

    Counted by carbons and not by compounds, because the compounds of one collection can be larger than those of another.
    """
    cuts = [[cut(pair[kind], spheres) for pair in atoms] for atoms in compounds]
    curves = []
    for run in range(runs):
        seen: set[str] = set()
        curve: list[int] = []
        carbons = 0
        for i in np.random.default_rng(run).permutation(len(cuts)):
            seen.update(cuts[i])
            carbons += len(cuts[i])
            while len(curve) < len(stops) and carbons >= stops[len(curve)]:
                curve.append(len(seen))
            if len(curve) == len(stops):
                break
        curves.append(curve)
    return [round(mean(values)) for values in zip(*curves)]


def error_by_depth(table: Table, tested: list[tuple], nucleus: str, kind: str) -> list[dict]:
    """The error of a prediction against the spheres it rests on; the tested constitution is never used itself.

    `tested`: (skeleton, codes, ppm). The table is asked for the most spheres it knows.
    """
    off = defaultdict(list)
    for skeleton, codes, ppm in tested:
        if p := table.predict(nucleus, codes, without=skeleton, kinds=(kind,)):
            off[p.spheres].append(abs(p.shift - ppm))
    return [{"depth": n, "signals": len(off[n]), "mean": round(mean(off[n]), 2) if off[n] else None,
             "median": round(median(off[n]), 2) if off[n] else None} for n in range(1, SPHERES + 1)]


def stereo_effect(shifts: list[tuple[str, tuple[str, str], float]], spheres: int) -> dict:
    """Whether stereochemistry matters: differences between shifts of atoms with the same 2D code.

    Compares pairs of atoms from different compounds with the same stereo-aware code, with pairs that differ in it.
    """
    by_flat: dict = defaultdict(lambda: defaultdict(dict))
    for skeleton, pair, ppm in shifts:
        by_flat[cut(pair[FLAT], spheres)][cut(pair[STEREO], spheres)].setdefault(skeleton, []).append(ppm)
    same, other, split = [], [], 0
    for codes in by_flat.values():
        middle = [sorted(median(v) for v in holders.values()) for holders in codes.values()]
        split += len(middle) > 1
        if len(middle) > 1:  # only surroundings where both kinds of pair can occur, so that the comparison is fair
            same += [median(abs(a - b) for i, a in enumerate(m) for b in m[i + 1:]) for m in middle if 1 < len(m) <= 200]
            centres = [median(m) for m in middle]
            other += [median(abs(a - b) for i, a in enumerate(centres) for b in centres[i + 1:])]
    return {"spheres": spheres, "codes": len(by_flat), "split": split,
            "same": round(median(same), 2) if same else None, "different": round(median(other), 2) if other else None}
