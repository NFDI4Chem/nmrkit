"""Match the peak lists of NMRexp with the atoms of their compounds, for the lookup table.

NMRexp (CC BY 4.0, in the training data of CSP5, doi 10.5281/zenodo.23668018) holds 13C and 1H peak lists that were read
from the text of papers, each with a structure, but it does not say which peak belongs to which atom. A list from a paper
is complete, unlike picked peaks: solvent signals are left out, and 1H signals have numbers of hydrogens that must add up.
So a list is used only as a whole, if it fits the compound, and then a pairing only if every other one is clearly less
likely, given the shifts that CSP5 expects. The shifts that are stored are those of the paper.

Compounds are taken in a random but fixed order, in parts. A part that is there already is not made again.
"""

from __future__ import annotations

import ast
import json
import os
import random
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from multiprocessing import get_context
from functools import partial
from pathlib import Path
from typing import NamedTuple

import numpy as np
from rdkit import Chem
from scipy.optimize import linear_sum_assignment

from app.modules.hose import csp5
from app.modules.hose.csp5 import Expected
from app.modules.hose.likelihood import LEAST_SPREAD, OFFSET, SAME, surprise
from app.modules.hose.solvents import standard
from app.modules.hose.structures import Numbered, number

COLUMNS = ("entry", "smiles", "skeleton", "atom", "nucleus", "shift", "solvent", "doi", "assigned_by", "margin")
NUCLEI = {"13C NMR": "13C", "1H NMR": "1H"}
LEAST_MARGIN = 2.0  # -log likelihood; the lookup table can ask for more
UNPAIRED = 9.0  # cost of a carbon without a peak, and of a peak without a carbon
FOUND = 0.75  # share of the carbon signals that need a peak
WORST = 1.5  # mean cost of a pairing, above which the list does not fit
ENOUGH = 4  # signals to judge a scale by
RANGE = {"13C": (-30.0, 260.0), "1H": (-3.0, 16.0)}  # ppm
NARROW, WIDE = 0.05, 0.1  # ppm; a wider multiplet has no exact shift, or says nothing about the scale
FORBIDDEN = 1e6
MAX_ATOMS = 60
BLOCK, BLOCKS = 64, 160  # compounds that a process gets at a time, and blocks in a part
SOLVENT_UNKNOWN = {"not_known", "mixed"}


class Peak(NamedTuple):
    low: float
    high: float
    hydrogens: int = 0

    @property
    def middle(self) -> float:
        return (self.low + self.high) / 2


class Found(NamedTuple):
    atom: int  # the first of its group of equivalent atoms, from 0
    shift: float
    margin: float


def read_list(text: str, nucleus: str) -> list[Peak]:
    """NMRexp's NMR_processed column. Empty if it cannot be read in full."""
    try:
        if nucleus == "13C":
            return [Peak(float(x[0]), float(x[0])) for x in ast.literal_eval(text)]
        return [Peak(*sorted((float(x[3]), float(x[4]))), int(str(x[2]).upper().removesuffix("H"))) for x in ast.literal_eval(text)]
    except (ValueError, TypeError, IndexError, SyntaxError):
        return []


def signals_of(structure: Numbered, expected: dict[int, Expected]) -> list[list[int]]:
    """The equivalent carbons, or carbons with equivalent hydrogens, of each signal."""
    groups = defaultdict(list)
    for atom in sorted(expected):
        if structure.mol.GetAtomWithIdx(atom).GetAtomicNum() == 6:
            groups[structure.groups[atom]].append(atom)
    return list(groups.values())


def lowest(cost: np.ndarray) -> tuple[float, np.ndarray]:
    rows, columns = linear_sum_assignment(cost)
    return float(cost[rows, columns].sum()), columns


def match_carbons(structure: Numbered, expected: dict[int, Expected], peaks: list[Peak]) -> tuple[list[Found], str]:
    """The matches, or why the list was not used."""
    signals, shifts = signals_of(structure, expected), np.array(sorted({p.middle for p in peaks}))
    n, m = len(signals), len(shifts)
    if m > n:
        return [], "more peaks than carbons"
    if m < FOUND * n:
        return [], "too few peaks"
    middle = np.array([np.mean([expected[a].shift for a in s]) for s in signals])
    spread = np.hypot([np.mean([expected[a].spread for a in s]) for s in signals], LEAST_SPREAD["13C"])
    cost = surprise(middle[:, None] - shifts, spread[:, None])

    def solve(pairs: np.ndarray) -> tuple[float, np.ndarray]:
        full = np.zeros((n + m, n + m))
        full[:n, :m] = pairs
        full[:n, m:] = np.where(np.eye(n, dtype=bool), UNPAIRED, FORBIDDEN)
        full[n:, :m] = np.where(np.eye(m, dtype=bool), UNPAIRED, FORBIDDEN)
        total, columns = lowest(full)
        return total, columns[:n]

    best, chosen = solve(cost)
    pairs = [(i, int(j)) for i, j in enumerate(chosen) if j < m]
    if len(pairs) < max(FOUND * n, m - max(1, 0.1 * m)) or np.mean([cost[p] for p in pairs]) > WORST:
        return [], "does not fit"
    if n >= ENOUGH and abs(np.median([shifts[j] - middle[i] for i, j in pairs])) > OFFSET["13C"]:
        return [], "shifted"
    found = []
    for i, j in pairs:
        without = cost.copy()
        without[i, np.abs(shifts - shifts[j]) <= SAME["13C"]] = FORBIDDEN
        # a carbon that got no peak may be the true owner of this one, as peaks can coincide
        rivals = [cost[k, j] - cost[i, j] for k in range(n) if chosen[k] >= m]
        found.append(Found(signals[i][0], float(shifts[j]), max(0.0, float(min([solve(without)[0] - best, *rivals])))))
    return found, ""


def match_hydrogens(structure: Numbered, expected: dict[int, Expected], peaks: list[Peak]) -> tuple[list[Found], str]:
    """The same for 1H, where each hydrogen gets a place under a signal of the list."""
    signals, hydrogens = signals_of(structure, expected), []
    for i, atoms in enumerate(signals):
        for atom in atoms:
            e, count = expected[atom], structure.mol.GetAtomWithIdx(atom).GetTotalNumHs()
            apart = e.split / 2 if count == 2 else 0.0
            hydrogens += [(i, e.shift + (apart if k else -apart), e.spread) for k in range(count)]
    total = sum(p.hydrogens for p in peaks)
    exchangeable = sum(a.GetTotalNumHs() for a in structure.mol.GetAtoms() if a.GetAtomicNum() != 6)
    if not hydrogens or not len(hydrogens) <= total <= len(hydrogens) + exchangeable:
        return [], "hydrogens do not add up"
    place = np.array([j for j, p in enumerate(peaks) for _ in range(p.hydrogens)])
    low, high = (np.array([getattr(peaks[j], side) for j in place]) for side in ("low", "high"))
    owner, middle, spread = (np.array(x) for x in zip(*hydrogens))
    outside = np.maximum(0, np.maximum(low - middle[:, None], middle[:, None] - high))
    cost = surprise(outside, np.hypot(spread, LEAST_SPREAD["1H"])[:, None])
    best, chosen = lowest(cost)
    if best / len(hydrogens) > WORST:
        return [], "does not fit"
    exact = (high - low)[chosen] <= WIDE
    if exact.sum() >= ENOUGH and abs(np.median((((low + high) / 2)[chosen] - middle)[exact])) > OFFSET["1H"]:
        return [], "shifted"
    found = []
    for i, atoms in enumerate(signals):
        own = np.flatnonzero(owner == i)
        if len(under := set(place[chosen[own]])) != 1:  # a CH2 with two signals, or partly hidden
            continue
        peak = peaks[under.pop()]
        if peak.high - peak.low > NARROW:
            continue
        without = cost.copy()
        same = np.maximum(np.abs(low - peak.middle), np.abs(high - peak.middle)) <= SAME["1H"]
        without[own[0], same] = FORBIDDEN
        found.append(Found(atoms[0], round(peak.middle, 3), max(0.0, float(lowest(without)[0] - best))))
    return found, ""


def match_list(structure: Numbered, expected: dict[int, Expected], nucleus: str, text: str) -> tuple[list[Found], str]:
    peaks = read_list(text, nucleus)
    if not peaks or not all(p.hydrogens or nucleus == "13C" for p in peaks):
        return [], "list unreadable"
    if min(p.low for p in peaks) < RANGE[nucleus][0] or max(p.high for p in peaks) > RANGE[nucleus][1]:
        return [], "out of range"
    return (match_carbons if nucleus == "13C" else match_hydrogens)(structure, expected, peaks)


def suited(smiles: str) -> Numbered | None:
    """No salts, labelled compounds, radicals, or very large ones."""
    mol = Chem.MolFromSmiles(smiles) if "." not in smiles else None
    if mol is None or mol.GetNumHeavyAtoms() > MAX_ATOMS or any(a.GetIsotope() or a.GetNumRadicalElectrons() for a in mol.GetAtoms()):
        return None
    numbered = number(mol)
    return numbered[0] if numbered else None


def match_block(block: list[tuple[str, list[tuple]]], without: frozenset[str] = frozenset()) -> tuple[list[tuple], Counter]:
    """Rows for the lookup table, and what became of the lists. Each list: entry, nucleus, solvent, doi, text."""
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    counts: Counter = Counter()
    structures = {smiles: s for smiles, _ in block if (s := suited(smiles)) and s.skeleton not in without}
    wanted = {(structures[smiles].smiles, csp5.solvent_name(solvent), nucleus)
              for smiles, lists in block if smiles in structures for _, nucleus, solvent, _, _ in lists}
    expected, rows = csp5.expect(wanted), []
    for smiles, lists in block:
        if not (structure := structures.get(smiles)):
            counts["structure not suited, or in the test group"] += len(lists)
            continue
        for entry, nucleus, solvent, doi, text in lists:
            shifts = expected.get((structure.smiles, csp5.solvent_name(solvent), nucleus))
            found, reason = match_list(structure, shifts, nucleus, text) if shifts else ([], "no prediction")
            counts[f"{nucleus} {reason or 'used'}"] += 1
            rows += [(entry, structure.smiles, structure.skeleton, f.atom, nucleus, f.shift, "" if solvent in SOLVENT_UNKNOWN else standard(solvent),
                      doi, "program", round(f.margin, 2)) for f in found if f.margin >= LEAST_MARGIN]
    return rows, counts


def compounds(source: Path, without_papers: set[str]) -> list[tuple[str, list[tuple]]]:
    """The peak lists of each structure, in a random but fixed order. Lists of one of several isomers are left out."""
    import pandas as pd
    from pyarrow.parquet import read_schema

    columns = ["SMILES", "NMR_type", "NMR_solvent", "Filename", "NMR_processed", "NMR_note"]
    if "nmrexp_id" in read_schema(source).names:  # CSP5's copy
        table = pd.read_parquet(source, columns=["nmrexp_id", *columns])
    else:  # the full NMRexp, doi 10.5281/zenodo.17296666: its rows have no id
        table = pd.read_parquet(source, columns=columns).rename_axis("nmrexp_id").reset_index()
    table = table[["SMILES", "nmrexp_id", *columns[1:]]]
    table = table[table.SMILES.notna() & table.NMR_type.isin(NUCLEI) & (table.NMR_note.isna() | (table.NMR_note == "none"))]
    found = defaultdict(list)
    for smiles, entry, kind, solvent, paper, text, _ in table.itertuples(index=False):
        doi = paper.replace("_", "/", 1)
        if doi.lower() not in without_papers:
            found[smiles].append((entry, NUCLEI[kind], solvent, doi, text))
    chosen = sorted(found.items())
    random.Random(7).shuffle(chosen)
    return chosen


def parts(chosen: list, first: int, last: int | None) -> Iterator[tuple[int, list]]:
    size = BLOCK * BLOCKS
    for n in range(first, min(last or len(chosen), -(-len(chosen) // size))):
        yield n, sorted(chosen[n * size:(n + 1) * size], key=lambda x: len(x[0]))  # structures of like size share a batch


def match_all(chosen: list, without: set[str], target: Path, jobs: int, first: int = 0, last: int | None = None) -> None:
    import pandas as pd

    match = partial(match_block, without=frozenset(without))
    target.mkdir(parents=True, exist_ok=True)
    with csp5.fast_memory(), get_context("spawn").Pool(max(1, jobs), maxtasksperchild=200) as pool:
        for n, part in parts(chosen, first, last):
            file = target / f"{n:04d}.parquet"
            if file.exists():
                continue
            rows, counts = [], Counter()
            for found, seen in pool.imap_unordered(match, (part[i:i + BLOCK] for i in range(0, len(part), BLOCK))):
                rows += found
                counts.update(seen)
            file.with_suffix(".json").write_text(json.dumps(counts, indent=1))
            pd.DataFrame(rows, columns=list(COLUMNS)).to_parquet(unfinished := file.with_suffix(".part"), index=False)
            os.replace(unfinished, file)
            print(f"part {n}: {len(rows)} shifts from {sum(c for k, c in counts.items() if k.endswith(' used'))} lists", flush=True)


def left_out(rows: Iterable[dict]) -> tuple[set[str], set[str]]:
    """The constitutions and papers of the fixed test group."""
    rows = list(rows)
    return {r["id"] for r in rows if r["kind"] == "constitution"}, {r["id"].lower() for r in rows if r["kind"] == "paper"}


def nmrexp(a, rules) -> int:
    import csv

    constitutions, papers = set(), set()
    if a.without:
        with open(a.without, encoding="utf-8-sig") as f:
            constitutions, papers = left_out(csv.DictReader(f))
    chosen = compounds(a.source, papers)
    print(f"{len(chosen)} compounds in {-(-len(chosen) // (BLOCK * BLOCKS))} parts", flush=True)
    match_all(chosen, constitutions, Path(a.root) / "nmrexp", a.jobs, a.first, a.last)
    return 0
