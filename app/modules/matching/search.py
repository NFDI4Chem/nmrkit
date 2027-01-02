"""Find the lists that fit a sample: first those of its own paper, then those of all others."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from rdkit import Chem, RDLogger

from app.modules.matching.lists import Lists, solvent_of
from app.modules.matching.score import OTHER_CARBON, OTHER_PROTON, PROTON as OWN_PROTON, Carbon, Proton, carbon, proton
from app.modules.quickcheck.compare import REFERENCE, merge_peaks, set_scale
from app.modules.quickcheck.peaks import solvent_ranges

RDLogger.DisableLog("rdApp.*")
STEP, LOWEST, CELLS = 0.1, -30.0, 3000  # the coarse look: 13C in steps of 0.1 ppm
WIDE = 4  # steps to each side of a peak, for scales that differ
COARSE = 0.85  # share of a list that must be there to look closer
OWN_PAPER, ELSEWHERE = "own paper", "elsewhere"


@dataclass
class Sample:
    id: str
    doi: str
    solvent: str  # of the 13C spectrum
    carbon: np.ndarray  # its own peaks
    all_carbon: np.ndarray  # also those of the solvent
    proton: np.ndarray
    all_proton: np.ndarray


@dataclass
class Hit:
    where: str
    smiles: str
    inchikey: str
    origin: str
    carbon: Carbon
    proton: Proton | None
    listed: np.ndarray  # the 13C list


def read_sample(sid: str, doi: str, peaks: dict) -> Sample | None:
    """From the peaks that the quick check reads from the bag. None without a 13C spectrum."""
    spectra = peaks.get("spectra", [])
    measured = {n: merge_peaks(spectra, n) for n in ("13C", "1H")}
    found = {}
    for nucleus, m in measured.items():
        everything = [p for p in m.peaks if abs(p) > REFERENCE[nucleus]]
        if nucleus == "13C":
            own, _, moved = set_scale(everything, m.solvent, m.frequency, m.added is None)
            everything = [round(p + moved, 3) for p in everything]
        else:
            ranges = solvent_ranges(m.solvent)[1][nucleus]
            own = [p for p in everything if not any(a <= p <= b for a, b in ranges)]
        found[nucleus] = (np.array(sorted(p for p in own if p not in m.marked)), np.array(sorted(everything)))
    if not len(found["13C"][0]):
        return None
    return Sample(sid, doi, solvent_of(measured["13C"].solvent), *found["13C"], *found["1H"])


def cells(values: np.ndarray) -> np.ndarray:
    return np.clip(np.round((values - LOWEST) / STEP), 0, CELLS - 1).astype(np.int32)


class Index:
    """All 13C lists, for a quick look at which ones can fit at all."""

    def __init__(self, lists: Lists):
        self.by_solvent: dict[str, Lists] = {}
        for solvent in set(lists.solvent) - {""}:
            # Beside each other in one array, so that the shares of all lists can be added up in one go.
            chosen = lists.where(lists.solvent == solvent)
            size = chosen.end - chosen.start
            order = np.argsort(size, kind="stable")
            chosen, size = chosen.where(order), size[order]
            end = np.cumsum(size)
            places = np.repeat(chosen.start - (end - size), size) + np.arange(int(end[-1]))
            self.by_solvent[solvent] = Lists(chosen.values[places], end - size, end, chosen.solvent, chosen.smiles, chosen.origin)
        self.cells = {solvent: cells(chosen.values) for solvent, chosen in self.by_solvent.items()}

    def candidates(self, sample: Sample) -> tuple[Lists, np.ndarray]:
        lists = self.by_solvent.get(sample.solvent)
        if lists is None:
            return Lists.of([]), np.array([], dtype=int)
        size = lists.end - lists.start
        a, b = np.searchsorted(size, [max(6, int(0.6 * len(sample.carbon))), int(1.7 * len(sample.carbon)) + 4])
        if a == b:
            return lists, np.array([], dtype=int)
        there = np.zeros(CELLS, np.uint8)
        for cell in cells(sample.all_carbon):
            there[max(0, cell - WIDE):cell + WIDE + 1] = 1
        begin = lists.start[a]
        hits = np.add.reduceat(there[self.cells[sample.solvent][begin:lists.end[b - 1]]], lists.start[a:b] - begin, dtype=np.int32)
        return lists, a + np.flatnonzero(hits >= np.ceil(COARSE * size[a:b]))


class Protons:
    """The 1H lists by paper and structure."""

    def __init__(self, lists: Lists):
        self.lists, self.places = lists, {}
        for i, key in enumerate(zip(lists.origin, lists.smiles)):
            self.places.setdefault(key, []).append(i)

    def best(self, sample: Sample, origin: str, smiles: str, tolerance: float) -> Proton | None:
        fits = [f for i in self.places.get((origin, smiles), ()) if (f := proton(self.lists[i], sample.proton, sample.all_proton, tolerance))]
        return max(fits, key=lambda f: f.found + f.explained, default=None)


def inchikey(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    try:
        return Chem.MolToInchiKey(mol) if mol else ""
    except Exception:  # InChI refuses some structures, in many ways
        return ""


def ranked(hits: list[Hit], most: int = 5) -> list[Hit]:
    """The best list of each constitution, the best first."""
    best: dict[str, Hit] = {}
    for hit in sorted(hits, key=lambda h: -h.carbon.total):
        if len(best) == most:
            break
        hit.inchikey = hit.inchikey or inchikey(hit.smiles)
        if hit.inchikey:
            best.setdefault(hit.inchikey[:14], hit)
    return list(best.values())


def in_paper(sample: Sample, lists: Lists, protons: Protons) -> list[Hit]:
    """`lists` are the 13C lists of the sample's paper."""
    hits = [Hit(OWN_PAPER, lists.smiles[i], "", lists.origin[i], fit, None, lists[i])
            for i in range(len(lists)) if (fit := carbon(lists[i], sample.carbon, sample.all_carbon))]
    for hit in (top := ranked(hits)):
        hit.proton = protons.best(sample, hit.origin, hit.smiles, OWN_PROTON)
    return top


def elsewhere(sample: Sample, index: Index, protons: Protons, same_paper: set[str]) -> list[Hit]:
    """`same_paper` are the ids of our samples from the same paper: where two of them have the same spectrum, one has the wrong file."""
    lists, chosen = index.candidates(sample)
    hits = []
    for i in chosen:
        if lists.origin[i] == sample.id or lists.origin[i] in same_paper or lists.origin[i] == sample.doi:
            continue
        fit = carbon(lists[i], sample.carbon, sample.all_carbon, OTHER_CARBON)
        if fit and fit.found >= COARSE and fit.explained >= 0.7:
            hits.append(Hit(ELSEWHERE, lists.smiles[i], "", lists.origin[i], fit, None, lists[i]))
    for hit in (top := ranked(hits)):
        hit.proton = protons.best(sample, hit.origin, hit.smiles, OTHER_PROTON)
    return top
