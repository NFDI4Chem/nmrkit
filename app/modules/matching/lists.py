"""Peak lists of known compounds: those that papers print, as NMRexp collected them, and those of our own samples.

NMRexp (doi 10.5281/zenodo.17296666, CC BY 4.0) was read by a program from the supporting information of papers from 2010 to
2024. Each list stands beside the structure drawn for it and the paper it is from. About 2 of 100 structures are wrong.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path

import numpy as np

SOLVENTS = {"chloroform": "CDCl3", "cdcl3": "CDCl3", "dmso": "DMSO-d6", "methanol": "CD3OD", "meod": "CD3OD", "cd3od": "CD3OD", "acetone": "CD3COCD3",
            "cd3cocd3": "CD3COCD3", "cd2cl2": "CD2Cl2", "methylene": "CD2Cl2", "dichloromethane": "CD2Cl2", "c6d6": "C6D6", "benzene": "C6D6", "cd3cn": "CD3CN",
            "acetonitrile": "CD3CN", "d2o": "D2O", "water": "D2O", "thf": "THF-d8", "phme": "PhMe-d8", "tol": "PhMe-d8", "dmf": "DMF-d7", "pyr": "pyridine-d5"}
NUCLEI = {"13C NMR": "13C", "1H NMR": "1H"}
COLUMNS = ["Filename", "SMILES", "NMR_type", "NMR_solvent", "NMR_processed"]
CARBON = re.compile(r"\((-?\d+(?:\.\d+)?), ")  # (77.2, 'd', 32.1): the shift comes first
PROTON = re.compile(r"(-?\d+(?:\.\d+)?), (-?\d+(?:\.\d+)?)\)")  # ('m', [], '2H', 7.27, 7.24): the range comes last
PIECE = 40_000


def solvent_of(name: str) -> str:
    """One name for each solvent; empty if it is not known."""
    name = (name or "").lower()
    return next((common for part, common in SOLVENTS.items() if part in name), "")


@dataclass
class Lists:
    """Many peak lists in one array: list i is values[start[i]:end[i]]. 1H lists hold the two ends of each signal one after the other."""

    values: np.ndarray
    start: np.ndarray
    end: np.ndarray
    solvent: np.ndarray
    smiles: np.ndarray
    origin: np.ndarray  # the DOI of the paper, or the id of our sample

    def __len__(self) -> int:
        return len(self.start)

    def __getitem__(self, i: int) -> np.ndarray:
        return self.values[self.start[i]:self.end[i]]

    @classmethod
    def of(cls, rows: list[tuple[list[float], str, str, str]]) -> Lists:
        """From (shifts, solvent, SMILES, origin)."""
        size = np.array([len(r[0]) for r in rows], dtype=np.int64)
        end = np.cumsum(size)
        values = np.fromiter((v for r in rows for v in r[0]), np.float32, int(end[-1]) if len(rows) else 0)
        return cls(values, end - size, end, *(np.array([r[k] for r in rows], dtype=object) for k in (1, 2, 3)))

    def where(self, wanted: np.ndarray) -> Lists:
        """Some of them. The values stay where they are."""
        return Lists(self.values, self.start[wanted], self.end[wanted], self.solvent[wanted], self.smiles[wanted], self.origin[wanted])

    def and_(self, other: Lists) -> Lists:
        moved = len(self.values)
        return Lists(*(np.concatenate(pair) for pair in (
            (self.values, other.values), (self.start, other.start + moved), (self.end, other.end + moved),
            (self.solvent, other.solvent), (self.smiles, other.smiles), (self.origin, other.origin))))


def shifts(rows: list[tuple[str, str]]) -> list[list[float]]:
    found = []
    for kind, text in rows:
        if NUCLEI[kind] == "13C":
            found.append([v for v in map(float, CARBON.findall(text or "")) if -20 < v < 260])
        else:
            found.append([float(v) for pair in PROTON.findall(text or "") for v in pair])
    return found


def paper_of(file: str) -> str:
    """The DOI, which NMRexp uses as the name of the file: 10.1021_acs.orglett.3c00718."""
    return file.replace("_", "/", 1).lower()


def read_printed(path: Path, jobs: int) -> dict[str, Lists]:
    """All 13C and 1H lists that have a structure, by nucleus. About a minute."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    table = pq.read_table(path, columns=COLUMNS)
    table = table.filter(pc.and_(pc.is_in(table["NMR_type"], value_set=pa.array(list(NUCLEI))), pc.is_valid(table["SMILES"])))
    files, smiles, kinds, solvents, texts = (table[c].to_pylist() for c in COLUMNS)
    pairs = list(zip(kinds, texts))
    with Pool(jobs) as pool:
        values = [v for part in pool.imap(shifts, [pairs[i:i + PIECE] for i in range(0, len(pairs), PIECE)]) for v in part]
    rows: dict[str, list] = {nucleus: [] for nucleus in NUCLEI.values()}
    for kind, value, solvent, structure, file in zip(kinds, values, solvents, smiles, files):
        rows[NUCLEI[kind]].append((value, solvent_of(solvent), structure, paper_of(file)))
    return {nucleus: Lists.of(r) for nucleus, r in rows.items()}
