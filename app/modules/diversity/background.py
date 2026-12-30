"""Structures to compare the dataset with: nmrshiftdb2, where measured shifts are known, and COCONUT, natural products."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path

from rdkit import Chem

from app.modules.hose import sources
from app.modules.hose.codes import make_codes
from app.modules.hose.structures import number

SEED = 0
LARGEST = 120  # heavy atoms; the codes of larger ones take too long
Codes = dict[int, tuple[str, str]]  # atom to (stereo-aware code, 2D code)


@dataclass
class Compound:
    key: str
    skeleton: str  # first block of the InChIKey
    smiles: str
    codes: Codes = field(default_factory=dict)
    _mol: Chem.Mol | None = None

    @property
    def mol(self) -> Chem.Mol:
        if self._mol is None:
            self._mol = Chem.MolFromSmiles(self.smiles)
        return self._mol


def nmrshiftdb2(path: Path | None, root: Path) -> dict[str, Compound]:
    """Entry number to structure, numbered as in the table of shifts. Without codes: those are in that table."""
    kept = root / "nmrshiftdb2.json"
    if not kept.exists():
        found = {}
        for entry, spectra in sources.nmrshiftdb2(path or sources.nmrshiftdb2_file()):
            if numbered := number(spectra[0].mol):
                found[entry] = (numbered[0].skeleton, numbered[0].smiles)
        kept.write_text(json.dumps(found), encoding="utf-8")
    return {entry: Compound(entry, *pair) for entry, pair in json.loads(kept.read_text(encoding="utf-8")).items()}


def coconut(path: Path, root: Path, count: int, jobs: int) -> list[Compound]:
    """A random sample of COCONUT, one compound per constitution, with codes.

    `path` is the Parquet file of doi 10.5281/zenodo.24872451. Its predicted shifts are not read, only the structures.
    """
    kept = root / f"coconut-{count}.jsonl"
    if not kept.exists():
        import duckdb

        listed = duckdb.connect().execute("select left(inchikey, 14) as skeleton, min(smiles) from read_parquet(?) group by 1 order by 1",
                                          [str(path)]).fetchall()
        chosen = {}
        for _, smiles in random.Random(SEED).sample(listed, min(len(listed), count * 108 // 100)):
            mol = Chem.MolFromSmiles(smiles)
            numbered = number(mol) if mol is not None and mol.GetNumAtoms() <= LARGEST else None
            if numbered and len(chosen) < count:
                chosen[numbered[0].smiles] = numbered[0].skeleton
        part = kept.with_suffix(".part")
        with open(part, "w", encoding="utf-8") as f:
            for smiles, codes in make_codes([(s, s) for s in chosen], jobs):
                if "error" not in codes:
                    f.write(json.dumps([chosen[smiles], smiles, codes]) + "\n")
        part.replace(kept)
    with open(kept, encoding="utf-8") as f:
        return [Compound(skeleton, skeleton, smiles, {int(a): tuple(pair) for a, pair in codes.items()})
                for skeleton, smiles, codes in map(json.loads, f)]
