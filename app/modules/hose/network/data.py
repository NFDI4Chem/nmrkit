"""The assigned shifts of corpus.sqlt with the 3D structures of their compounds, packed into arrays for training."""

from __future__ import annotations

import json
import random
import sqlite3
import time
from collections import Counter, defaultdict
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdDistGeom, rdForceFieldHelpers

from app.modules.dataset.common import UsageError
from app.modules.hose.network.graphs import Graph, graph
from app.modules.hose.network.model import Batch
from app.modules.hose.table import NUCLEI

SEED = 7
CONFORMERS = 3  # proposed for a compound that has none yet; the lowest is kept
STEPS, SECONDS = 500, 5  # of the minimiser; to propose one conformer
MAX_ATOMS = 100
SOLVENTS = ("", "CDCl3", "DMSO-d6", "D2O", "CD3OD", "acetone-d6", "CD2Cl2", "C6D6", "CD3CN", "pyridine-d5", "THF-d8", "H2O")  # the first is any other
AUTOMATIC_WEIGHT = 0.5  # people's assignments count twice as much as the program's
VALIDATION = 0.03  # of the constitutions that are learned from; to see how training goes
FIELDS = ("atoms", "pairs", "apart", "bond", "distance", "group", "parent")


def shape(smiles: str) -> tuple[str, bytes | None]:
    """The structure with hydrogens in the lowest of a few conformers, or nothing."""
    RDLogger.DisableLog("rdApp.*")
    Chem.SetDefaultPickleProperties(Chem.PropertyPickleOptions.NoProps)
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumHeavyAtoms() > MAX_ATOMS:
        return smiles, None
    mol = Chem.AddHs(mol)
    settings = rdDistGeom.ETKDGv3()
    settings.randomSeed, settings.timeout, settings.pruneRmsThresh, settings.useSmallRingTorsions = SEED, SECONDS, 0.3, True
    try:
        if any(s.specified == Chem.StereoSpecified.Unspecified for s in Chem.FindPotentialStereo(mol)) and rdDistGeom.EmbedMolecule(mol, settings) >= 0:
            Chem.AssignStereochemistryFrom3D(mol)  # otherwise every conformer could be another isomer
        rdDistGeom.EmbedMultipleConfs(mol, CONFORMERS, settings)
        if not mol.GetNumConformers():
            settings.useBasicKnowledge = settings.useExpTorsionAnglePrefs = False
            settings.useRandomCoords = settings.ignoreSmoothingFailures = True
            rdDistGeom.EmbedMultipleConfs(mol, 1, settings)
        if not mol.GetNumConformers():
            return smiles, None
        ids = [c.GetId() for c in mol.GetConformers()]
        if rdForceFieldHelpers.MMFFHasAllMoleculeParams(mol):
            results = rdForceFieldHelpers.MMFFOptimizeMoleculeConfs(mol, maxIters=STEPS)
        elif rdForceFieldHelpers.UFFHasAllMoleculeParams(mol):
            results = rdForceFieldHelpers.UFFOptimizeMoleculeConfs(mol, maxIters=STEPS)
        else:
            results = [(0, 0.0)] * len(ids)
    except (RuntimeError, ValueError):
        return smiles, None
    best = min(zip(ids, results), key=lambda x: x[1][1] if x[1][0] >= 0 else float("inf"))[0]
    kept = Chem.Conformer(mol.GetConformer(best))
    mol.RemoveAllConformers()
    mol.AddConformer(kept, assignId=True)
    return smiles, mol.ToBinary()


class Shapes:
    """3D structures by SMILES. Those of `hose diversity --geometries` are used where there are any."""

    def __init__(self, own: Path, ready: Path | None) -> None:
        self.db = sqlite3.connect(own)
        self.db.execute("create table if not exists shapes (smiles text primary key, mol blob)")
        self.ready = sqlite3.connect(f"file:{ready}?mode=ro", uri=True) if ready else None

    def fill(self, structures: Iterable[str], jobs: int) -> None:
        known = {s for s, in self.db.execute("select smiles from shapes")}
        if self.ready:
            known |= {s for s, in self.ready.execute("select smiles from conformers where mol is not null")}
        missing = sorted(set(structures) - known)
        random.Random(SEED).shuffle(missing)  # large ones do not come all at once
        started = time.monotonic()
        with ProcessPoolExecutor(max(1, jobs), mp_context=get_context("spawn")) as pool:
            for n, row in enumerate(pool.map(shape, missing, chunksize=16) if missing else (), 1):
                self.db.execute("insert or replace into shapes values (?, ?)", row)
                if n % 1000 == 0 or n == len(missing):
                    self.db.commit()
                    print(f"3D structures of {n} of {len(missing)} compounds, {time.monotonic() - started:.0f} s", flush=True)

    def get(self, smiles: str) -> tuple[Chem.Mol, list[int]] | None:
        """The molecule, and for each of its heavy atoms the number in the SMILES."""
        if self.ready and (row := self.ready.execute("select mol, about from conformers where smiles = ? and mol is not null", (smiles,)).fetchone()):
            mol = Chem.Mol(row[0])  # of a salt this is the largest part
            return mol, json.loads(row[1])["atoms"]  # the first conformer is the lowest
        row = self.db.execute("select mol from shapes where smiles = ?", (smiles,)).fetchone()
        if not row or not row[0]:
            return None
        mol = Chem.Mol(row[0])
        return mol, list(range(mol.GetNumHeavyAtoms()))


COLUMNS = ("row", "origin", "skeleton", "nucleus", "atom", "shift", "solvent", "flag", "test", "smiles", "code_3d", "code_2d", "reference")


def read_shifts(database: Path, reference: dict[str, str]) -> list[dict]:
    """All assigned shifts, with the SMILES that their atoms are numbered by. `row` is their place in the table, `reference`
    has the SMILES of the entries of nmrshiftdb2."""
    db = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
    rows = [dict(zip(COLUMNS, row)) for row in db.execute(
        "select s.rowid, s.origin, s.skeleton, s.nucleus, s.atom, s.shift, s.solvent, s.flag, s.test, c.smiles, s.code_3d, s.code_2d, s.reference "
        "from shifts s left join compounds c on c.compound_id = s.compound_id order by s.rowid")]
    db.close()
    for s in rows:
        s["smiles"] = s["smiles"] or reference.get(s["reference"])
    if missing := sum(s["smiles"] is None for s in rows):
        raise UsageError(f"{missing} shifts of nmrshiftdb2 belong to entries that this file does not have: use the one that hose build used")
    return rows


class Packed:
    """All graphs and signals behind each other, in files that several trainings read at once."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.arrays = {p.stem: np.load(p, mmap_mode="r") for p in folder.glob("*.npy")}
        self.origins = json.loads((folder / "about.json").read_text(encoding="utf-8"))["origins"]

    def __getitem__(self, name: str) -> np.ndarray:
        return self.arrays[name]

    def examples(self, use: int) -> np.ndarray:
        """0 to learn from, 1 to follow the training with, 2 to test on."""
        return np.nonzero(self["use"] == use)[0]

    def batch(self, chosen: Iterable[int], keep: np.ndarray | None = None) -> tuple[Batch, np.ndarray]:
        """The examples as one graph of separate parts, and which signals are in it. `keep` marks the signals to use."""
        parts: dict[str, list[np.ndarray]] = defaultdict(list)
        rows, start = [], 0
        for example in chosen:
            g = self["graph"][example]
            atoms, pairs, signals = (slice(self[f"{name}_at"][n], self[f"{name}_at"][n + 1]) for name, n in (("atoms", g), ("pairs", g), ("signals", example)))
            wanted = np.arange(signals.start, signals.stop)
            if keep is not None:
                wanted = wanted[keep[wanted]]
            if not len(wanted):
                continue
            parts["atoms"].append(self["atoms"][atoms])
            parts["pairs"].append(self["pairs"][:, pairs].astype(np.int64) + start)
            for name in ("apart", "bond", "distance"):
                parts[name].append(self[name][pairs])
            parts["solvent"].append(np.full(atoms.stop - atoms.start, self["solvent"][example]))
            for n in wanted:
                own = self["members"][self["members_at"][n]:self["members_at"][n + 1]]
                parts["members"].append(own.astype(np.int64) + start)
                parts["signal"].append(np.full(len(own), len(rows)))
                rows.append(n)
            start += atoms.stop - atoms.start
        rows = np.array(rows, dtype=np.int64)

        def join(name: str, kind: torch.dtype, axis: int = 0) -> torch.Tensor:
            return torch.from_numpy(np.concatenate(parts[name], axis=axis)).to(kind)

        def of_signals(name: str, kind: torch.dtype) -> torch.Tensor:
            return torch.from_numpy(np.asarray(self[name][rows])).to(kind)

        return Batch(join("atoms", torch.float32), join("pairs", torch.int64, 1), join("apart", torch.int64), join("bond", torch.int64),
                     join("distance", torch.float32), join("solvent", torch.int64), join("members", torch.int64), join("signal", torch.int64),
                     of_signals("nucleus", torch.int64), of_signals("shift", torch.float32), of_signals("weight", torch.float32)), rows


_shapes: Shapes | None = None


def _open(own: Path, ready: Path | None) -> None:
    global _shapes
    RDLogger.DisableLog("rdApp.*")
    _shapes = Shapes(own, ready)


def _graph(smiles: str) -> tuple[Graph, dict[int, int]] | None:
    """The graph, and from the atom numbers of the SMILES to those of the graph."""
    found = _shapes.get(smiles)
    if not found:
        return None
    mol, numbers = found
    return graph(mol), {number: n for n, number in enumerate(numbers) if n < mol.GetNumHeavyAtoms()}


def validating(skeletons: Iterable[str]) -> set[str]:
    skeletons = sorted(set(skeletons))
    return set(random.Random(SEED).sample(skeletons, round(len(skeletons) * VALIDATION)))


def pack(shifts: list[dict], own: Path, ready: Path | None, folder: Path, jobs: int) -> None:
    """Write the arrays. Learned from are the signals outside the test group that contradict nothing, as in the judged lookup table."""
    used = [s for s in shifts if s["test"] == "tested" or not s["test"] and not s["flag"]]
    by_example: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for s in used:
        by_example[s["smiles"], s["solvent"] if s["solvent"] in SOLVENTS else ""].append(s)
    watch = validating(s["skeleton"] for s in used if not s["test"])
    by_smiles: dict[str, list[tuple[str, list[dict]]]] = defaultdict(list)
    for (smiles, solvent), signals in by_example.items():
        by_smiles[smiles].append((solvent, signals))

    parts: dict[str, list] = defaultdict(list)
    ends: dict[str, list[int]] = {name: [0] for name in ("atoms", "pairs", "signals", "members")}
    origins = sorted({s["origin"] for s in used})
    lost: Counter = Counter()
    structures = sorted(by_smiles)
    with ProcessPoolExecutor(max(1, jobs), mp_context=get_context("spawn"), initializer=_open, initargs=(own, ready)) as pool:
        graphs = 0
        for smiles, found in zip(structures, pool.map(_graph, structures, chunksize=32)):
            if not found:
                lost["without a 3D structure"] += sum(len(x) for _, x in by_smiles[smiles])
                continue
            g, numbers = found
            for name in FIELDS[:5]:
                parts[name].append(getattr(g, name).astype(np.float16) if name == "distance" else getattr(g, name))
            ends["atoms"].append(ends["atoms"][-1] + len(g.atoms))
            ends["pairs"].append(ends["pairs"][-1] + g.pairs.shape[1])
            for solvent, signals in by_smiles[smiles]:
                twice = Counter((s["atom"], s["nucleus"], bool(s["test"])) for s in signals)
                kept = 0
                for s in signals:
                    group = g.group[numbers[s["atom"]]] if s["atom"] in numbers else -2
                    heavy = np.nonzero((g.group == group) & (g.parent < 0))[0]
                    members = heavy if s["nucleus"] == NUCLEI[0] else np.nonzero(np.isin(g.parent, heavy))[0]
                    if not len(members):
                        lost["on an atom outside the largest part, or without hydrogen"] += 1
                        continue
                    parts["members"].append(members.astype(np.int16))
                    ends["members"].append(ends["members"][-1] + len(members))
                    for name, value in (("row", s["row"]), ("nucleus", NUCLEI.index(s["nucleus"])), ("shift", s["shift"]), ("origin", origins.index(s["origin"])),
                                        ("weight", (AUTOMATIC_WEIGHT if s["origin"] == "automatic" else 1.0) / twice[s["atom"], s["nucleus"], bool(s["test"])])):
                        parts[name].append(value)
                    kept += 1
                if kept:
                    parts["graph"].append(graphs)
                    parts["solvent"].append(SOLVENTS.index(solvent))
                    parts["use"].append(2 if signals[0]["test"] else int(signals[0]["skeleton"] in watch))
                    ends["signals"].append(ends["signals"][-1] + kept)
            graphs += 1
    folder.mkdir(parents=True, exist_ok=True)
    for name, values in parts.items():
        whole = np.concatenate(values, axis=1 if name == "pairs" else 0) if isinstance(values[0], np.ndarray) else np.array(values)
        np.save(folder / f"{name}.npy", whole)
    for name, places in ends.items():
        np.save(folder / f"{name}_at.npy", np.array(places))
    (folder / "about.json").write_text(json.dumps({"origins": origins, "lost": lost}), encoding="utf-8")
    print(f"{graphs} structures, {len(parts['graph'])} with a solvent each, {len(parts['row'])} signals; left out: {dict(lost)}", flush=True)
