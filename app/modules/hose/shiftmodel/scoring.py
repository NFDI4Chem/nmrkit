"""Mean errors on the test lists: every training, the average of a name's trainings, CSP5, the lookup table, and both joined.

The lookup table and CSP5 are taken from the reports of the quick check, which leave out the tested compound and its papers.
All methods are compared on the same lists. Intervals: 95%, if other compounds had been drawn.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from app.modules.hose.shiftmodel.entries import NUCLEI, VOCABULARY
from app.modules.hose.shiftmodel.lists import distances
from app.modules.hose.shiftmodel.training import Data, Plan, Shapes, average_over_conformers, load, network

DRAWS = 4000
REPORTED = {"lookup table": "table", "CSP5 (quick check)": "csp5", "table and CSP5": "predicted"}
CSP5 = "CSP5"
LARGE = {"13C": 3.0, "1H": 0.5}  # ppm


def from_reports(folder: Path, test) -> dict[str, dict[int, list[float]]]:
    """By method and row of the test: the shifts of all signals, if all have one."""
    found: dict[str, dict[int, list[float]]] = defaultdict(dict)
    for row in test.itertuples():
        file = folder / f"{row.compound_id}.json"
        sample = next((s for s in json.loads(file.read_text(encoding="utf-8"))["samples"] if s["sample_id"] == row.reference), {}) if file.exists() else {}
        signals = (sample.get(row.nucleus) or {}).get("signals") or []
        if len(signals) == len(row.atoms):  # the test compares lists, so the order does not matter
            for method, key in REPORTED.items():
                if all(s.get(key) is not None for s in signals):
                    found[method][row.Index] = [s[key] for s in signals]
    return found


def several_stereocentres(smiles: str) -> bool:
    from rdkit.Chem import FindMolChiralCenters, MolFromSmiles

    return len(FindMolChiralCenters(MolFromSmiles(smiles), includeUnassigned=True, useLegacyImplementation=False)) >= 2


def interval(better: list[np.ndarray], other: list[np.ndarray], groups: list[str]) -> list[float]:
    """better - other: mean and 95% range. Lists of one group (a compound or a paper) stay together."""
    _, place = np.unique(groups, return_inverse=True)
    sums = np.bincount(place, [float((b - o).sum()) for b, o in zip(better, other)])
    sizes = np.bincount(place, [len(b) for b in better])
    draws = np.random.default_rng(0).integers(len(sums), size=(DRAWS, len(sums)))
    means = sums[draws].sum(1) / sizes[draws].sum(1)
    return [round(float(v), 4) for v in (sums.sum() / sizes.sum(), *np.quantile(means, (0.025, 0.975)))]


def test(root: Path, jobs: int, device: str | None = None, folder: str = "shapes", names: list[str] | None = None, nuclei: tuple[str, ...] = NUCLEI) -> dict:
    import pandas as pd
    import torch

    torch.set_num_threads(jobs)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    table, shapes, results = pd.read_parquet(root / "test.parquet"), Shapes(root / folder), {}
    table = table[table.smiles.isin(shapes.place) & table.nucleus.isin(nuclei)].reset_index(drop=True)
    for nucleus, part in table.groupby("nucleus"):
        rows = part.index.to_numpy()
        data = Data(table, shapes, nucleus)
        methods = from_reports(root / "reports", part)
        published = Plan(nucleus, "csp5", 0, 0, 0.0)
        models = {CSP5: (network(published).to(device), published)}
        models |= {f.parent.name: load(f, device) for f in sorted((root / "runs").glob(f"*-{nucleus}-*/model.pt")) if not names or f.parent.name.rsplit("-", 2)[0] in names}
        for name, (model, plan) in models.items():
            found = average_over_conformers(model, data, np.arange(len(data)), plan, device)
            methods[name] = {int(rows[n]): shifts.tolist() for n, shifts in found.items()}
        seeds = defaultdict(list)
        for name in methods:
            if name.count("-") >= 2 and nucleus in name:
                seeds[name.rsplit("-", 2)[0]].append(name)
        for name, many in seeds.items():
            methods[f"{name}, {len(many)} averaged"] = {r: np.mean([methods[m][r] for m in many], axis=0).tolist() for r in methods[many[0]]}
        common = sorted(set.intersection(*(set(m) for m in methods.values())))
        skeletons = [part.skeleton[r] for r in common]
        groups = [part.reference[r].split("#")[0] if part.origin[r] == "paper" else part.skeleton[r] for r in common]
        several = np.array([several_stereocentres(part.smiles[r]) for r in common])
        off = {name: [distances(found[r], part.shifts[r], nucleus) for r in common] for name, found in methods.items()}
        results[nucleus] = {"lists": len(common), "compounds": len(set(skeletons)), "signals": sum(map(len, off[CSP5])), "methods": {}}
        for name, many in sorted(off.items(), key=lambda x: np.concatenate(x[1]).mean()):
            every = np.concatenate(many)
            results[nucleus]["methods"][name] = {
                "mean": round(float(every.mean()), 4),
                "median": round(float(np.median(every)), 4),
                "share far off": round(float((every > LARGE[nucleus]).mean()), 4),
                "minus CSP5": interval(many, off[CSP5], groups),
            }
            results[nucleus]["methods"][name]["by stereocentres"] = {
                label: {"lists": len(these), "mean": round(float(np.concatenate([many[n] for n in these]).mean()), 4),
                        "minus CSP5": interval([many[n] for n in these], [off[CSP5][n] for n in these], [groups[n] for n in these])}
                for label, these in (("0 or 1", np.flatnonzero(~several)), ("2 or more", np.flatnonzero(several))) if len(these)}
            by_solvent = {}
            for solvent in sorted({int(part.solvent[r]) for r in common}):
                these = [n for n, r in enumerate(common) if part.solvent[r] == solvent]
                if len(these) >= 20:
                    by_solvent[VOCABULARY[solvent]] = {"lists": len(these), "mean": round(float(np.concatenate([many[n] for n in these]).mean()), 4)}
            results[nucleus]["methods"][name]["by solvent"] = by_solvent
            print(f"{nucleus} {name:34} mean {every.mean():.4f}, median {np.median(every):.4f} ppm; against CSP5 {results[nucleus]['methods'][name]['minus CSP5']}", flush=True)
    return results
