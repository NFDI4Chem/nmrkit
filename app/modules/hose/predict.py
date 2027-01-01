"""Predict the 13C and 1H shifts of a structure from the lookup table.

These are predictions, never measured data: they must not be stored among the spectra of the dataset.
"""

from __future__ import annotations

import json
import os
import sqlite3
from collections import defaultdict
from pathlib import Path
from statistics import mean

from rdkit import Chem

from app.modules.dataset.common import UsageError
from app.modules.hose import combined
from app.modules.hose.averaged import networks
from app.modules.hose.codes import KINDS, MAX_ATOMS, cut, hybridisation, make_codes
from app.modules.hose.cumulative import CUMULATIVE, CumulativeTable
from app.modules.hose.structures import number
from app.modules.hose.table import NUCLEI, StoredTable

MULTIPLICITY = "sdtq"  # of a carbon with 0 to 3 hydrogens
ROUGH = 3  # with this many spheres or fewer, a shift is only a rough guide


def spectrum(smiles: str, table: StoredTable | CumulativeTable, weights: combined.Weights | None = None, solvent: str = "") -> dict:
    """The predicted signals, one for each group of equivalent carbons.

    With `weights` the shift is that of the networks (averaged.py), and its range is learned from how far the table is away. The shift
    of the table is given too, and `far` where they disagree. The table is not mixed in: on compounds that are new to both, this made
    the error 7% larger.
    """
    mol = Chem.MolFromSmiles(smiles)
    numbered = number(mol) if mol is not None else None
    if not numbered or numbered[0].mol.GetNumAtoms() > MAX_ATOMS:
        raise UsageError(f"cannot read this structure, or it has more than {MAX_ATOMS} atoms: {smiles}")
    structure = numbered[0]
    (_, codes), = make_codes([("", structure.smiles)], 1)
    if "error" in codes:
        raise UsageError(f"no HOSE codes for {smiles}: {codes['error']}")
    groups = defaultdict(list)
    for atom in codes:
        groups[structure.groups[atom]].append(atom)
    network = combined.expected(structure.smiles, solvent) if weights else {}
    signals: dict[str, list[dict]] = {n: [] for n in NUCLEI}
    for atoms in groups.values():
        hydrogens = structure.mol.GetAtomWithIdx(atoms[0]).GetTotalNumHs()
        for nucleus in NUCLEI if hydrogens else NUCLEI[:1]:
            if p := table.predict(nucleus, codes[atoms[0]]):
                signals[nucleus].append({
                    "shift": p.shift, "within": p.within, "low": p.low, "high": p.high, "q1": round(p.q1, 3), "q3": round(p.q3, 3),
                    "atoms": atoms, "spheres": p.spheres, "code": p.kind,
                    "hose": cut(codes[atoms[0]][KINDS.index(p.kind)], p.spheres), "compounds": p.compounds,
                    "origin": p.origin, "origins": p.origins, "rough": p.spheres <= ROUGH,
                    **({"multiplicity": MULTIPLICITY[min(hydrogens, 3)], "hybridisation": hybridisation(codes[atoms[0]][KINDS.index("2D")])} if nucleus == "13C" else {"hydrogens": hydrogens * len(atoms)})})
                if nucleus == "1H" and isinstance(table, CumulativeTable) and (split := table.multiplet(codes[atoms[0]])):
                    signals[nucleus][-1]["multiplet"] = split._asdict()
                if values := [network[nucleus][a] for a in atoms if a in network.get(nucleus, {})]:
                    expected = mean(values)
                    signals[nucleus][-1].update(shift=round(expected, 3), within=weights.within(nucleus, p, expected), table_shift=p.shift,
                                                csp5_shift=round(expected, 3), far=abs(p.shift - expected) > combined.FAR[nucleus])
    return {"predicted": True, "method": "neural network and HOSE code lookup" if network else "HOSE code lookup", "table": table.basis,
            "networks": networks() if network else {}, "smiles": structure.smiles,
            "signals": {n: sorted(s, key=lambda x: -x["shift"]) for n, s in signals.items()}}


def predict(a, rules, s3=None) -> int:
    if not Path(a.database).is_file():
        raise UsageError(f"{a.database} does not exist: run hose build, or unpack hose/corpus.sqlt.gz from the bucket")
    db = sqlite3.connect(f"file:{os.path.abspath(a.database)}?mode=ro", uri=True)
    found = {name for name, in db.execute("select name from sqlite_master where type = 'table'")}
    basis = a.table or (CUMULATIVE if CUMULATIVE in found else "all")
    if (CUMULATIVE if basis == CUMULATIVE else "lookup") not in found:
        raise UsageError(f"{a.database} has no table for {basis}: cumulative is in cumulative.sqlt, the others are in corpus.sqlt")
    weights = combined.Weights.read(db) if a.csp5 and basis == CUMULATIVE else None
    if a.csp5 and not weights:
        raise UsageError("--csp5 needs a cumulative.sqlt with weights: run hose cumulative in the folder of hose build --csp5")
    result = spectrum(a.smiles, CumulativeTable(db) if basis == CUMULATIVE else StoredTable(db, basis), weights, a.solvent)
    if a.json:
        print(json.dumps(result, indent=1))
        return 0
    print(f"PREDICTED, not measured. Atoms count from 0 in {result['smiles']}")
    for nucleus, signals in result["signals"].items():
        for s in signals:
            both = f"; table {s['table_shift']:.2f}, network {s['csp5_shift']:.2f}{', FAR APART' if s['far'] else ''}" if "csp5_shift" in s else ""
            give = f" ± {s['within']:.2f}" if s["within"] is not None else ""
            print(f"{nucleus:4}{s['shift']:9.2f}{give}  {s['low']:.2f} to {s['high']:.2f}, {s['compounds']} compounds, {s['spheres']} spheres {s['code']}"
                  f"{', rough' if s['rough'] else ''}{', from predicted COCONUT shifts' if s['origin'] == 'coconut' else ''}; atoms {', '.join(map(str, s['atoms']))}{both}"
                  + (f"; {m['pattern']} ({m['share']:.0%} of {m['compounds']})" + (f", J {', '.join(f'{j:.1f}' for j in m['couplings'])} Hz" if m["couplings"] else "")
                     if (m := s.get("multiplet")) else ""))
    return 0
