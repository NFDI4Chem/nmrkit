"""LSD run from a list of atoms and correlations, and its structures ranked by predicted 13C shifts.

The model gives atoms and correlations as data, never as LSD commands: the file is written here, so numbers and syntax
cannot go wrong and nobody can pass commands to the solver.
"""

from __future__ import annotations

import math
import os
import re
import shutil
import sqlite3
import tempfile
import threading
from collections import Counter
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

from app.modules.elucidation.spectra import formula_of, unsaturation

RDLogger.DisableLog("rdApp.*")
MOST_ATOMS = 60  # of LSD
LONGEST_LIST = 5  # carbons that one HMBC peak may name in LSD
MOST_SOLUTIONS = 20000  # LSD stops there
MORE = (
    "Give phenyl and other certain aromatic rings in aromatic_rings, above all if carbons occur more than once. For equivalent carbons decide which copy sits where: "
    "the copies are interchangeable, so one correlation can name one copy. Add COSY pairs, certain bonds, and correlations of carbons without hydrogen.")
SYMBOLS = {("S", 4): "S4", ("S", 6): "S6", ("P", 5): "P5"}
SHOWN = 8
DETAILED = 3
LEAST = 1.0  # ppm; the table is not surer than this
FAR = 3.5  # ppm; such a carbon marks the doubtful part of a structure
BONDS = {"C": 4, "N": 3, "O": 2, "S": 2, "P": 3, "F": 1, "Cl": 1, "Br": 1, "I": 1}
MONOVALENT = {"F", "Cl", "Br", "I"}


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CarbonAtom(Strict):
    ppm: float = Field(ge=-20, le=250, description="measured 13C shift")
    h: int = Field(ge=0, le=4, description="hydrogens on this carbon")
    hyb: Literal[1, 2, 3] = Field(description="3 = sp3, 2 = sp2 (one double bond, also aromatic), 1 = sp")


class OtherAtom(Strict):
    element: Literal["N", "O", "S", "P", "F", "Cl", "Br", "I"]
    h: int = Field(default=0, ge=0, le=3)
    hyb: Literal[1, 2, 3] = Field(default=3, description="2 for the O of C=O, for N in C=N or in an aromatic ring without H; else 3")
    charge: Literal[-1, 0, 1] = Field(default=0, description="a nitro group is N with hyb 2 and charge 1, one O with hyb 2, one O with hyb 3 and charge -1")
    valence: Literal[4, 5, 6] | None = Field(default=None, description="only if not the usual one: S 4 (sulfoxide, hyb 2) or 6 (sulfone, hyb 1), P 5 (hyb 2)")


class Correlation(Strict):
    carbons: Annotated[list[int], Field(min_length=1, max_length=4)] = Field(description="the carbon that the peak shows; several if it may be any one of them")
    proton_on: int = Field(description="number of the atom that carries the proton")


class Problem(Strict):
    formula: str = Field(max_length=60)
    carbons: list[CarbonAtom] = Field(min_length=1, max_length=MOST_ATOMS, description="one entry per carbon of the formula, equivalent carbons repeated; numbered 1, 2, ... in this order; give equivalent carbons exactly the same shift")
    others: list[OtherAtom] = Field(default=[], max_length=MOST_ATOMS, description="all other atoms except H, numbered on after the carbons")
    hmbc: list[Correlation] = Field(default=[], max_length=80)
    cosy: list[tuple[int, int]] = Field(default=[], max_length=20, description="pairs of carbons whose protons couple over three bonds, so the carbons are bonded")
    bonds: list[tuple[int, int]] = Field(default=[], max_length=60, description="bonds that are certain")
    aromatic_rings: list[Annotated[list[int], Field(min_length=5, max_length=6)]] = Field(
        default=[], max_length=8, description="aromatic rings that are certain, "
        "each as its atoms in order around the ring. A phenyl is [ipso, ortho, meta, para, meta, ortho]. Needed for two or more equal phenyl groups, or LSD does not finish.")
    long_range_allowed: int = Field(default=0, ge=0, le=3, description="how many HMBC peaks LSD may ignore as longer than 3 bonds")
    ring_neighbours: bool = Field(default=True, description="if two aromatic CH shifts occur twice each, take them as neighbours in a phenyl or para-substituted ring")
    small_rings: bool = Field(default=False, description="allow rings of three and four atoms")


def problems_of(p: Problem) -> list[str]:
    """What is wrong with the atoms and correlations, in words that say how to correct it."""
    said = []
    atoms = [("C", c.h, c.hyb) for c in p.carbons] + [(o.element, o.h, o.hyb) for o in p.others]
    want = formula_of(p.formula)
    have = Counter(e for e, _, _ in atoms) + Counter({"H": sum(h for _, h, _ in atoms)})
    for element in sorted(set(want) | set(have)):
        if want.get(element, 0) != have.get(element, 0):
            said.append(f"the formula has {want.get(element, 0)} {element}, the atoms have {have.get(element, 0)}"
                        + (". Equivalent carbons need one entry each; OH and NH hydrogens belong on O and N." if element in "CH" else ""))
    if len(atoms) > MOST_ATOMS:
        said.append(f"LSD takes at most {MOST_ATOMS} atoms besides hydrogen, these are {len(atoms)}")
    ends = sum({2: 1, 1: 2}.get(hyb, 0) for _, _, hyb in atoms)
    if ends % 2:
        said.append("the atoms with double bonds do not come in pairs. A C=O makes both C and O hyb 2.")
    elif ends / 2 > unsaturation(want) + sum((o.valence - BONDS[o.element]) / 2 for o in p.others if o.valence):
        said.append(f"these atoms hold {ends // 2} double bonds, the formula allows {unsaturation(want):g} rings plus double bonds")
    for n, (element, h, hyb) in enumerate(atoms, 1):
        other = p.others[n - 1 - len(p.carbons)] if n > len(p.carbons) else None
        if other and other.valence and (element, other.valence) not in SYMBOLS:
            said.append(f"atom {n}: {element} with valence {other.valence} is not possible here")
            continue
        bonds = (other.valence or BONDS[element] + other.charge) if other else 4
        if h > bonds - {3: 0, 2: 2, 1: 3}[hyb] or element in MONOVALENT and (h or hyb != 3):
            said.append(f"atom {n} ({element}, h {h}, hyb {hyb}) has too many bonds")
    if sum(o.charge for o in p.others):
        said.append("the charges do not add up to zero")
    known = range(1, len(atoms) + 1)
    for c in p.hmbc:
        numbers = [*c.carbons, c.proton_on]
        if any(n not in known for n in numbers):
            said.append(f"HMBC {c.carbons} from {c.proton_on}: there is no such atom")
        elif not atoms[c.proton_on - 1][1]:
            said.append(f"HMBC {c.carbons} from {c.proton_on}: atom {c.proton_on} has no hydrogen")
        elif c.proton_on in c.carbons:
            said.append(f"HMBC {c.carbons} from {c.proton_on}: a proton does not show its own carbon")
    for name, pairs in (("COSY", p.cosy), ("bond", p.bonds)):
        for a, b in pairs:
            if a not in known or b not in known or a == b:
                said.append(f"{name} {a}-{b}: there is no such pair")
            elif name == "COSY" and not (atoms[a - 1][1] and atoms[b - 1][1]):
                said.append(f"COSY {a}-{b}: both atoms need a hydrogen")
    inside: set[int] = set()
    for ring in p.aromatic_rings:
        if any(n not in known for n in ring) or len(set(ring)) < len(ring):
            said.append(f"ring {ring}: there is no such atom, or one is named twice")
        elif len(ring) == 6 and any(atoms[n - 1][2] != 2 for n in ring):
            said.append(f"ring {ring}: all six atoms need hyb 2")
        elif shared := inside & set(ring):
            if len(shared) > 2:
                said.append(f"ring {ring}: it shares more than two atoms with another ring")
        inside |= set(ring)
    return said


def ring_pairs(p: Problem) -> list[tuple[int, int]]:
    """Neighbours in a phenyl or para-substituted ring: two kinds of aromatic CH with two copies each, one of each kind side by side.

    Without this LSD tries every way to spread the copies, thousands of times the same structure.
    """
    if not p.ring_neighbours:
        return []
    given = {n for ring in p.aromatic_rings for n in ring}
    copies: dict[float, list[int]] = {}
    for n, c in enumerate(p.carbons, 1):
        if c.h == 1 and c.hyb == 2 and 100 <= c.ppm <= 165 and n not in given:
            copies.setdefault(c.ppm, []).append(n)
    twos = [numbers for numbers in copies.values() if len(numbers) == 2]
    return [(a, b) for one, other in zip(twos[::2], twos[1::2]) for a, b in zip(one, reversed(other))] if len(twos) == 2 else []


def lsd_file(p: Problem) -> str:
    offset = len(p.carbons)
    lines = [f"MULT {n} C {c.hyb} {c.h} ; {c.ppm:.2f}" for n, c in enumerate(p.carbons, 1)]
    lines += [f"MULT {offset + n} {SYMBOLS.get((o.element, o.valence), o.element)} {o.hyb} {o.h}{f' {o.charge}' if o.charge else ''}" for n, o in enumerate(p.others, 1)]
    with_h = [n for n, c in enumerate(p.carbons, 1) if c.h] + sorted({c.proton_on for c in p.hmbc if c.proton_on > offset}
                                                                     | {n for pair in p.cosy for n in pair if n > offset})
    lines += [f"HSQC {n} {n}" for n in with_h]
    for c in p.hmbc:
        carbons = sorted(set(c.carbons))
        lines.append(f"HMBC {carbons[0] if len(carbons) == 1 else '(' + ' '.join(map(str, carbons)) + ')'} {c.proton_on}")
    pairs = ring_pairs(p)
    lines += [f"COSY {a} {b} 3 3" for a, b in pairs]
    ring = {n for pair in pairs for n in pair}  # their COSY pair is already there; with other copies it would close a wrong ring
    lines += [f"COSY {a} {b}" for a, b in dict.fromkeys(tuple(sorted(x)) for x in p.cosy) if not {a, b} <= ring]
    lines += [f"BOND {a} {b}" for a, b in dict.fromkeys(tuple(sorted(x)) for x in [*p.bonds, *(x for ring in p.aromatic_rings for x in zip(ring, ring[1:] + ring[:1]))])]
    if not p.small_rings:
        lines += ['DEFF F1 "ring3"', 'DEFF F2 "ring4"', 'FEXP "NOT F1 AND NOT F2"']
    if p.long_range_allowed:
        lines.append(f"ELIM {p.long_range_allowed} 0")
    return "\n".join([*lines, "DUPL 1", f"MAXS {MOST_SOLUTIONS}"]) + "\n"


def solutions(sol: Path, p: Problem) -> Iterator[Chem.Mol]:
    """The molecules in LSD's result file; atom n - 1 of each is atom n of the problem.

    Not AILSA's parser, which leaves out charges, so that no nitro compound could be ranked.
    """
    atoms = [("C", c.h, 0) for c in p.carbons] + [(o.element, o.h, o.charge) for o in p.others]
    empty = Chem.RWMol()
    for element, h, charge in atoms:
        atom = Chem.Atom(element)
        atom.SetNumExplicitHs(h)
        atom.SetNoImplicit(True)
        atom.SetFormalCharge(charge)
        empty.AddAtom(atom)
    lines = iter(sol.read_text(errors="replace").splitlines())
    for line in lines:
        if not re.fullmatch(rf"\s*{len(atoms)}\s+\d+\s*", line):
            continue
        mol = Chem.RWMol(empty)
        for a in range(len(atoms)):
            fields = [int(x) for x in next(lines).split()[7:]]  # after element, valence and so on: neighbour, bond order, ...
            for b, order in zip(fields[::2], fields[1::2]):
                if b > a + 1:
                    mol.AddBond(a, b - 1, {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE, 3: Chem.BondType.TRIPLE}[order])
        if Chem.SanitizeMol(mol, catchErrors=True) == Chem.SanitizeFlags.SANITIZE_NONE:
            yield mol.GetMol()


def misfit(errors: list[tuple[float, float]]) -> float:
    """Sum over the carbons, from (error, usual error); one far-off carbon counts, but not without limit.

    It is the negative log likelihood of Student's t with 3 degrees, without its constant. The logarithm of the usual
    error belongs to it: else vague predictions, for strange structures, would fit everything.
    """
    return sum(2 * math.log1p((e / s) ** 2 / 3) + math.log(s) for e, s in errors)


def ranked(mols: Iterable[Chem.Mol], p: Problem, predictor) -> list[dict]:
    """Each different structure once, with its best assignment, best first."""
    best: dict[str, dict] = {}
    predicted: dict[str, list] = {}
    for mol in mols:
        smiles = Chem.MolToSmiles(mol)
        order = [int(n) for n in mol.GetProp("_smilesAtomOutputOrder").strip("[],").split(",") if n]
        if smiles not in predicted:
            shifts = predictor.shifts(mol)
            predicted[smiles] = [shifts.get(n) for n in order]
        rows = [{"atom": n + 1, "measured": p.carbons[n].ppm, "predicted": s["shift"], "usual": s["usual"]}
                for n, s in zip(order, predicted[smiles]) if n < len(p.carbons) and s]
        missing = len(p.carbons) - len(rows)  # no prediction counts like a vague one
        score = misfit([(r["predicted"] - r["measured"], r["usual"]) for r in rows] + [(10, 10)] * missing)
        if smiles not in best or score < best[smiles]["misfit"]:
            best[smiles] = {"smiles": smiles, "misfit": score, "rows": rows, "missing": missing, "numbers": [n + 1 for n in order]}
    return sorted(best.values(), key=lambda b: b["misfit"])


def compared(rows: list[dict]) -> dict:
    """Mean error and the carbons that are far off."""
    errors = [abs(r["predicted"] - r["measured"]) for r in rows]
    return {"mean_error": round(sum(errors) / len(errors), 2) if errors else None, "largest_error": round(max(errors), 1) if errors else None,
            "off": [{"atom": r["atom"], "measured": r["measured"], "predicted": round(r["predicted"], 1)} for r, e in zip(rows, errors) if e >= max(FAR, 2 * r["usual"])]}


class TablePredictor:
    """Shifts from the table of `hose cumulative`, within this process."""

    def __init__(self, table: Path) -> None:
        from app.modules.hose import codes
        from app.modules.hose.cumulative import CumulativeTable

        self.codes = codes
        self.lock = threading.Lock()  # one SQLite connection and one set of Java objects
        jars = os.environ.get("NMRKIT_HOSE_JARS")
        if not jars:
            from app.modules.quickcheck.predictor import programs
        codes._start(sorted(map(str, Path(jars).glob("*.jar"))) if jars else [str(f) for f in programs("13C")])
        self.table = CumulativeTable(sqlite3.connect(f"file:{table}?mode=ro", uri=True, check_same_thread=False))

    def shifts(self, mol: Chem.Mol, nucleus: str = "13C") -> dict[int, dict]:
        """Atom number in `mol` to its predicted shift."""
        smiles = Chem.MolToSmiles(mol)
        order = [int(n) for n in mol.GetProp("_smilesAtomOutputOrder").strip("[],").split(",") if n]
        with self.lock:
            try:
                made = self.codes._codes(smiles)
            except Exception:  # the generator refuses a few structures
                return {}
            found = {order[n]: self.table.predict(nucleus, pair) for n, pair in made.items()}
        # `within` holds 9 of 10 errors
        return {n: {"shift": s.shift, "usual": max(LEAST, (s.within or 15) / 1.645), "spheres": s.spheres, "compounds": s.compounds} for n, s in found.items() if s}


def phenyl_guesses(p: Problem) -> list[Problem]:
    """The same problem with its carbons put into phenyl rings, if their number allows that.

    For k phenyls: k carbons without hydrogen, twice 2k aromatic CH and k more, equal ones with equal shifts. Which of the
    2k are ortho is not known, so there are two guesses for each kind of carbon without hydrogen. A correlation then names
    all copies of its carbon, because the copies of the input were numbered without the rings. Where these are more than LSD
    takes, the correlation is left out: that allows more structures, never fewer.
    """
    if p.aromatic_rings:
        return []
    kinds: dict[tuple, list[int]] = {}
    for n, c in enumerate(p.carbons, 1):
        if c.hyb == 2 and c.h < 2 and 100 <= c.ppm <= 165:
            kinds.setdefault((c.ppm, c.h), []).append(n)
    ch = [numbers for (_, h), numbers in kinds.items() if h]
    if len(ch) != 3:
        return []
    ch.sort(key=len)
    k = len(ch[0])
    if [len(x) for x in ch] != [k, 2 * k, 2 * k]:
        return []
    of = {n: numbers for numbers in kinds.values() for n in numbers}
    hmbc = [c.model_copy(update={"carbons": sorted({x for n in c.carbons for x in of.get(n, [n])} - {c.proton_on})}) for c in p.hmbc]
    guesses = []
    for (_, h), ipso in kinds.items():
        if h or len(ipso) != k:
            continue
        for ortho, meta in (ch[1:], ch[:0:-1]):
            rings = [[ipso[i], ortho[2 * i], meta[2 * i], ch[0][i], meta[2 * i + 1], ortho[2 * i + 1]] for i in range(k)]
            guesses.append(p.model_copy(update={"aromatic_rings": rings, "hmbc": [c for c in hmbc if 0 < len(c.carbons) <= LONGEST_LIST]}))
    return guesses


def generated(p: Problem, seconds: float) -> tuple[str, int, list[Chem.Mol]]:
    """Runs LSD: how it ended ("solved", "no structure", "too many", "timeout", else what it refused), the count, and the molecules."""
    from ailsa.lsd.runner import LSDRunner

    folder = Path(tempfile.mkdtemp(prefix="elucidation-"))
    try:
        file = folder / "problem.lsd"
        file.write_text(lsd_file(p))
        run = LSDRunner().run_file(file, timeout=max(1, int(seconds)))
        if run.outcome in ("error", "not_run", "blocked"):
            return f"LSD refused the input: {run.error_line or run.outcome}", 0, []
        if run.outcome == "timeout":
            return "timeout", 0, []
        if not run.solution_count:
            return "no structure", 0, []
        if run.solution_count >= MOST_SOLUTIONS:
            return "too many", run.solution_count, []
        return "solved", run.solution_count, list(solutions(file.with_suffix(".sol"), p))
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def solve(p: Problem, predictor, seconds: int = 60, details: list[dict] | None = None) -> dict:
    """Checks, runs LSD and ranks. The answer always says what to do next if there are no structures or too many.
    `details` receives the structures of the answer with all shifts, which would be too long for an assistant."""
    if said := problems_of(p):
        return {"status": "not run", "problems": said}
    guesses = phenyl_guesses(p)
    several = any(len(g.aromatic_rings) > 1 for g in guesses)  # hopeless without the rings, so the time is for the guesses
    end, count, mols = ("too many", 0, []) if several else generated(p, seconds)
    assumed = None
    if guesses and end in ("too many", "timeout"):
        found = [generated(g, seconds / len(guesses)) for g in guesses]
        if any(e == "solved" for e, _, _ in found):
            end, count, mols = "solved", sum(n for _, n, _ in found), [m for _, _, ms in found for m in ms]
            assumed = f"{len(guesses[0].aromatic_rings)} phenyl ring(s), because LSD does not finish without this"
            if any(e in ("too many", "timeout") for e, _, _ in found):
                assumed += "; one way to place their carbons did not finish"
        elif several and all(e == "no structure" for e, _, _ in found):
            end, count, mols = generated(p, seconds)
    counted: dict = {"assignments_found": count}
    if end == "timeout":
        return {"status": "too many", "next": f"LSD did not finish in {seconds} s. " + MORE}
    if end == "too many":
        return {"status": "too many", **counted, "next": "Too many to rank. " + MORE}
    if end == "no structure":
        return {"status": "no structure", **counted, "next": "Two statements contradict each other. Leave out the correlations added last, or keep only HMBC peaks of height 20, then 30 or more; "
                "check hydrogens and hybridisation of doubtful atoms; if all peaks are certain, raise long_range_allowed by one."}
    if end != "solved":
        return {"status": "not run", "problems": [end]}
    best = ranked(mols, p, predictor)
    if details is not None:
        details.extend(best[:SHOWN])
    shown = []
    for rank, c in enumerate(best[:SHOWN], 1):
        one = {"rank": rank, "smiles": c["smiles"], "misfit": round(c["misfit"], 1), **compared(c["rows"])}
        if c["missing"]:
            one["carbons_without_prediction"] = c["missing"]
        if rank > DETAILED:
            del one["off"]
        shown.append(one)
    if assumed:
        counted["assumed"] = assumed
    elif pairs := ring_pairs(p):
        counted["taken_as_neighbours_in_a_ring"] = pairs
    return {"status": "solved", **counted, "different_structures": len(best), "structures": shown}


def check(smiles: str, peaks: list[float], predictor) -> dict:
    """Predicted against measured shifts of one structure; equivalent carbons share a peak."""
    mol = Chem.MolFromSmiles(smiles)
    if not mol:
        return {"problem": "this SMILES cannot be read"}
    shifts = predictor.shifts(mol)
    classes = list(Chem.CanonicalRankAtoms(mol, breakTies=False, includeChirality=False))
    groups: dict[int, list[int]] = {}
    for a in mol.GetAtoms():
        if a.GetSymbol() == "C":
            groups.setdefault(classes[a.GetIdx()], []).append(a.GetIdx())
    known = sorted((shifts[g[0]]["shift"], g, shifts[g[0]]) for g in groups.values() if g[0] in shifts)
    out: dict = {"smiles": Chem.MolToSmiles(mol), "formula": rdMolDescriptors.CalcMolFormula(mol), "different_carbons": len(groups), "peaks": len(peaks)}
    if not peaks:
        return out | {"carbons": [{"atoms": g, "predicted": round(s, 1), "usual_error": round(x["usual"], 1), "spheres": x["spheres"], "compounds": x["compounds"]} for s, g, x in known]}
    # each peak to at most one kind of carbon, the total misfit as small as possible
    from scipy.optimize import linear_sum_assignment

    cost = [[misfit([(s - ppm, x["usual"])]) for ppm in peaks] for s, _, x in known]
    rows = []
    for a, b in zip(*linear_sum_assignment(cost)) if cost else ():
        s, g, x = known[a]
        rows.append({"atom": g[0], "atoms": g, "measured": peaks[b], "predicted": round(s, 1), "usual": x["usual"], "spheres": x["spheres"]})
    out |= compared(rows)
    out["carbons"] = [{"atoms": r["atoms"], "measured": r["measured"], "predicted": r["predicted"], "usual_error": round(r["usual"], 1), "spheres": r["spheres"]} for r in rows]
    if len(peaks) != len(groups):
        out["note"] = f"{len(groups)} different carbons but {len(peaks)} peaks; two carbons can share a line, but more peaks than carbons speak against the structure"
    return out
