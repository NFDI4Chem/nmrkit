"""List the molecular formula of every anonymised sample that has enough spectra for structure elucidation.

Structure elucidation usually starts from the spectra and the formula, but the anonymised copies hold no
formula. This list gives it by sample id, in formulas/index.csv, outside anonymised/. It holds no names,
structures, compound ids or sources, and does not say which samples are of the same compound.

Listed are samples with a clean anonymised copy, one compound, and at least level 1:

  1   1H, HSQC and HMBC
  2   the same and 13C
  3   the same and COSY
  4   the same and the CH, CH2 and CH3 groups: DEPT, APT or an edited HSQC

HMQC counts as HSQC. All spectra of a level are in the one sample. `bruker_level` is the level that its
Bruker data alone reach, 0 for none; `level` counts Varian, JEOL and JCAMP data too.

`formula` is the whole compound, without its charge and with deuterium as H. For salts and solvates
`largest_part` is the part that the spectra mostly show, and `heavy_atoms` counts that part. `note` says what to look at.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict

from app.modules.dataset.common import UsageError
from app.modules.dataset.stats import atoms, load_spectra
from app.modules.dataset.storage import connect
from app.modules.dataset.tables import read_table, table_bytes

TABLE = "formulas/index.csv"
COLUMNS = ["id", "formula", "largest_part", "heavy_atoms", "level", "bruker_level", "spectra", "note"]
LEVELS = [{"1H", "HSQC", "HMBC"}, {"13C"}, {"COSY"}, {"DEPT"}]  # what each level adds to the one before
ORDER = ["1H", "13C", "DEPT", "COSY", "HSQC", "HMBC"]
SAME_USE = {"HMQC": "HSQC", "APT": "DEPT"}
EDITED = re.compile(r"hsqc\w*ed|ed\w*hsqc|hsqcdept|hsqcad", re.I)  # hsqcedetgp and gHSQCAD show CH2 with the other sign
NOT_CARBON = re.compile("15N|19F|31P")  # such an HSQC or HMBC says nothing about the carbon skeleton


def shows(spectrum: dict) -> set[str]:
    """What a spectrum contributes to a level."""
    name = spectrum["experiment"]
    if name in {"HSQC", "HMQC", "HMBC"} and NOT_CARBON.search(spectrum["nuclei"]):
        return set()
    return {SAME_USE.get(name, name)} | ({"DEPT"} if name == "HSQC" and EDITED.search(spectrum["program"]) else set())


def level(there: set[str]) -> int:
    reached = 0
    for added in LEVELS:
        if not added <= there:
            break
        reached += 1
    return reached


def hill(content: Counter) -> str:
    """C, H, then the other elements by name; without carbon all by name."""
    first = [e for e in ("C", "H") if content["C"] and content[e]]
    return "".join(e + (str(content[e]) if content[e] > 1 else "") for e in first + sorted(set(content) - set(first)) if content[e])


def plain(formula: str) -> Counter:
    """The atoms of a formula, with deuterium and tritium as hydrogen."""
    content = atoms(formula)
    content["H"] += content.pop("D", 0) + content.pop("T", 0)
    return +content


def formula_of(compound: dict) -> tuple[str, str, str]:
    """Formula, largest part and note. Computed from the structure, because sources write formulas in many ways."""
    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    except ImportError as e:
        raise UsageError("formulas needs RDKit") from e
    RDLogger.DisableLog("rdApp.*")
    found = [m for m in (Chem.MolFromSmiles(compound["smiles"]) if compound["smiles"] else None,
                         Chem.MolFromInchi(compound["inchi"]) if compound["inchi"] else None) if m is not None]
    stated = plain(compound["formula"])
    if not found:
        return hill(stated), "", "formula as the source gives it, not checked against the structure" if stated else ""
    mol = found[0]
    content = plain(CalcMolFormula(mol))
    notes = []
    if content != (plain(CalcMolFormula(found[1])) if len(found) > 1 else stated):
        notes.append("the source's structure data disagree about the formula")
    if charge := Chem.GetFormalCharge(mol):
        notes.append(f"charge {charge:+d}")
    if any(a.GetAtomicNum() == 1 and a.GetIsotope() for a in mol.GetAtoms()) or re.search(r"D\d*(?![a-z])", compound["formula"]):
        notes.append("contains deuterium, given as H")
    parts = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
    largest = ""
    if len(parts) > 1:
        largest = hill(plain(CalcMolFormula(max(parts, key=lambda p: (p.GetNumHeavyAtoms(), CalcMolFormula(p))))))
        notes.append(f"{len(parts)} parts")
    return hill(content), largest, "; ".join(notes)


def list_formulas(index: list[dict], compounds: list[dict], links: list[dict], spectra: list[dict]) -> list[dict]:
    everything, bruker = defaultdict(set), defaultdict(set)
    for spectrum in spectra:
        everything[spectrum["id"]] |= shows(spectrum)
        if spectrum["format"] == "Bruker":
            bruker[spectrum["id"]] |= shows(spectrum)
    clean = {r["id"] for r in index if r["anonymised"] == "clean"}
    by_id = {c["compound_id"]: c for c in compounds}
    known: dict[str, tuple[str, str, str]] = {}
    rows = []
    for link in sorted(links, key=lambda x: x["sample_id"]):
        sid, cid = link["sample_id"], link["compound_id"]
        if sid not in clean or cid not in by_id or link["compounds_in_sample"] != "1" or not level(everything[sid]):
            continue
        if cid not in known:
            known[cid] = formula_of(by_id[cid])
        formula, largest, note = known[cid]
        if formula:
            rows.append({"id": sid, "formula": formula, "largest_part": largest,
                         "heavy_atoms": sum(n for e, n in atoms(largest or formula).items() if e != "H"), "level": level(everything[sid]),
                         "bruker_level": level(bruker[sid]), "spectra": ";".join(s for s in ORDER if s in everything[sid]), "note": note})
    return rows


def run(a, rules, s3=None) -> int:
    s3 = s3 or connect()
    index, compounds, links = [read_table(s3, a.bucket, f"original/{name}.csv")[0] for name in ("index", "compounds", "compound-samples")]
    if not index or not compounds:
        raise UsageError(f"{a.bucket} needs original/index.csv and original/compounds.csv; run import and compounds first")
    rows = list_formulas(index, compounds, links, load_spectra(s3, a.bucket, a.root, index))
    s3.put_object(Bucket=a.bucket, Key=TABLE, Body=table_bytes(rows, COLUMNS))
    print(f"{len(rows)} samples in {a.bucket}/{TABLE}")
    for n in range(1, len(LEVELS) + 1):
        print(f"  level {n} or higher: {sum(r['level'] >= n for r in rows)}, with Bruker data alone {sum(r['bruker_level'] >= n for r in rows)}")
    return 0
