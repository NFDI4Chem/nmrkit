"""List the molecular formula of every anonymised sample that has enough spectra for structure elucidation.

Structure elucidation usually starts from the spectra and the formula, but the anonymised copies hold no
formula. This list gives it by sample id, in formulas/index.csv, outside anonymised/. It holds no names,
structures, compound ids or sources, and does not say which samples are of the same compound.

Listed are samples with a clean anonymised copy, one compound, and an HSQC (or HMQC) and an HMBC spectrum.
`usable` is "yes" for those that meet the rules by which the benchmark of Ailsa was chosen (Nainala et al.
2026, https://doi.org/10.26434/chemrxiv.15014849/v1); `missing` says what the others lack. Raw Bruker data
count too, because they can be processed, for example with NMRPipe; `raw_only` names the spectra for which the
sample holds no processed data. The rules are:

  - Bruker data, all in the one sample
  - HSQC or HMQC, and HMBC
  - a 13C spectrum that shows all carbons: 13C, UDEFT, DEPTQ, APT or JMOD, but not DEPT
  - the CH, CH2 and CH3 groups: DEPT, DEPTQ, APT, JMOD or an edited HSQC
  - only C, H, N, O, P, F, Cl, Br and I, and fewer than 40 heavy atoms
  - a single compound, so no salts or solvates

Spectra that occur under two different compounds are left out: one of the two is wrong, and nobody knows which.
They are listed in review/disputed.csv, if the bucket has it, and `note` names them.

1H and COSY are not required, but `spectra` lists them. Whether the 13C spectrum really shows all carbons
is not checked here.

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
DISPUTED = "review/disputed.csv"  # sample id and experiment
MULTIPLICITY = "multiplicity"
COLUMNS = ["id", "formula", "largest_part", "heavy_atoms", "usable", "missing", "spectra", "raw_only", "note"]
ORDER = ["1H", "13C", MULTIPLICITY, "COSY", "HSQC", "HMBC"]
NEEDED = {"HSQC": "HSQC", "HMBC": "HMBC", "13C": "13C", MULTIPLICITY: "source of multiplicities"}
AILSA_ELEMENTS = {"C", "H", "N", "O", "P", "F", "Cl", "Br", "I"}
TOO_LARGE = 40  # heavy atoms
EDITED = re.compile(r"hsqc\w*ed|ed\w*hsqc|hsqcdept|hsqcad", re.I)  # hsqcedetgp and gHSQCAD show CH2 with the other sign
NOT_CARBON = re.compile("15N|19F|31P")  # such an HSQC or HMBC says nothing about the carbon skeleton


def shows(spectrum: dict) -> set[str]:
    """What a spectrum contributes."""
    name, program = spectrum["experiment"], spectrum["program"]
    if name in {"HSQC", "HMQC", "HMBC"}:
        if NOT_CARBON.search(spectrum["nuclei"]):
            return set()
        return {"HSQC" if name == "HMQC" else name} | ({MULTIPLICITY} if name == "HSQC" and EDITED.search(program) else set())
    if name in {"DEPT", "APT"}:  # DEPT itself does not show carbons without hydrogen
        return {MULTIPLICITY} | ({"13C"} if name == "APT" or re.search("deptq", program, re.I) else set())
    return {name}


def lacking(bruker: set[str], there: set[str], formula: str, parts: bool, heavy: int) -> list[str]:
    """Which rules a sample does not meet. `bruker` is what its Bruker data show, `there` what all its spectra show."""
    out = [f"{name} is not Bruker data" if key in there else f"no {name}" for key, name in NEEDED.items() if key not in bruker]
    if others := sorted(set(atoms(formula)) - AILSA_ELEMENTS):
        out.append(f"contains {', '.join(others)}")
    if heavy >= TOO_LARGE:
        out.append(f"{TOO_LARGE} or more heavy atoms")
    return out + ["several parts"] * parts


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


def list_formulas(index: list[dict], compounds: list[dict], links: list[dict], spectra: list[dict], disputed: list[dict]) -> list[dict]:
    left_out = defaultdict(set)
    for r in disputed:
        left_out[r["id"]].add(r["experiment"])
    everything, bruker, ready = defaultdict(set), defaultdict(set), defaultdict(set)
    for spectrum in spectra:
        if spectrum["path"].split("/", 2)[2] in left_out[spectrum["id"]]:
            continue
        everything[spectrum["id"]] |= shows(spectrum)
        if spectrum["format"] == "Bruker":
            bruker[spectrum["id"]] |= shows(spectrum)
            if spectrum["processed"]:
                ready[spectrum["id"]] |= shows(spectrum)
    clean = {r["id"] for r in index if r["anonymised"] == "clean"}
    by_id = {c["compound_id"]: c for c in compounds}
    known: dict[str, tuple[str, str, str]] = {}
    rows = []
    for link in sorted(links, key=lambda x: x["sample_id"]):
        sid, cid = link["sample_id"], link["compound_id"]
        if sid not in clean or cid not in by_id or link["compounds_in_sample"] != "1" or not {"HSQC", "HMBC"} <= everything[sid]:
            continue
        if cid not in known:
            known[cid] = formula_of(by_id[cid])
        formula, largest, note = known[cid]
        if formula:
            if left_out[sid]:
                note = "; ".join(filter(None, [note, f"left out, also under another compound: {', '.join(sorted(left_out[sid]))}"]))
            heavy = sum(n for e, n in atoms(largest or formula).items() if e != "H")
            missing = lacking(bruker[sid], everything[sid], formula, bool(largest), heavy)
            rows.append({"id": sid, "formula": formula, "largest_part": largest, "heavy_atoms": heavy, "usable": "" if missing else "yes",
                         "missing": "; ".join(missing), "spectra": ";".join(x for x in ORDER if x in everything[sid]),
                         "raw_only": ";".join(x for x in ORDER if x in bruker[sid] - ready[sid]), "note": note})
    return rows


def run(a, rules, s3=None) -> int:
    s3 = s3 or connect()
    index, compounds, links = [read_table(s3, a.bucket, f"original/{name}.csv")[0] for name in ("index", "compounds", "compound-samples")]
    if not index or not compounds:
        raise UsageError(f"{a.bucket} needs original/index.csv and original/compounds.csv; run import and compounds first")
    rows = list_formulas(index, compounds, links, load_spectra(s3, a.bucket, a.root, index), read_table(s3, a.bucket, DISPUTED)[0])
    usable = [r for r in rows if r["usable"]]
    s3.put_object(Bucket=a.bucket, Key=TABLE, Body=table_bytes(rows, COLUMNS))
    print(f"{len(rows)} samples in {a.bucket}/{TABLE}, {len(usable)} of them usable for Ailsa by the rules "
          f"of its benchmark; {sum(bool(NEEDED.keys() & set(r['raw_only'].split(';'))) for r in usable)} of these hold a needed spectrum only as raw data")
    for reason, count in Counter(x for r in rows for x in r["missing"].split("; ") if x and not x.startswith("contains")).most_common():
        print(f"  {count:5} {reason}")
    print(f"  {sum('contains' in r['missing'] for r in rows):5} contain other elements")
    return 0
