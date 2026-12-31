"""Read the molecular formulas that papers print for the samples nobody could name yet, for `dataset challenge`.

TEXTS is a folder with the text of the supporting information (pdftotext -enc UTF-8), one file per PDF, named by the DOI
with "_" for "/": 10.1021_acs.joc.2c00267__1.txt. The table that is written has the columns of `dataset challenge`:

  printed_formula   as the paper prints it, usually that of the ion in the mass spectrum
  neutral_formula   of the compound
  grade             A: every formula near the number in the heading agrees; B: most likely; C: not certain enough
  mass_fits, ion    "yes" if a mass beside the formula belongs to it, as the ion that the paper names

Papers print the formulas of many compounds one after another, so the wrong neighbour is the usual mistake. A formula
gets grade C if it does not stand in the part of the paper about this very compound, or if a line such as "HRMS of 3f" below it
names another one. Papers that name the compound below its mass all the way through are read from there.

challenge/checked.csv in the bucket holds what people read in the papers themselves, and has the last word:
sample_id, neutral_formula (empty if there is none to trust), printed_formula and note.
"""

from __future__ import annotations

import bisect
import collections
import csv
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from app.modules.dataset import labels
from app.modules.dataset.common import UsageError
from app.modules.dataset.drawings import number_of
from app.modules.dataset.formulas import hill
from app.modules.dataset.storage import connect
from app.modules.dataset.tables import read_table

CHECKED = "challenge/checked.csv"
COLUMNS = ["sample_id", "source", "source_path", "original_name", "printed_formula", "neutral_formula", "grade", "mass_fits", "ion"]
ELECTRON = 0.000549
MASSES = {"H": 1.00782503, "B": 11.00930536, "C": 12.0, "N": 14.0030740, "O": 15.9949146, "F": 18.9984032, "Na": 22.9897693, "Si": 27.9769265,
          "P": 30.9737620, "S": 31.9720707, "Cl": 34.9688527, "K": 38.9637065, "Fe": 55.9349363, "Se": 79.9165218, "Br": 78.9183376,
          "Li": 7.0160034, "Sn": 119.9022016, "I": 126.9044719, "Pd": 105.9034804, "Pt": 194.9647917, "Au": 196.9665688, "D": 2.01410178}
# what the ion has more than the compound, what it has less, and its charge
IONS = {"M+H": ("H", "", 1), "M+Na": ("Na", "", 1), "M+K": ("K", "", 1), "M+Li": ("Li", "", 1), "M+NH4": ("NH4", "", 1), "M": ("", "", 1),
        "M-H": ("", "H", -1), "M+Cl": ("Cl", "", -1), "M+HCOO": ("CHO2", "", -1), "M+OAc": ("C2H3O2", "", -1), "M-H2O+H": ("", "HO", 1),
        "M-2H2O+H": ("", "H3O2", 1), "M-CH4+H": ("", "CH3", 1), "M-CH3": ("", "CH3", 1), "M-Cl": ("", "Cl", 1), "M-Br": ("", "Br", 1),
        "M-I": ("", "I", 1), "M-BF4": ("", "BF4", 1), "M-PF6": ("", "PF6", 1), "M-OTf": ("", "CF3SO3", 1), "M+H+MeOH": ("CH5O", "", 1),
        "M+H+MeCN": ("C2H4N", "", 1), "M-Boc+H": ("", "C5H7O2", 1)}
SPELLINGS = {("+H", "-H2O"): "M-H2O+H", ("-OH",): "M-H2O+H", ("-HO",): "M-H2O+H", ("+H", "-2H2O"): "M-2H2O+H", ("+H", "-CH4"): "M-CH4+H",
             ("+HCOO",): "M+HCOO", ("+HCO2",): "M+HCOO", ("+CHO2",): "M+HCOO", ("+FA", "-H"): "M+HCOO", ("+CH3COO",): "M+OAc", ("+AcO",): "M+OAc",
             ("+CH3OH", "+H"): "M+H+MeOH", ("+H", "+MeOH"): "M+H+MeOH", ("+CH3CN", "+H"): "M+H+MeCN", ("+H", "+MeCN"): "M+H+MeCN",
             ("+ACN", "+H"): "M+H+MeCN", ("+H", "-Boc"): "M-Boc+H", ("-Me",): "M-CH3"}
NAMED_ION = re.compile(r"[\[({]\s*M(?![a-z])\s*((?:[+-]\s*\d?\s*[A-Za-z][A-Za-z0-9]*\s*)*)[\])}]|\bM\s*([+-]\s*(?:H|Na|K|NH4)\b)"
                       r"|\bM(H|Na|K|NH4)\s?\+|\bM\s?(\+)(?!\s?\w)")
MASS = re.compile(r"(?<![\d.])\d{2,4}\.\d{3,5}(?!\d)")
NEGATIVE = re.compile(r"ESI ?\(?-|negative|ESI-")
BESIDE = 130  # characters around a formula in which its mass and ion are expected
REACH = 6000  # characters after a number in which its formula is expected
N, WORD, FORM = labels.NUMBER, labels.WORD, labels.FORM
ABOUT = [re.compile(rf"\(\s*(?:{WORD}\s*)?{FORM}({N})\s*\)(?=\s*(?:[.:,]|$|was|is\b|as\b|\())", re.M | re.I),
         re.compile(rf"(?<![a-z]){WORD}[\s_.#-]*{FORM}\(?({N})\)?(?![a-z0-9])", re.I)]  # these say what the text is about
OTHERWISE = [re.compile(rf"^(?:{WORD}\s*)?{FORM}\(?({N})\)?[.:,]?[ \t]+(?=[^\n]*[a-z]{{4}})", re.M | re.I),
             re.compile(rf"(?<=[a-z\])]),? ({N})(?:[.:]?$|:(?= [A-Z]))", re.M),
             re.compile(rf"^{FORM}\(?({N})\)?[.:]?\s*$", re.M)]  # these may as well be a page or a count
SALTS = re.compile(r"PF ?6|BF ?4|hexafluorophosphate|tetrafluoroborate|pyridinium|imidazolium|ammonium (?:iodide|bromide|salt|triflate)"
                   r"|triazolium|iminium|phosphonium|sulfonium")
CAPTION = re.compile(rf"^[^\n]{{0,40}}?(?:HR-?(?:ESI-?)?MS|ESI-?MS|mass spectr\w+)\b[^\n]{{0,40}}?\s(?:(?:of|for)\s*)?(?:the\s+)?(?:{WORD}\s*)?"
                     rf"\(?({N})\)?[ .]*$", re.I | re.M)
ABOVE = 260  # characters above such a line in which its formula is expected
LEAST_CAPTIONS = 4  # so many of them make a paper that names the compound below its mass


def mass(content: collections.Counter) -> float:
    return sum(MASSES.get(element, 1e6) * count for element, count in content.items())


def is_neutral(content: collections.Counter) -> bool:
    odd = sum(content[e] for e in ("H", "D", "F", "Cl", "Br", "I", "N", "P", "B")) % 2
    return min(content.values(), default=0) >= 0 and content["C"] > 0 and content["H"] > 0 and not odd


def changed(content: collections.Counter, add: str, take: str) -> collections.Counter:
    answer = collections.Counter(content)
    answer.update(labels.atoms(add) if add else {})
    answer.subtract(labels.atoms(take) if take else {})
    return answer


def ion_of(found: re.Match) -> str:
    """The ion that the paper names, as in IONS; 'other ...' if it is none of them."""
    if found[4]:
        return "M"
    text = "+" + found[3] if found[3] else re.sub(r"\s", "", found[1] if found[1] is not None else found[2])
    parts = tuple(sorted(re.findall(r"[+-]\d?[A-Za-z][A-Za-z0-9]*", text.replace("+H4N", "+NH4").replace("+Na1", "+Na"))))
    name = SPELLINGS.get(parts) or "M" + "".join(parts)
    return name if name in IONS else f"other {name}"


def neutral_formulas(printed: str, numbers: list[float], ion: str) -> set[str]:
    """The compounds that explain a printed formula and one of the masses beside it, if the paper measured this ion.

    The printed formula is that of the ion itself or that of the compound.
    """
    add, take, charge = IONS[ion]
    content, found = labels.atoms(printed), set()
    for compound in (changed(content, take, add), content):
        if is_neutral(compound):
            expected = mass(changed(compound, add, take)) - charge * ELECTRON
            if any(abs(x - expected) < max(0.004, expected * 6e-6) for x in numbers):
                found.add(hill(compound))
    return found


def read_place(text: str, printed: str, start: int, end: int) -> tuple[set[str], str, bool] | None:
    """What the formula at text[start:end] says: the possible compounds, the ion, and whether the paper names that ion.

    None if no mass stands beside it. No compounds if the mass does not fit.
    """
    first = max(0, start - BESIDE)
    window, at = text[first:end + BESIDE], start - first
    numbers = [float(x) for x in MASS.findall(window)]
    if not numbers:
        return None
    near = sorted((min(abs(m.start() - at), abs(m.end() - at - len(printed))), ion_of(m)) for m in NAMED_ION.finditer(window))
    for _, ion in near:
        if ion in IONS and (found := neutral_formulas(printed, numbers, ion)):
            return found, ion, True
    if near:
        return set(), "", True  # the ion that the paper names does not fit
    for ion in ["M-H"] if NEGATIVE.search(window) else ["M+H", "M+Na", "M", "M+NH4", "M+K"]:
        if found := neutral_formulas(printed, numbers, ion):
            return found, ion, False
    return set(), "", False


def places_of(text: str, printed: str) -> list[tuple[int, int]]:
    spaced = r"\s?".join(map(re.escape, printed))
    return [m.span() for m in re.finditer(rf"(?<![A-Za-z0-9]){spaced}(?![a-z0-9])", text)]


def named_below(text: str) -> dict[str, tuple[str, str, str]]:
    """Number to printed formula, compound and ion, in a paper that names each compound in a line below its mass, or nothing."""
    captions, last, read, above_line = list(CAPTION.finditer(text)), 0, collections.defaultdict(set), 0
    for m in captions:
        start = max(last, m.start() - ABOVE)
        last = m.end()
        if labels.formulas_in(text[m.end():m.end() + 80].split("\f")[0]):
            above_line += 1
        formulas = list(labels.SPACED.finditer(text, start, m.start()))
        if formulas:
            printed = re.sub(r"\s", "", formulas[-1][0])
            place = read_place(text, printed, *formulas[-1].span())
            if place and len(place[0]) == 1:
                read[labels.number_key(m[1])].add((printed, *place[0], place[1]))
    if len(read) < LEAST_CAPTIONS or above_line * 2 > len(captions):
        return {}
    return {number: min(found) for number, found in read.items() if len({f[1] for f in found}) == 1}


def about(text: str) -> tuple[dict[str, list[int]], list[tuple[int, str]]]:
    """Where the text turns to each number, and all places that surely are the number of a compound."""
    sure = sorted((m.end(), labels.number_key(m[1])) for pattern in ABOUT for m in pattern.finditer(text))
    turns = collections.defaultdict(list)
    for end, number in sorted(sure + [(m.end(), labels.number_key(m[1])) for pattern in OTHERWISE for m in pattern.finditer(text)]):
        turns[number].append(end)
    return turns, sure


def others_between(number: str, turns: list[int], sure: list[tuple[int, str]], start: int) -> int | None:
    """How many other compounds the text names between the number and a formula that follows; None if it is out of reach."""
    before = bisect.bisect_left(turns, start)
    if not before or start - turns[before - 1] > REACH:
        return None
    between = sure[bisect.bisect_right(sure, (turns[before - 1], "~")):bisect.bisect_left(sure, (start, ""))]
    return len({n for _, n in between if n != number and n.rstrip("'abcdef") != number and not number.rstrip("'").startswith(n)})


def read_paper(text: str, numbers: set[str]) -> dict[str, dict[str, str]]:
    """Number to the columns from printed_formula on."""
    answer = {}
    below = named_below(text)
    places = labels.mentions(text, numbers)
    turns, sure = about(text)
    salts = len(SALTS.findall(text)) >= 3
    for number in numbers:
        if number in below:
            printed, neutral, ion = below[number]
            answer[number] = {"printed_formula": printed, "neutral_formula": neutral, "grade": "B", "mass_fits": "yes", "ion": ion}
            continue
        mine = [m for m in places.get(number, []) if m.formulas]
        headings = [m.formulas[0] for m in mine if m.heading]
        formulas = headings or [m.formulas[0] for m in mine]
        if not formulas:
            continue
        printed = collections.Counter(formulas).most_common(1)[0][0]
        row = answer[number] = {"printed_formula": printed, "neutral_formula": "", "grade": "C", "mass_fits": "", "ion": ""}
        read = [(start, end, place) for start, end in places_of(text, printed) if (place := read_place(text, printed, start, end))]
        fitting = [x for x in read if x[2][0]]
        fitting = [x for x in fitting if x[2][2]] or fitting  # where the paper names the ion, if it does
        if not fitting or below:  # such a paper would have named this compound too
            continue
        votes = collections.Counter((neutral, x[2][1], x[2][2]) for x in fitting for neutral in x[2][0])
        (neutral, ion, named), _ = votes.most_common(1)[0]
        row["neutral_formula"] = neutral
        if len({v[0] for v in votes}) > 1:
            continue
        own = [n for start, _, place in fitting if (n := others_between(number, turns[number], sure, start)) is not None]
        agree = len(set(formulas)) == 1 or len({f for f in formulas if not same_compound(f, neutral)}) == 0
        grade = "A" if headings and agree and named else "B" if agree and (named or headings) else "C"
        if not own or grade == "B" and min(own) or salts and not named or named_after(text, printed, number):
            grade = "C"
        if grade != "C":
            row.update(grade=grade, mass_fits="yes", ion=ion)
    return answer


def same_compound(printed: str, neutral: str) -> bool:
    content = labels.atoms(neutral)
    return any(hill(changed(content, add, take)) == hill(labels.atoms(printed)) for add, take, _ in IONS.values())


def named_after(text: str, printed: str, number: str) -> bool:
    """Whether lines such as 'HRMS of 3f' right after the formula give it to other compounds, wherever it stands."""
    names = [CAPTION.search(text[end:end + ABOVE]) for _, end in places_of(text, printed)]
    return bool(names) and all(m and labels.number_key(m[1]) != number for m in names)


def job(paper: tuple[list[Path], set[str]]) -> dict[str, dict[str, str]]:
    files, numbers = paper
    return read_paper(labels.plain("\n".join(f.read_text(encoding="utf-8", errors="replace") for f in files)), numbers)


def run(a, rules, s3=None) -> int:
    s3 = s3 or connect()
    texts = collections.defaultdict(list)
    for file in sorted(a.texts.rglob("*.txt")):
        texts[file.stem.split("__")[0]].append(file)
    if not texts:
        raise UsageError(f"no .txt files in {a.texts}")
    checked = {row["sample_id"]: row for row in read_table(s3, a.bucket, CHECKED)[0]}
    papers = collections.defaultdict(dict)
    rows = []
    for row in read_table(s3, a.bucket, "original/index.csv")[0]:
        if row.get("inchikey") or a.papers and row["doi"] not in a.papers:
            continue
        number = number_of(row, False)
        if number and row["doi"].replace("/", "_") in texts:
            papers[row["doi"]][row["id"]] = labels.number_key(number)
        elif row["id"] not in checked:
            continue
        rows.append(row)
    order = sorted(papers, key=lambda doi: -len(papers[doi]))
    with ProcessPoolExecutor(a.jobs) as pool:
        read = dict(zip(order, pool.map(job, [(texts[doi.replace("/", "_")], set(papers[doi].values())) for doi in order], chunksize=4)))
    table = []
    for row in rows:
        found = read.get(row["doi"], {}).get(papers[row["doi"]].get(row["id"], ""))
        if known := checked.get(row["id"]):
            sure = {"grade": "A", "mass_fits": "yes", "ion": "checked by hand"} if known["neutral_formula"] else {"grade": "C", "mass_fits": "", "ion": ""}
            found = {"printed_formula": known["printed_formula"], "neutral_formula": known["neutral_formula"], **sure}
        if found:
            table.append({c: row.get(c, "") for c in COLUMNS} | {"sample_id": row["id"]} | found)
    with open(a.table, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, COLUMNS)
        writer.writeheader()
        writer.writerows(table)
    grades = collections.Counter(row["grade"] for row in table)
    print(f"{len(rows)} samples without a structure in {len(papers)} papers; formulas: "
          + ", ".join(f"{grades[g]} grade {g}" for g in "ABC") + f"; {len(checked)} checked by hand")
    return 0
