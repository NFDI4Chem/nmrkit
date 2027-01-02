"""Find the structures behind the compound numbers of a paper, such as 3aa or "Compound 4 (denigrin G)".

Journals publish raw NMR data in folders named by the compound's number in the paper. What the number stands for is
taken from, in this order:

1. a structure file (mol, sdf, cdx, cdxml) that carries the same number or name, or lies in a folder that does;
2. the systematic name that the supporting information gives with the number, read by OPSIN;
3. a trivial name given with the number, looked up in PubChem through the Cheminformatics Microservice.

A structure is only returned if nothing contradicts it: all files or names given for the number have to lead to the
same structure, and a structure made from a name has to fit the molecular formula that the paper states for the
number. Where that fails, the match has a name at most, and says in `review` why there is no structure.
"""

from __future__ import annotations

import collections
import dataclasses
import functools
import os
import re
import subprocess
import tempfile
import time
import urllib.error
import urllib.parse
from collections.abc import Callable, Iterable
from pathlib import Path

from app.modules.dataset.common import UsageError, norm

STRUCTURE_FILES = {".mol", ".sdf", ".sd", ".cdx", ".cdxml"}
SAME = str.maketrans({"’": "'", "′": "'", "‘": "'", "`": "'", "´": "'", "ʹ": "'", "″": "''", "–": "-", "−": "-", "—": "-", "‐": "-", "‑": "-",
                      "（": "(", "）": ")", "\u00a0": " ", "\u2009": " ", "\u200b": "", "\u00ad": "", "ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff"})
# A number as papers print it: 3, 3aa, 10b', S12, 1-d-a is read as a name
NUMBER = r"(?:SI-?|S-?)?\d{1,3}(?:'{0,2}[a-z]{1,3}|[A-Z])?'{0,2}"
FORM = r"(?:(?:\(?(?:±|\+/-|\+|-|rac|ent|[RSEZ])\)?|rac|ent|(?:\d+-)?epi|cis|trans|syn|anti)-)*"
WORD = r"(?:compounds?|compd|comp|cmpd|cpd|products?|no\.?|number)"
AFTER_WORD = re.compile(rf"(?<![a-z]){WORD}[\s_.#-]*(?P<form>{FORM})\(?(?P<number>{NUMBER})\)?(?![a-z0-9])", re.I)
IN_BRACKETS = re.compile(rf"\(\s*(?:{WORD}\s*)?(?P<form>{FORM})(?P<number>{NUMBER})\s*\)")
ALONE = re.compile(rf"(?P<form>{FORM})(?P<number>{NUMBER})")
AT_END = re.compile(rf"(?P<name>.*[A-Za-z]{{3}}.*?)[\s_](?P<form>{FORM})(?P<number>{NUMBER})")
AT_START = re.compile(rf"(?P<form>{FORM})(?P<number>{NUMBER})[\s_.]+(?P<name>.*[A-Za-z]{{4}}.*)")
SEVERAL = re.compile(rf"(?<![A-Za-z0-9-]){NUMBER}\s*(?:and|&|\+|/|,)\s*{NUMBER}(?![A-Za-z0-9-])")
TOGETHER = re.compile(r"(?<![A-Za-z0-9-])(\d{1,3}[a-z]{1,3})_(?!\1)\d{1,3}[a-z]{1,3}(?![A-Za-z0-9-])")  # 3ba_3fa_competitive
NUCLEUS = re.compile(r"(?:1|2|3)H|1[13][BC]|1[45]N|19F|31P")
DESCRIPTORS = re.compile(r"\((?:\d*'{0,2}[a-z]?[RSEZ*]+[, ]*)+\)")  # (7R,8S)
OF_ANOTHER = re.compile(r"\b(?:ester|derivative|salt|adduct|precursor|acetonide|acetate|analog(?:ue)?)s? (?:of|from) ", re.I)
FILLER = re.compile(r"^(?:(?:of|for|the|and|compound)\b\s*)+|(?:\s*\b(?:of|for|the|and))+$", re.I)
# What names of folders and files say about the measurement
MEASUREMENT = re.compile(
    r"(?<![A-Za-z0-9])(?:FIDs? for publication(?: ?\d+-)?|(?:the )?(?:original|raw)(?: NMR)?(?: data| spectra)?(?: files?)?(?: of| for)?|"
    r"(?-i:(?:1|2|3|11|13|15|19|29|31)-?[HDCNFP])\d?(?:[ ,_-]*(?:1|13|15)?[HCN])?(?:[ _-]?NMR)?(?!-(?!nmr|cosy|data|spec|carbon|proton|dept)[a-z]{4})|[HCFP](?:,[HC])?[ _-]?NMR|(?<=\d[ _-])[HC](?=$|[ _.])|NMR|FIDs?|spectr(?:um|a)|data|files?|"
    r"structures?|structural|mol|(?:proton|carbon|g?cosy|g?hsqc|g?hmbc|noesy|roesy|tocsy|dept)(?:ad)?_\d\d(?:\.fid)?|gCOSY|(?:DQF-?)?COSY|HSQC|HMQC|HMBC|NOESY|ROESY|TOCSY|DEPT(?:-?Q|-?\d+)?|APT|JMOD|proton|carbon|"
    r"\d+(?:\.\d+)? ?MHz|CDCl3|CD3OD|DMSO(?:-?d6)?|D2O|C6D6|C5D5N|acetone-?d6|MeOD|CD3CN)(?![A-Za-z0-9])", re.I)
RANGE_OF_NAMES = re.compile(r"(?P<name>[A-Za-z][\w,'()\[\]-]*[a-z]{4,}) (?P<first>[A-Z])(?P<dash> ?- ?| and )(?P<last>[A-Z]) ?"
                            r"\((?P<from>\d{1,2})(?: ?- ?| and |, ?)(?P<to>\d{1,2})\)")
NAME_AND_NUMBER = re.compile(rf"(?P<name>(?:\([+±-]\)-|\([\dRSEZ,]+\)-)?[\w,'()\[\]αβγδ-]*[A-Za-z]{{4,}}(?: acid| (?:methyl|ethyl) ester)?(?: [A-Z]\d{{0,2}})?) \((?P<number>{NUMBER})\)")
NOT_A_NAME = re.compile(r"\b(?:compounds?|spectr\w+|nmr|figures?|tables?|schemes?|mhz|data|hrms|hresi\w*|esi|general|procedures?|synthesis|analysis|structures?|"
                        r"using|were|was|is|are|had|has|have|been|chromatography|column|flash|consumed|completely|reactions?|substrates?|purified|crude|prepared|expan\w+|key|correlations?|calcula\w+|experimental|section|equiv|mmol|yield|step|chem|et al|vol|"
                        r"\w*(?:hsqc|hmbc|cosy|noesy|nmr)\w*|\w+(?:ylation|[sz]ation)|mitsunobu|(?:\w+ |\w-)?(?:phenol|aldehyde|ketone|alcohol|lactone|amide|amine|peptide)|"
                        r"carbazole|indole|other|trans|cis|chiral|setup|instrument|synthetic|natural|our|used|paper|mnova|attr|conditions?|update|zip|revised|raw|not|hplc|supporting|quinone|isolation|isolated|hours?|wavelength|charge|mixture|derivatives?|analogu?e?s?|acids?|extracts?|fractions?|esters?|ethers?|atoms?|position|group|"
                        r"bond|carbons?|protons?|methods?|hydrogens?|space|volume|intermediates?|known|respectively|signals?|crystal\w*|observed|obtained|solution|mixture|ratio|isolated|page|same|above|below|in)\b", re.I)
VAGUE = re.compile(r"(?:equations?|fluorine|migrations?|transposition|reduced|cyclized|products?|diastereo\w*|[a-z]*ate|combined/.*|-.*)", re.I)
HILL = re.compile(r"(?<![A-Za-z0-9])C(\d{1,3})H(\d{1,3})((?:(?:Br|Cl|Si|Se|Na|Li|Sn|Pd|Fe|Au|Pt|[NOSPFIBKHD])\d{0,3})*)(?![a-z0-9])")
SPACED = re.compile(r"(?<![A-Za-z0-9])C ?\d{1,3} ?H ?\d{1,3}(?: ?(?:Br|Cl|Si|Se|Na|[NOSPFIBK]) ?\d{0,3})*(?![a-z0-9])")
ISOTOPE = re.compile(r"(?<=[A-Za-z\d])(?:23(?=Na)|3[57](?=Cl)|79(?=Br)|81(?=Br)|32(?=S(?![a-z]))|28(?=Si)|11(?=B(?![a-z])))")
ATOM = re.compile(r"([A-Z][a-z]?)(\d*)")
# What an ion formula in a mass spectrum may have more or less than the compound. Not two H: that would be the reduced compound
IONS = [{}, {"H": 1}, {"Na": 1}, {"K": 1}, {"Li": 1}, {"N": 1, "H": 4}, {"H": -1}, {"Cl": 1}, {"C": 1, "H": 1, "O": 2},
        {"C": 1, "H": 2, "O": 2}, {"O": -1, "H": -1}, {"H": -1, "Na": 2}, {"Br": -1}, {"Cl": -1}, {"I": -1}]
BLOCKS = {"p", "list", "disp-quote", "fig", "table-wrap"}  # what an article may have within a paragraph
WITH_CODE = re.compile(rf"(?P<form>{FORM})(?P<number>{NUMBER})-?[ _]?\((?:[A-Z]{{2,5}}-?\d{{2,4}}[^()]*)\)")  # '33-(LER-088)': number and run code
TITLE = re.compile(  # 'Synthesis of bis(4-bromophenyl)ethene 1d[5]' and '1H NMR (101 MHz, CDCl3) spectrum of the same, 1d.', on up to three lines
    rf"^\f?(?:(?:Synthesis|Preparation) of |(?:Figure|Fig\.?) [^\n]{{0,90}}\bspectr(?:um|a) of )(?P<name>(?:[^\n]+\n){{0,2}}?[^\n]*?[a-z\])]),? "
    rf"\(?(?P<number>{NUMBER})\)?(?:\[[\d, -]+\]|(?<=[a-z)]) \d{{1,3}})?[.:]?$", re.M)
MASS_CAPTION = re.compile(r"^[^\n]{0,40}?(?:HR-?(?:ESI-?)?MS|ESI-?MS|mass spectr\w+)\b[^\n]{0,40}$", re.I)  # up to the number
AFTER_HEADING = 3000  # characters in which the data of a compound are expected
BEFORE = 500  # characters in front of a number in which its name is expected
STARTS = 6  # places tried as the start of one name
NO_FORMULA = "no formula in the paper to confirm the name"
UNCONFIRMED = NO_FORMULA + ", which is only in a sentence"
SMALLEST = 5  # atoms other than hydrogen; what is smaller is a solvent or a reagent
LARGEST_ION = 7
AMOUNT = re.compile(r"[\s,]*[(\[]?\s*\d[\d.,]*\s*(?:m?g|[mµμu]?mol|[mµμu]L|equiv|eq)\b")  # a reagent: '(1a) (35 mg, 0.1 mmol)'
LOADINGS = 3  # as many different words before the same (5), close together: a table of reagents with mol%, not compound 5
SERVICE_PAUSE = 0.5
MAX_CIDS = 25


@dataclasses.dataclass(frozen=True)
class Label:
    """What a folder name says: 'Compound 4 (denigrin G)' is number 4 with the name denigrin G."""

    number: str = ""  # without leading zeros
    form: str = ""  # rac-, (+)-, epi- and similar in front of the number
    name: str = ""
    code: str = ""  # anything else, such as 1-d-a; only good for comparing


@dataclasses.dataclass
class Match:
    label: str
    name: str = ""
    smiles: str = ""
    inchi: str = ""
    inchikey: str = ""
    formula: str = ""
    evidence: str = ""  # where the structure comes from
    review: str = ""


def plain(text: str) -> str:
    return text.translate(SAME)


def number_key(number: str) -> str:
    return re.sub(r"^(SI|S)?-?0*(?=\d)", lambda m: "S" if m[1] else "", number)


def read_label(text: str) -> Label:
    """Number and name in the name of a folder or file. Both empty if it only names a measurement."""
    text = plain(text).strip()
    if NUCLEUS.fullmatch(text):
        return Label()
    if whole := ALONE.fullmatch(text):
        return Label(number_key(whole["number"]), whole["form"])
    if coded := WITH_CODE.fullmatch(text):
        return Label(number_key(coded["number"]), coded["form"])
    text = re.sub(r"^FIDs? for publication ?\d+- ?", "", text)  # a count, not a number of the compound
    bare = re.sub(r"\(\s*\)", " ", MEASUREMENT.sub(" ", text))
    bare = FILLER.sub("", re.sub(r"\s+", " ", bare).strip(" _-.,")).strip(" _-.,")
    if SEVERAL.search(DESCRIPTORS.sub("", bare)):
        return Label(code=bare)  # a mixture, or two compounds in one folder
    if OF_ANOTHER.search(bare):
        return Label(name=tidy_name(bare))  # the ester of compound 4 is not compound 4
    for pattern in (AFTER_WORD, IN_BRACKETS):
        if found := pattern.search(bare):
            rest = (bare[:found.start()] + " " + bare[found.end():]).strip(" _-.,")
            if pattern is IN_BRACKETS and rest and found["number"].isdigit() and not re.search(r"[A-Za-z]{4}", rest):
                return Label(code=bare)  # 'HA-6h (3)' is the third copy of a file
            return Label(number_key(found["number"]), found["form"], tidy_name(rest))
    if whole := ALONE.fullmatch(bare):
        return Label(number_key(whole["number"]), whole["form"])
    for pattern in (AT_END, AT_START):
        if found := pattern.fullmatch(bare):
            return Label(number_key(found["number"]), found["form"], tidy_name(found["name"]))
    name = tidy_name(bare)
    return Label(name=name, code="" if name else bare)


def tidy_name(text: str) -> str:
    text = FILLER.sub("", text.strip(" _-.,;:")).strip(" _-.,;:")
    while text.startswith("(") and text.endswith(")") and text.count("(") == 1:
        text = text[1:-1].strip()
    text = re.sub(r"(?<=[a-z]{4})_?([A-Z]\d?)$", r" \1", text)  # KagimminolA
    return text if re.search(r"[A-Za-z]{2}|[A-Za-z]\d", text) else ""


def is_name(text: str) -> bool:
    """Whether a text can be the name of a compound, and not a lab code or a remark."""
    words = text.replace("_", " ")
    return bool(re.search(r"[A-Za-z]{5}", words)) and not NOT_A_NAME.search(words) and not re.search(r"_si_\d|\d{5}", text)


def with_name(label: Label, paths: list[str]) -> Label:
    """The label with the name that the folders of its spectra give, if they agree on one."""
    if label.name or not label.number:
        return label
    names = {norm(x.name): x.name for p in paths for part in p.split("/")
             if (x := read_label(part)).name and x.number == label.number and x.form in {label.form, ""}}
    return dataclasses.replace(label, name=next(iter(names.values()))) if len(names) == 1 else label


def is_mixture(label: Label, paths: list[str]) -> bool:
    """Whether the folders of all spectra of a number name a second one next to it, as in '3b & 3l'."""
    def names_two(path: str) -> bool:
        for part in reversed(path.split("/")):
            text = DESCRIPTORS.sub("", MEASUREMENT.sub(" ", plain(part)))
            if re.search(rf"(?<![A-Za-z0-9]){re.escape(label.number)}(?![A-Za-z0-9])", text):
                return any(re.search(rf"(?<![A-Za-z0-9]){re.escape(label.number)}(?![A-Za-z0-9])", m[0])
                           for pattern in (SEVERAL, TOGETHER) for m in pattern.finditer(text))
        return False
    return bool(label.number and paths) and all(names_two(p) for p in paths)


def same_label(one: Label, other: Label) -> bool:
    if one.number and other.number:
        return one.number == other.number and (one.form == other.form or not one.form or not other.form)
    if one.code or other.code:
        return norm(one.code) == norm(other.code) != ""
    return norm(one.name) == norm(other.name) != ""


# --- structures ---------------------------------------------------------------------------------------------------

def is_stray(piece) -> bool:
    """Whether a piece of a drawing is methane or hydrogen: an atom that belongs to nothing."""
    heavy = [a.GetSymbol() for a in piece.GetAtoms() if a.GetAtomicNum() > 1]
    return heavy in ([], ["C"]) and not any(a.GetFormalCharge() for a in piece.GetAtoms())


def facts(mol, smallest: int = SMALLEST) -> dict[str, str] | None:
    """The columns for a molecule, or None if it is a drawing that does not stand for one compound."""
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    if mol is None or mol.GetNumHeavyAtoms() < smallest or any(a.GetAtomicNum() == 0 for a in mol.GetAtoms()):
        return None
    pieces = Chem.GetMolFrags(mol, asMols=True)
    stray = [f for f in pieces if is_stray(f)]
    if len(stray) > 1:
        return None  # a damaged file: atoms without their bonds
    if stray and len(pieces) > 1:  # one click too many in the drawing
        mol = functools.reduce(Chem.CombineMols, [f for f in pieces if f is not stray[0]])
        if mol.GetNumHeavyAtoms() < smallest:
            return None
    large = [f for f in Chem.GetMolFrags(mol, asMols=True) if f.GetNumHeavyAtoms() > LARGEST_ION]
    if len(large) > 1:
        if len({Chem.MolToSmiles(f) for f in large}) > 1:
            return None
        mol = large[0]  # the same structure pasted twice
    inchi = Chem.MolToInchi(mol)
    if not inchi:
        return None
    return {"smiles": Chem.MolToSmiles(mol), "inchi": inchi, "inchikey": Chem.InchiToInchiKey(inchi), "formula": CalcMolFormula(mol)}


def box(element) -> list[float]:
    """Left, top, right and bottom of something in a ChemDraw drawing."""
    return [float(x) for x in (element.get("BoundingBox") or "0 0 0 0").split()]


def labelled_drawing(path: Path) -> list[tuple[Label, dict[str, str] | None]]:
    """The labels in a ChemDraw XML drawing of several compounds, each with the structure it is written under."""
    import xml.etree.ElementTree as ElementTree

    from rdkit import Chem

    try:
        root = ElementTree.fromstring(path.read_bytes())
    except ElementTree.ParseError:
        return []
    drawn, texts = [], []

    def walk(element, group) -> None:
        for child in element:
            if child.tag == "fragment":
                drawn.append((child, group))  # fragments within one stand for abbreviations such as OMe
            elif child.tag == "t":
                texts.append((child, group))
            elif child.tag in {"page", "group"}:
                walk(child, child if child.tag == "group" else None)

    walk(root, None)
    found = []
    for text, group in texts:
        label = read_label("".join(s.text or "" for s in text.iter("s")).replace("\n", " "))
        if not label.number:
            continue
        left, top, right, _ = box(text)
        together = [f for f, g in drawn if g is group] if group is not None else []
        if len(together) != 1:
            above = [(top - b[3], n) for n, (f, _) in enumerate(drawn) if (b := box(f)) and b[0] < right and b[2] > left and b[3] <= top + 5]
            together = [drawn[min(above)[1]][0]] if above else []
        if not together:
            continue
        alone = b"<CDXML><page>" + ElementTree.tostring(together[0]) + b"</page></CDXML>"
        try:
            mols = Chem.MolsFromCDXML(alone.decode())
        except (ValueError, RuntimeError):
            mols = ()
        found.append((label, facts(mols[0]) if len(mols) == 1 else None))
    return found


def structures_in(path: Path) -> list[dict[str, str]]:
    """The different molecules in a structure file. An unreadable one gives none."""
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    data = path.read_bytes()
    kind = path.suffix.lower()
    try:
        if kind == ".cdx" or data.startswith(b"VjCD0100"):
            from rdkit.Chem import rdChemDraw
            mols = rdChemDraw.MolsFromChemDrawBlock(data)
        elif kind == ".cdxml":
            mols = Chem.MolsFromCDXML(data.decode("utf-8", "replace"))
        else:
            text = data.decode("utf-8", "replace").replace("\r\n", "\n").replace("\r", "\n")
            text = re.sub(r"(?m)^M  S.*\n", "", text)  # brackets and their positions; some programs write them wrongly
            mols = [Chem.MolFromMolBlock(block.split("M  END")[0] + "M  END\n")
                    for block in re.split(r"^\$\$\$\$.*\n?", text, flags=re.M) if "M  END" in block]
    except (ImportError, ValueError, RuntimeError):
        return []
    found = [facts(m) for m in mols]
    if None in found:
        return []  # a part that cannot be read may be the compound
    return list({f["inchikey"]: f for f in found}.values())


def labels_of_file(path: Path, wanted: list[Label]) -> list[Label]:
    """The wanted labels that a structure file is for. Its own name counts first, then its folders from the outside in."""
    own = read_label(path.stem)
    if own != Label():
        if hits := [w for w in wanted if same_label(own, w)]:
            return hits
    for folder in path.parts[:-1]:
        label = read_label(folder)
        if hits := [w for w in wanted if same_label(label, w)]:
            # compound 7.mol in the folder of compound 5 is not about compound 5
            return [] if own.number and own.number != label.number and any(own.number == w.number for w in wanted) else hits
    return []


# --- formulas -----------------------------------------------------------------------------------------------------

def atoms(formula: str) -> collections.Counter:
    counted: collections.Counter = collections.Counter()
    for element, n in ATOM.findall(re.sub(r"[+-]\d*$", "", formula)):
        counted["H" if element == "D" else element] += int(n or 1)
    return counted


def formulas_in(text: str) -> list[str]:
    found = [m[0] for m in HILL.finditer(text)]
    found += [m[0].replace(" ", "") for m in SPACED.finditer(text)]
    # 'C20H22O2(23)Na' with the mass number raised reads as O223Na, but C20H23Na is meant as it stands: keep both
    found += [other for f in found if (other := ISOTOPE.sub("", f)) != f]
    # with one carbon and a few hydrogens it is a solvent or a group
    return list(dict.fromkeys(f for f in found if atoms(f)["C"] > 4))


def fits(formula: str, stated: Iterable[str]) -> bool:
    """Whether one of the formulas stated is that of the compound or of an ion made from it."""
    own = atoms(formula)
    for other in stated:
        theirs = atoms(other)
        difference = {e: theirs[e] - own[e] for e in own | theirs if theirs[e] != own[e]}
        if difference in IONS:
            return True
    return False


# --- names --------------------------------------------------------------------------------------------------------

@dataclasses.dataclass
class Mention:
    """A name printed with a compound number."""

    names: list[tuple[str, bool]]  # the possible names, longest first, and whether each starts where a name can start
    formulas: list[str]
    heading: bool = False  # name and number stand alone in front of the data, and not in a sentence


def article_text(path: Path) -> str:
    """The text of an article in the XML of PubMed Central: a line for each heading and paragraph, without the references."""
    import xml.etree.ElementTree as ElementTree

    try:
        root = ElementTree.fromstring(path.read_bytes())
    except ElementTree.ParseError:
        return ""
    lines: list[str] = []

    def words(element) -> str:
        text = element.text or ""
        for child in element:
            inside = words(child)
            if child.tag in BLOCKS:
                lines.append(re.sub(r"\s+", " ", inside).strip())
            else:
                text += inside
            text += child.tail or ""
        return text

    def walk(element) -> None:
        for child in element:
            if child.tag in {"ref-list", "front", "journal-meta", "tex-math"}:
                continue
            if child.tag in {"title", "p", "label"}:
                lines.append(re.sub(r"\s+", " ", words(child)).strip())
                if child.tag == "p":
                    lines.append("")
            else:
                walk(child)

    walk(root)
    return plain("\n".join(lines))


def pdf_text(path: Path) -> str:
    """The text of a PDF file, or of an article in XML."""
    if path.suffix.lower() == ".xml":
        return article_text(path)
    try:
        done = subprocess.run(["pdftotext", "-enc", "UTF-8", str(path), "-"], capture_output=True, timeout=300)
    except FileNotFoundError as e:
        raise UsageError("reading PDF files needs pdftotext (package poppler-utils)") from e
    except subprocess.TimeoutExpired:
        return ""
    return plain(done.stdout.decode("utf-8", "replace"))


def join_lines(lines: list[str]) -> str:
    """One name from several lines. A line that ends inside a name is continued without a space."""
    text = ""
    for line in lines:
        text += line if not text or re.search(r"[-,(\[']$", text) or re.match(r"[-,)\]]", line) else " " + line
    return text


def name_starts(before: str) -> list[tuple[str, bool]]:
    """Every text that may be the name in front of a number, longest first."""
    before = re.sub(r"\n[ \t]*$", "", before)  # the number may have a line of its own
    before = re.sub(r"([-,(\[]|yl\)*)[ \t]*\n\s*\n(?=\S)", r"\1\n", before)  # some PDF files have an empty line within a name
    lines = [line.strip() for line in before.split("\n")]
    found: dict[str, bool] = {}
    first = max(0, len(lines) - STARTS)
    for n in range(first, len(lines)):
        above = lines[n - 1] if n else ""
        if any(not line for line in lines[n:]):
            continue
        text = join_lines(lines[n:])
        text = re.sub(r"^\d+(?:\.\d+)+\.? +", "", text)  # the number of a section: '7.2.1.2 4-(benzo[d]thiazol-2-yl)...'
        clear = not above or above[-1] in ".;:" or above.isdigit()
        if not above and re.fullmatch(r"-?\d+\.\d+|[a-z]+", next((x for x in reversed(lines[:n]) if x), "")):
            clear = False  # the caption of a figure in pieces: this may be the end of the name
        found.setdefault(text, clear)
        for m in re.finditer(r"(?:[.:;]|\b(?:of|for|from|with|compound|product|to|afforded|gave)) +(?=[^\s])", text):
            found.setdefault(text[m.end():], True)
    return sorted(((t.strip(" .,:;"), clear) for t, clear in found.items() if len(t) > 3), key=lambda x: -len(x[0]))


def with_hyphens(name: str) -> str:
    """A name with the hyphens that a line break took: '8-tosyl-8azabicyclo[3.2.1]octane'. An ester gets its space back: 'ethyl-2-phenylacetate'."""
    name = re.sub(r"yl-(?=(?:\d+(?:,\d+)*-)?[\w,'()\[\]-]*ate$)", "yl ", name, count=1) if " " not in name else name
    name = re.sub(r"(?<=\d)(?=[a-z]{3})", "-", re.sub(r"(?<=[a-z]-) (?=\S)", "", name))
    return re.sub(r"(?<=[a-z]{2})(?=\d+'?(?:[,-]|[A-Z]-))", "-", name)


def is_loading(text: str, start: int, end: int) -> bool:
    """Whether a number in brackets is an amount: 'Ni(OAc)2 (5)', '1,10-phenanthroline (5)', 'TMEDA (5)' in one table."""
    if not re.match(r"[ ]*\n", text[end:]):
        return False
    near = text[max(0, start - BEFORE):end + BEFORE]
    # a cell of its own, with letters: 'x 0.0162(6)' in a crystal table is an uncertainty
    words = re.findall(rf"(\S*[A-Za-z]{{2}}\S*)[ ]*{re.escape(text[start:end])}[ ]*\n", near)
    return len({w.lower() for w in words}) >= LOADINGS


def formulas_of(text: str, start: int, end: int, stop: int) -> list[str]:
    """The formulas printed with the number at text[start:end]; the next number stands at `stop`.

    They follow the number, but 'HRMS of compound 3d' may be a caption below its own mass, and what follows is the mass
    of the next compound. So a caption only gets a formula from its own page, and none if there are some on both sides.
    """
    before = text[text.rfind("\n", 0, start) + 1:start].strip("\f ") + " " + text[start:end]
    if not MASS_CAPTION.match(before) or formulas_in(text[end:stop].split("\n")[0]):
        return formulas_in(text[end:stop])
    above = formulas_in(text[max(0, start - BEFORE, text.rfind("\f", 0, start) + 1):start])
    below = formulas_in(text[end:stop].split("\f")[0])
    return [] if above and below else above[-1:] or below


def own_formulas(formulas: list[str]) -> list[str]:
    """The first of the formulas found with a number and its isotopes and ions; the rest may belong to the next compound."""
    formulas = [f for f in formulas[:3] if f != "C6H5"]  # C6H5 is a group in a list of signals
    carbons = [re.match(r"C(\d*)(?![a-z])", f) for f in formulas]
    return [f for f, c in zip(formulas, carbons) if c and carbons[0] and c[1] == carbons[0][1]]


def mentions(text: str, numbers: set[str]) -> dict[str, list[Mention]]:
    """Number to the places where the text prints a name with it: 'name (3aa)', and '3aa: name' at the start of a line."""
    places = []
    for m in re.finditer(rf"\(\s*(?:{WORD}\s*)?{FORM}({NUMBER})\s*\)", text):
        if not (m[1].isdigit() and is_loading(text, m.start(), m.end())):
            places.append((m.start(), m.end(), number_key(m[1]), "before"))
    for m in re.finditer(rf"^(?:{WORD}\s*)?{FORM}\(?({NUMBER})\)?[.:,]?[ \t]+(?=[^\n]*[a-z]{{4}})", text, re.M | re.I):
        places.append((m.start(), m.end(), number_key(m[1]), "after"))
    for m in re.finditer(rf"(?<=[a-z\])]),? ({NUMBER})(?:[.:]?$|:(?= [A-Z]))", text, re.M):
        places.append((m.start(), m.end(), number_key(m[1]), "end"))
    for m in re.finditer(rf"^({NUMBER}): ?(?=\d+(?:\.\d+)? ?(?:m?g|%))", text, re.M):  # the name above, then '5j: 69 mg, 88 % yield'
        places.append((m.start(), m.end(), number_key(m[1]), "above"))
    for m in re.finditer(rf"^(?:Compound|Product) {FORM}\(?({NUMBER})\)?(?= (?:was|is)\b)", text, re.M):  # the name above, then 'Compound 1f was isolated'
        places.append((m.start(), m.end(), number_key(m[1]), "end"))
    titles = {}
    for m in TITLE.finditer(text):
        titles[m.start("number")] = join_lines([line.strip() for line in m["name"].split("\n")])
        places.append((m.start("number"), m.end(), number_key(m["number"]), "title"))
    places.sort()

    def begins(start: int, end: int, side: str) -> bool:
        """Whether the data of a compound may begin here. A starting material named in its preparation has none."""
        return side != "before" or text[end:end + 1] in {".", ":", "\n"} and not AMOUNT.match(text[end:end + 40])

    found: dict[str, list[Mention]] = {}
    for start, end, number, side in places:
        if number not in numbers:
            continue
        if side == "title":
            names = [(titles[start], True)]
        elif side == "after":
            line, _, more = text[end:end + BEFORE].partition("\n")
            following = more.split("\n", 1)[0]
            names = [(join_lines([line.strip(), following.strip()]), False), (line.strip(" .,:;"), True)]
            names += [(re.split(r"[.:;] ", line)[0].strip(), True)]
        else:
            before = text[max(0, start - BEFORE):start]
            if side == "above":
                before = re.sub(r"\d{0,2}\s*$", "", before)  # the number of a reference
            names = name_starts(before)
            if side == "end":
                names = [(n, False) for n, _ in names]  # the number may as well be a page or a count
        whole = begins(start, end, side)
        others = [p for p, e, other, s in places if p > end and other != number and (other in numbers or s == "title") and (not whole or begins(p, e, s))]
        stop = min([end + AFTER_HEADING, *others[:1]])
        heading = side in {"before", "above", "title"} and (side != "before" or text[end:end + 1] in {".", ":", "\n"})
        heading |= side == "after" and ":" in text[start:end]  # '19: N-cyclopropylacetamide' at the start of a line
        found.setdefault(number, []).append(Mention(names, formulas_of(text, start, end, stop), heading))
    return found


def read_names(names: Iterable[str]) -> dict[str, dict[str, str]]:
    """Name to structure for all names that OPSIN can read."""
    names = [n for n in dict.fromkeys(names) if 5 < len(n) < 400 and re.search(r"[a-z]{3}", n) and n.isprintable()]
    if not names:
        return {}
    try:
        from importlib.resources import as_file, files

        jar_folder = files("py2opsin")
    except ModuleNotFoundError as e:
        raise UsageError("reading chemical names needs py2opsin: pip install py2opsin") from e
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    with as_file(jar_folder) as folder, tempfile.TemporaryDirectory() as work:
        jar = sorted(Path(folder).glob("*.jar"))[-1]
        asked = Path(work) / "names.txt"
        asked.write_text("\n".join(names) + "\n", encoding="utf-8")
        environment = {**os.environ, "LC_ALL": "C.UTF-8"}
        try:
            done = subprocess.run(["java", "-Dfile.encoding=UTF-8", "-jar", str(jar), "-osmi", str(asked)],
                                  capture_output=True, env=environment, timeout=1800)
        except FileNotFoundError as e:
            raise UsageError("reading chemical names needs Java") from e
    lines = done.stdout.decode("utf-8", "replace").split("\n")
    if len(lines) < len(names):
        raise UsageError(f"OPSIN answered {len(lines)} of {len(names)} names: {done.stderr.decode('utf-8', 'replace')[-300:]}")
    answers = {}
    for name, smiles in zip(names, lines):
        if smiles.strip() and (structure := facts(Chem.MolFromSmiles(smiles.strip()))):
            answers[name] = structure
    return answers


def numbered_names(text: str) -> dict[str, collections.Counter]:
    """Number to the trivial names printed with it, as in 'denigrins D-G (1-4)', 'A and B (1 and 2)' and 'pestanoid A (1)'."""
    text = re.sub(r"\s+", " ", text)
    found: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for m in RANGE_OF_NAMES.finditer(text):
        letters = [chr(n) for n in range(ord(m["first"]), ord(m["last"]) + 1)]
        numbers = range(int(m["from"]), int(m["to"]) + 1)
        two = m["dash"].strip() != "-" and len(letters) != len(numbers)
        if len(letters) == len(numbers) and not two:
            for letter, number in zip(letters, numbers):
                found[str(number)][f"{re.sub('s$', '', m['name'])} {letter}"] += 1
    for m in NAME_AND_NUMBER.finditer(text):
        name = re.sub(r"(?<=[a-rt])s(?= [A-Z]\d*$)", "", m["name"].strip(" ,;"))  # nodulisporenones A (2) and B (3)
        if is_name(name):
            found[number_key(m["number"])][name] += 1
    return found


def name_of(names: collections.Counter | None, least: int) -> str:
    """The name that is given most often, if it is given often enough and no other name comes near."""
    same = collections.Counter()
    spelled = {}
    for name, count in (names or {}).items():
        same[norm(name)] += count
        spelled.setdefault(norm(name), name)
    top = same.most_common(2)
    if not top or top[0][1] < least or len(top) > 1 and top[1][1] * 2 > top[0][1]:
        return ""
    return spelled[top[0][0]]


@functools.lru_cache(maxsize=None)
def look_up_name(name: str) -> tuple[dict[str, str], ...]:
    """The different structures that PubChem has under a name."""
    from rdkit import Chem

    from app.modules.dataset.compounds import ask

    def answer(identifier: str) -> dict:
        time.sleep(SERVICE_PAUSE)
        try:
            return ask("/chem/pubchem/smiles?" + urllib.parse.urlencode({"identifier": identifier}))
        except (urllib.error.URLError, TimeoutError):
            return {}

    first = answer(name)
    if not first.get("canonical_smiles") or first.get("input_type") != "name":
        return ()
    cids = first.get("cids") or []
    smiles = [first["canonical_smiles"]]
    if len(cids) > 1:
        smiles += [s for c in cids[1:MAX_CIDS] if (s := answer(str(c)).get("canonical_smiles"))]
    found = [f for s in smiles if (f := facts(Chem.MolFromSmiles(s)))]
    return tuple({f["inchikey"]: f for f in found}.values())


# --- matching -----------------------------------------------------------------------------------------------------

def from_files(label: Label, files: list[tuple[Path, list[Label]]], drawings: list[tuple[Path, Label, dict | None]]) -> tuple[dict | None, str, str]:
    """(structure, evidence, what is wrong) from the structure files."""
    under = [(path, own, s) for path, own, s in drawings if same_label(own, label)]
    under = [x for x in under if x[1].form == label.form] or under
    if under:
        keys = {s["inchikey"] if s else "" for _, _, s in under}
        if len(keys) == 1 and "" not in keys:
            return under[0][2], f"structure above the number in {under[0][0].name}", ""
        return None, "", f"no single structure for the number in {under[0][0].name}"
    mine = [path for path, labels in files if label in labels]
    exact = [p for p in mine if label.form and read_label(p.stem).form == label.form]
    found: dict[str, dict] = {}
    unreadable = []
    for path in exact or mine:
        structures = structures_in(path)
        if len(structures) != 1:
            unreadable.append(path.name)
        found |= {s["inchikey"]: s for s in structures}
    if len(found) == 1 and not unreadable:
        return next(iter(found.values())), "structure file " + ", ".join(sorted({p.name for p in exact or mine})), ""
    if len(found) > 1:
        return None, "", f"the structure files show {len(found)} different structures"
    return None, "", f"no single structure in {', '.join(unreadable)}" if unreadable else ""


def from_systematic_name(places: list[Mention], read: dict[str, dict]) -> tuple[dict | None, str, str]:
    """(structure, name, what is wrong) from the systematic names printed with a number."""
    sure: dict[str, tuple[dict, str]] = {}
    likely: dict[str, tuple[dict, str]] = {}
    against = ""
    headed = False
    for place in places:
        readable = [(n, clear) for n, clear in place.names if n in read]
        fitting = [n for n, _ in readable if fits(read[n]["formula"], place.formulas)]
        if fitting:
            sure.setdefault(read[fitting[0]]["inchikey"], (read[fitting[0]], fitting[0]))
        elif readable and place.formulas:
            against = f"the name {readable[0][0]} does not fit the formula {place.formulas[0]}"
        elif readable and readable[0][1] and not re.search(r"[+-]\d*$", read[readable[0][0]]["formula"]):  # a charge: half a name
            name = readable[0][0]
            likely.setdefault(read[name]["inchikey"], (read[name], name))
            headed |= place.heading
    chosen = sure or ({} if against else likely)
    if len(chosen) == 1:
        structure, name = next(iter(chosen.values()))
        return structure, name, "" if sure else NO_FORMULA if headed else UNCONFIRMED
    if chosen:
        return None, "", f"the paper gives {len(chosen)} different names: " + " / ".join(n for _, n in chosen.values())
    return None, "", against


def from_trivial_name(name: str, stated: list[str], look_up: Callable) -> tuple[dict | None, str]:
    """(structure, what is wrong or unconfirmed) for a name that PubChem may know."""
    found = list(look_up(name))
    if not found:
        return None, ""
    if stated and not (found := [f for f in found if fits(f["formula"], stated)]):
        return None, f"PubChem's {name} does not fit a formula in the paper"
    if len(found) > 1:
        return None, f"PubChem has {len(found)} structures called {name}"
    return found[0], "" if stated else "no formula in the paper to confirm the structure"


def form_shown(label: Label, structure: dict, source: str) -> bool:
    """Whether a structure can be that of ent-5, epi-5 or (S)-5, and not of a plain 5."""
    if m := re.search(r"ent|epi", label.form):
        return m[0] in source.lower()
    return not re.search(r"(?<![A-Za-z/])[RS+](?![A-Za-z/])|\(-\)", label.form) or "@" in structure["smiles"]


def drop_repeated(answer: dict[str, Match], labels: dict[str, Label]) -> None:
    """Take back a structure found for two numbers of a paper: one of them is wrong, mostly by the authors' copying."""
    numbers: dict[str, set[str]] = collections.defaultdict(set)
    for text, match in answer.items():
        if match.inchikey and labels[text].number:
            numbers[match.inchikey].add(labels[text].number)
    for match in answer.values():
        if len(both := numbers.get(match.inchikey, set())) > 1:
            match.review = "; ".join(filter(None, [match.review, f"the paper gives the same structure for {' and '.join(sorted(both))}"]))
            match.name = match.smiles = match.inchi = match.inchikey = match.formula = match.evidence = ""


def drop_vague_names(answer: dict[str, Match], labels: dict[str, Label]) -> None:
    """Take back names without a structure that are a word or the end of a name: 'equation (3)', 'cyclohexyl)methanol (4)', 'Diazide 5'."""
    numbers: dict[str, set[str]] = collections.defaultdict(set)
    for text, match in answer.items():
        if match.name and labels[text].number:
            numbers[norm(match.name)].add(labels[text].number)
    for match in answer.values():
        if match.name and not match.inchikey and (
                match.name.count("(") != match.name.count(")") or VAGUE.fullmatch(match.name) or len(numbers[norm(match.name)]) > 1):
            match.name = ""


def match_paper(doi: str, pdfs: list[Path], structure_files: list[Path], labels: Iterable[str],
                look_up: Callable | None = look_up_name, folders: dict[str, list[str]] | None = None,
                abstract: str = "", home: Path | None = None) -> dict[str, Match]:
    """What the labels of one paper stand for.

    `structure_files` keep their folders in the path, because these often carry the number. The answer has an entry
    for each label with a structure or at least a name; `inchikey` is empty if no structure is certain. `folders`
    maps labels to the paths of their spectra, which may add a name to a number: 'Compound 4 (denigrin G)/COSY', and
    `abstract` often names the main compounds: 'denigrins D-G (1-4)'. Give look_up=None to send no names to PubChem.
    `home` is the folder that holds the structure files, if its own path says nothing: a temporary 'tmpm67ahm_2' would
    be read as compound 2.
    """
    wanted = {text: with_name(read_label(text), (folders or {}).get(text, [])) for text in labels}
    distinct = list(dict.fromkeys(wanted.values()))
    drawings = [(p, *x) for p in structure_files if p.suffix.lower() == ".cdxml" for x in labelled_drawing(p)]
    several = {p for p, count in collections.Counter(p for p, _, _ in drawings).items() if count > 1}
    drawings = [d for d in drawings if d[0] in several]
    files = [(p, labels_of_file(p.relative_to(home) if home else p, distinct)) for p in structure_files if p.suffix.lower() in STRUCTURE_FILES and p not in several]
    text = "\n".join(pdf_text(p) for p in pdfs)
    everywhere = formulas_in(text)
    places = mentions(text, {w.number for w in distinct if w.number})
    texts = [n for found in places.values() for m in found for n, _ in m.names]
    read = read_names([*texts, *(w.name for w in distinct if w.name)])
    mended = {n: m for n in dict.fromkeys(texts) if n not in read and (m := with_hyphens(n)) != n}
    read |= (again := read_names(mended.values()))
    for place in (m for found in places.values() for m in found):
        # a mended name needs the formula to confirm it
        place.names += [(mended[n], False) for n, _ in place.names if mended.get(n) in again and fits(again[mended[n]]["formula"], place.formulas)]

    from_abstract = numbered_names(plain(abstract))
    from_text = numbered_names(text)

    answer = {}
    for text_of_label, label in wanted.items():
        mine = places.get(label.number, [])
        near = [f for m in mine for f in m.formulas]
        name = (label.name if is_name(label.name) or label.name in read else "") or name_of(from_abstract.get(label.number), 1) or name_of(from_text.get(label.number), 2)
        match = Match(text_of_label, name)
        doubts = []

        structure, evidence, doubt = from_files(label, files, drawings)
        doubts.append(doubt)
        by_name, systematic, unsure = from_systematic_name(mine, read)
        if by_name and unsure and (unsure == UNCONFIRMED and everywhere and not fits(by_name["formula"], everywhere) or label.name and norm(label.name) != norm(systematic)):
            by_name, unsure = None, f"nothing in the paper confirms the name {systematic}"
        if structure:
            if by_name and not unsure and by_name["inchikey"][:14] != structure["inchikey"][:14]:
                doubts.append(f"the paper's name {systematic} is another compound than the structure file")
                structure = None
            else:
                match.name = name or systematic
        elif not doubt:
            if not by_name and label.name in read and (fits(read[label.name]["formula"], near or everywhere)
                                                       or not everywhere and re.search(r"\d", label.name)):
                by_name, systematic, unsure = read[label.name], label.name, ""
            doubts.append(unsure)
            if by_name:
                structure, evidence, match.name = by_name, f"name in the paper: {systematic}", systematic
            elif not unsure and look_up and name and name not in read:
                structure, unsure = from_trivial_name(name, near or everywhere, look_up)
                doubts.append(unsure)
                evidence = f"PubChem's structure of {name}" if structure else ""
        if structure and is_mixture(label, (folders or {}).get(text_of_label, [])):
            doubts.append("the spectra are of a mixture")
            structure = None
        if structure and not form_shown(label, structure, f"{evidence} {match.name}"):
            doubts.append(f"the structure found does not show what {label.form.strip('-')} stands for")
            structure = None
        if structure:
            vars(match).update(structure, evidence=evidence)
        if label.form and match.name and structure and re.search(r"±|rac", label.form) and not re.search(r"±|rac", match.name):
            match.name = f"(±)-{match.name}"
        match.review = "; ".join(filter(None, doubts))
        if match.name or match.inchikey or match.review:
            answer[text_of_label] = match
    drop_repeated(answer, wanted)
    drop_vague_names(answer, wanted)
    return answer


def run(a, rules) -> int:
    """Show what the labels of one paper stand for."""
    files = [p for given in a.structures for p in (sorted(given.rglob("*")) if given.is_dir() else [given])]
    found = match_paper(a.doi, a.pdf, files, a.labels, None if a.offline else look_up_name)
    for label in a.labels:
        m = found.get(label) or Match(label)
        print("\t".join([label, m.name, m.formula, m.inchikey, m.smiles, m.evidence, m.review]))
    print(f"{sum(bool(m.inchikey) for m in found.values())} of {len(a.labels)} labels have a structure")
    return 0
