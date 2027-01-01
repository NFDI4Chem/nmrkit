"""A test on other laboratories: peak lists from open papers that are newer than all training data.

NMRexp ends in January 2025. Europe PMC is asked for articles under CC BY that came out later and report 13C spectra, and
their texts are taken from PubMed Central's open data. Structures come from the systematic names, read by OPSIN. An entry
is used only if its formula is the one that the paper gives for the mass, and the lists then have to pass the same checks as
those of NMRexp. CSP5 and our models are not asked, so the choice favours none.
"""

from __future__ import annotations

import html
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import warnings
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from app.modules.hose.shiftmodel.entries import from_paper

SEARCH = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
TEXTS = "https://pmc-oa-opendata.s3.amazonaws.com"
ASKED = 'OPEN_ACCESS:y AND FIRST_PDATE:[{since} TO {until}] AND "13C NMR" AND "HRMS" AND LICENSE:"cc by"'

HYPHENS = str.maketrans({**dict.fromkeys("‐‑‒–—−", "-"), **dict.fromkeys("′’ʹ‘`", "'"), **dict.fromkeys("″”“", "''"), "\u00ad": None, "\u200b": None, "\ufeff": None,
                         **dict.fromkeys("\u00a0\u2009\u202f\u2002\u2003\n\t\r", " ")})
CARBON = re.compile(r"13\s*C\s*(?:\{\s*1?\s*H\s*\}|\(\s*1?\s*H\s*\))?[\s-]*(?:APT |DEPTQ? )?NMR")
PROTON = re.compile(r"(?<!\d)1\s*H[\s-]*NMR")
NEXT = re.compile(r"(?:\d+\s*[A-Z][a-z]?\s*(?:\{[^}]*\})?[\s-]*NMR)|HR[\s-]*(?:ESI|MS|EI|APCI|FAB|LC)|\bHPLC\b|\bIR\b|\bLC[\s-]?MS|\bMS\b|\bESI|\bAnal\b|\bm/z|\bCalcd|\bElemental")
SOLVENTS = (("dmso", "DMSO-d6"), ("cdcl3", "CDCl3"), ("chloroform", "CDCl3"), ("cd3od", "CD3OD"), ("methanol", "CD3OD"), ("meod", "CD3OD"), ("acetone", "acetone-d6"),
            ("cd2cl2", "CD2Cl2"), ("c6d6", "C6D6"), ("benzene", "C6D6"), ("cd3cn", "CD3CN"), ("acetonitrile", "CD3CN"), ("d2o", "D2O"), ("thf", "THF-d8"), ("toluene", "toluene-d8"), ("dmf", "DMF-d7"))
FORMULA = re.compile(r"(?<![A-Za-z0-9])C\d+H\d+(?:[A-Z][a-z]?\d*)*")
NUMBER = re.compile(r"\s*(-?\d{1,3}\.\d{1,3})(?!\d)")


def read(url: str) -> bytes | None:
    """None if there is no such file."""
    for again in range(4):
        try:
            with urllib.request.urlopen(url, timeout=60) as answer:
                return answer.read()
        except urllib.error.HTTPError as error:
            if error.code in (403, 404):
                return None
        except OSError:
            pass
        time.sleep(2 * (again + 1))
    raise OSError(f"no answer from {url}")


def fetch(folder: Path, since: str, until: str, jobs: int = 16) -> None:
    """articles.json and the texts as xml/PMC....xml. What is there is not fetched again."""
    (folder / "xml").mkdir(parents=True, exist_ok=True)
    if not (listed := folder / "articles.json").exists():
        found, mark, last = [], "*", None
        while mark and mark != last:
            page = json.loads(read(f"{SEARCH}?" + urllib.parse.urlencode({"query": ASKED.format(since=since, until=until), "format": "json", "pageSize": 1000, "resultType": "lite", "cursorMark": mark})))
            found += [{k: x.get(k, "") for k in ("pmcid", "doi", "journalTitle", "firstPublicationDate")} for x in page["resultList"]["result"] if x.get("pmcid")]
            last, mark = mark, page.get("nextCursorMark")
        listed.write_text(json.dumps(found, indent=0))

    def one(name: str) -> None:
        if not (file := folder / "xml" / f"{name}.xml").exists():
            for version in (1, 2, 3):
                if text := read(f"{TEXTS}/{name}.{version}/{name}.{version}.xml"):
                    file.write_bytes(text)
                    return

    with ThreadPoolExecutor(jobs) as pool:
        list(pool.map(one, [x["pmcid"] for x in json.loads(listed.read_text())]))


def plain(xml: str) -> str:
    return re.sub(r" +", " ", html.unescape(re.sub(r"<[^>]+>", "", re.sub(r"<(xref|sup)[^>]*>\s*\[?<?[^<]*\]?\s*</xref>", "", xml))).translate(HYPHENS)).strip()


def inner_out(text: str) -> str:
    """Without what is in brackets."""
    while (shorter := re.sub(r"\([^()]*\)|\[[^\[\]]*\]", " ", text)) != text:
        text = shorter
    return text


def section(text: str, start: re.Pattern) -> tuple[str, str] | None:
    """The head of a spectrum's report, up to the first shift, and its peaks."""
    if not (begin := start.search(text)) or start.search(text, begin.end()):  # two spectra: two compounds or solvents
        return None
    rest = text[begin.end():]
    rest = rest[:end.start()] if (end := NEXT.search(rest)) else rest
    head = re.match(r"(?:\s*\([^()]*(?:\([^()]*\)[^()]*)*\)|[^\d(]|\d+(?:\.\d+)?\s*(?:MHz|K\b|°)|(?<=[A-Za-z-])\d+|\d+(?=[A-Z]))*", rest)
    return rest[:head.end()], rest[head.end():]


def solvent(head: str) -> str | None:
    named = {right for written, right in SOLVENTS if written in re.sub(r"\s", "", head).lower()}
    return named.pop() if len(named) == 1 else None


def carbons(peaks: str) -> list[tuple]:
    """In the form of NMRexp's column NMR_processed."""
    found, text = [], inner_out(peaks)
    while (one := NUMBER.match(text)):
        found.append((float(one[1]), None, None))
        rest = re.match(r"\s*(?:[×x]\s*\d\s*C?|\d\s*[×x]\s*C?|[A-Za-z]{1,4}\b)?\s*(?:,|;|and\b)+\s*(?:and\b)?", text[one.end():])
        if not rest:
            break
        text = text[one.end() + rest.end():]
    return found


def hydrogens(peaks: str) -> list[tuple]:
    found = []
    for one in re.finditer(r"(\d{1,2}\.\d{1,3})(?:\s*-\s*(\d{1,2}\.\d{1,3}))?\s*(?:ppm)?\s*\(((?:[^()]|\([^()]*\))*)\)", peaks):
        if many := re.search(r"(?<![\w'-])(\d{1,2})\s*H(?![\w-])", one[3]):
            found.append(("m", [], f"{many[1]}H", float(one[1]), float(one[2] or one[1])))
    return found


def names(text: str, titles: list[str]) -> list[str]:
    """What may be the compound's name: the start of the paragraph, or the heading above it."""
    begin = PROTON.search(text) or CARBON.search(text)
    found = []
    for s in (text[:begin.start()][:400] if begin else "", *titles):
        s = re.sub(r"^(?:Synthesis of|Preparation of|Compound \S+[:,.]?|\(?\d+[a-z]{0,2}\)?[.:,])\s*", "", s.strip())
        cuts = [m.start() for m in re.finditer(r"\s*[\[(](?:compound )?[A-Z]{0,4}-?\d+[A-Za-z]{0,3}'*[\])]|[.:;,]\s|\s\d+[a-z]{0,2}\b|\s(?:was|as|is)\b", s)][:4]
        found += [s[:n] for n in cuts] + [s]
    return [n for n in dict.fromkeys(x.strip(" .,:;") for x in found) if 8 <= len(n) <= 300 and re.search(r"[a-z]{3}", n)]


def paragraphs(xml: str) -> Iterator[tuple[str, list[str]]]:
    """Each paragraph with the heading and the paragraph before it, if these are short."""
    before: list[str] = []
    for kind, content in re.findall(r"<(p|title)(?:\s[^>]*)?>(.*?)</\1>", xml, re.DOTALL):
        text = plain(content)
        if kind == "p":
            yield text, before[-2:][::-1]
        before = [*before[-1:], text] if len(text) < 300 else []


def reports(folder: Path) -> Iterator[dict]:
    """A compound's names, formulas and peak lists, as the papers give them."""
    for article in json.loads((folder / "articles.json").read_text()):
        if not (file := folder / "xml" / f"{article['pmcid']}.xml").exists():
            continue
        for text, titles in paragraphs(file.read_text(encoding="utf-8")):
            if not CARBON.search(text):
                continue
            lists = []
            for nucleus, start, parse in (("13C", CARBON, carbons), ("1H", PROTON, hydrogens)):
                if (found := section(text, start)) and (kind := solvent(found[0])) and (peaks := parse(found[1])):
                    lists.append((nucleus, kind, repr(peaks)))
            formulas = {f for t in (text, re.sub(r"(?<=[A-Za-z\d]) (?=\d)", "", text)) for f in FORMULA.findall(t)}
            if lists and formulas:
                yield {"doi": article["doi"] or article["pmcid"], "names": names(text, titles), "formulas": formulas, "lists": lists}


def counted(formula: str) -> Counter:
    atoms: Counter = Counter()
    for element, many in re.findall(r"([A-Z][a-z]?)(\d*)", formula):
        atoms[element] += int(many or 1)
    return atoms


def same_compound(formula: str, written: set[str]) -> bool:
    """Whether the paper gives this formula, or that of its ion with a proton, sodium, potassium or ammonium."""
    own = counted(formula)
    for other in map(counted, written):
        more = {e: other[e] - own[e] for e in {*other, *own} if other[e] != own[e]}
        if more in ({}, {"H": 1}, {"H": -1}, {"Na": 1}, {"K": 1}, {"N": 1, "H": 4}):
            return True
    return False


def structures_of(found: list[dict]) -> list[str | None]:
    """The structure of each report, as SMILES."""
    from py2opsin import py2opsin

    every = sorted({n for r in found for n in r["names"]})
    read_names = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # it lists every name that it cannot read
        for n in range(0, len(every), 5000):
            read_names.update(zip(every[n:n + 5000], py2opsin(every[n:n + 5000])))
    chosen = []
    for report in found:
        fitting = []
        for name in report["names"]:
            mol = Chem.MolFromSmiles(read_names[name]) if read_names[name] else None
            if mol is not None and same_compound(CalcMolFormula(mol), report["formulas"]):
                fitting.append(Chem.MolToSmiles(mol))
        chosen.append(fitting[0] if len(set(fitting)) == 1 else None)
    return chosen


def entries(found: list[dict], structures: list[str | None], known: frozenset[str]) -> tuple[list[dict], Counter]:
    """One list for each new constitution, nucleus and solvent, if it is complete. `known` are the constitutions that a model may have seen."""
    counts, lists, rows = Counter(reports=len(found), named=sum(s is not None for s in structures)), {}, []
    for report, smiles in zip(found, structures):
        for n, (nucleus, kind, peaks) in enumerate(report["lists"] if smiles else []):
            lists.setdefault(smiles, []).append((f"{report['doi']}#{n}", nucleus, kind, report["doi"], peaks))
    made, checks = from_paper(sorted(lists.items()), known, "paper")
    counts.update(checks)
    seen = set()
    for e in made:
        if (key := (e.skeleton, e.nucleus, e.solvent)) not in seen:
            seen.add(key)
            rows.append({**e._asdict(), "compound_id": e.skeleton})
    counts["entries"] = len(rows)
    return rows, counts
