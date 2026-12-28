"""Get the articles whose text is open, so that `dataset match` can read the names of compounds in them.

The supporting information of many papers shows spectra and compound numbers only, and the names are in the article.
For every paper with samples that have no structure this asks Europe PMC whether PubMed Central has the article, and
takes the text from PubMed Central's open data on AWS. Articles you have yourself go into the same folder as PDF files
under any name: `dataset match --articles` recognises them by the DOI on their first pages.
"""

from __future__ import annotations

import json
import re
import subprocess
import urllib.error
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from app.modules.dataset.common import UsageError

EUROPE_PMC = "https://www.ebi.ac.uk/europepmc/webservices/rest/search?"
OPEN_DATA = "https://pmc-oa-opendata.s3.amazonaws.com/"
AT_ONCE = 40
DOI = re.compile(r"10\.\d{4,9}/[\w.()/-]*\w")
IN_XML = re.compile(rb'<article-id pub-id-type="doi">\s*([^<\s]+)')


def doi_of(path: Path) -> list[str]:
    """The DOIs in the head of an article: the first one is most likely its own."""
    if path.suffix.lower() == ".xml":
        found = IN_XML.search(path.read_bytes())
        return [found[1].decode().lower()] if found else []
    try:
        text = subprocess.run(["pdftotext", "-l", "2", "-enc", "UTF-8", str(path), "-"], capture_output=True, timeout=60, check=False).stdout
    except FileNotFoundError as e:
        raise UsageError("reading PDF files needs pdftotext (package poppler-utils)") from e
    except subprocess.TimeoutExpired:
        return []
    return list(dict.fromkeys(d.lower() for d in DOI.findall(text.decode("utf-8", "replace"))))


def articles_in(folder: Path, papers: set[str]) -> dict[str, list[Path]]:
    """DOI, as in `papers`, to the articles in a folder. Says which files belong to none of the papers."""
    known = {doi.lower(): doi for doi in papers}
    found: dict[str, list[Path]] = {}
    for path in sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in {".pdf", ".xml"}):
        doi = next((known[d] for d in doi_of(path) if d in known), "")
        if doi:
            found.setdefault(doi, []).append(path.resolve())
        elif path.suffix.lower() == ".pdf":
            print(f"{path.name}: not an article of a paper with samples to match")
    return found


def in_pubmed_central(dois: list[str]) -> dict[str, str]:
    """DOI to the number in PubMed Central, for the papers that are there."""
    from app.modules.dataset.sources.acs import ask

    found = {}
    for n in range(0, len(dois), AT_ONCE):
        query = " OR ".join(f'DOI:"{d}"' for d in dois[n:n + AT_ONCE])
        with ask(EUROPE_PMC + urllib.parse.urlencode({"query": query, "format": "json", "pageSize": 100})) as answer:
            found |= {r["doi"].lower(): r["pmcid"] for r in json.load(answer)["resultList"]["result"] if r.get("pmcid") and r.get("doi")}
    return found


def take(doi: str, number: str, folder: Path) -> bool:
    """Save the newest version of an article. False if its text is not open."""
    from app.modules.dataset.sources.acs import ask

    target = folder / (re.sub(r"[^\w.-]", "_", doi) + ".xml")
    if target.is_file():
        return True
    with ask(OPEN_DATA + "?" + urllib.parse.urlencode({"list-type": 2, "prefix": number + "."})) as answer:
        keys = re.findall(r"<Key>([^<]+\.xml)</Key>", answer.read().decode())
    if not keys:
        return False
    newest = max(keys, key=lambda k: int(re.search(r"\.(\d+)\.xml$", k)[1]))
    with ask(OPEN_DATA + newest) as answer:
        text = answer.read()
    if b"<body" not in text:
        return False
    target.write_bytes(text)
    return True


def run(a, rules, s3=None) -> int:
    from app.modules.dataset.importer import ORIGINAL
    from app.modules.dataset.storage import connect
    from app.modules.dataset.tables import read_table

    rows = read_table(s3 or connect(), a.bucket, ORIGINAL)[0]
    if unknown := set(a.sources) - {r["source"] for r in rows}:
        raise UsageError(f"no samples of {', '.join(sorted(unknown))}")
    dois = sorted({r["doi"].lower() for r in rows if r["source"] in a.sources and r["doi"] and not r["inchikey"]})
    a.articles.mkdir(parents=True, exist_ok=True)
    there = in_pubmed_central(dois)
    failed = 0

    def get(doi: str) -> bool:
        nonlocal failed
        try:
            return take(doi, there[doi], a.articles)
        except (urllib.error.URLError, OSError) as e:
            failed += 1
            print(f"FAILED  {doi}: {e}")
            return False

    with ThreadPoolExecutor(8) as pool:
        saved = sum(pool.map(get, there))
    print(f"{len(dois)} papers have samples without a structure; the text of {saved} is open and now in {a.articles}")
    return 1 if failed else 0
