"""What a source says about a sample, written the way nmrXiv describes a study.

Only what the source records is used. A detail that is missing, such as an author, is left out
and never guessed, so that a reader sees that it is not recorded.
"""

from __future__ import annotations

import json
import re
from pathlib import Path, PurePosixPath

from app.modules.dataset.common import read_text

CHEMOTION = "data/publication-metadata.json"
# SPDX identifier to the title and address that nmrXiv gives the licence
LICENCES = {
    "CC0-1.0": ("Creative Commons Zero v1.0 Universal (CC0 1.0)", "https://creativecommons.org/publicdomain/zero/1.0/legalcode"),
    "CC-BY-4.0": ("Creative Commons Attribution 4.0 International (CC BY 4.0)", "https://creativecommons.org/licenses/by/4.0/legalcode"),
    "CC-BY-SA-4.0": ("Creative Commons Attribution Share Alike 4.0 International (CC BY-SA 4.0)",
                     "https://creativecommons.org/licenses/by-sa/4.0/legalcode"),
    "CC-BY-NC-4.0": ("Creative Commons Attribution Non Commercial 4.0 International (CC BY-NC 4.0)",
                     "https://creativecommons.org/licenses/by-nc/4.0/legalcode"),
    # no SPDX licence says this; BMRB's site says it "disseminates (worldwide in the public domain)"
    "public domain": ("Public domain, as stated by BMRB", "https://bmrb.io"),
}
SPDX = {"Creative Commons Attribution-NonCommercial 4.0 International License": "CC-BY-NC-4.0", "CC BY-NC 4.0": "CC-BY-NC-4.0", "CC BY 4.0": "CC-BY-4.0",
        "CC BY-SA 4.0": "CC-BY-SA-4.0", "CC0": "CC0-1.0"}
ACS = {"@type": "Organization", "name": "ACS Publications (Figshare)", "url": "https://acs.figshare.com"}
# 'names; title, J. Nat. Prod. 2024, 10.1021/acs.jnatprod.4c00114.s002', as sources/acs.py writes it
ACS_CREDIT = re.compile(r"(?P<people>.*); (?P<title>[^;]*), [A-Z][^,;\d]* (?P<year>\d{4}), (?P<items>10\.1021/[^;]+)")
FAMILY = re.compile(r"(?P<given>.+?) (?P<family>(?:(?:vander|van|von|der|den|de|la|del|da|dos|di|le|el|ter|ten) )*\S+(?: (?:Jr\.?|Sr\.?|I{2,3}))?)", re.I)
BMRB = {"@type": "Organization", "name": "Biological Magnetic Resonance Data Bank (BMRB)", "url": "https://bmrb.io"}
BMRB_PAPER = {"title": "Biological Magnetic Resonance Data Bank", "doi": "10.1093/nar/gkac1050"}
BMRB_LIBRARY = {"title": "NMR quality control of fragment libraries for screening", "doi": "10.1007/s10858-020-00327-9"}
ZENODO = {"@type": "Organization", "name": "Zenodo", "url": "https://zenodo.org"}
ZENODO_LICENCES = {"cc0": "CC0-1.0", "cc0-1.0": "CC0-1.0", "cc-by-4.0": "CC-BY-4.0", "cc-by-sa-4.0": "CC-BY-SA-4.0", "cc-zero": "CC0-1.0", "cc-by-nc-4.0": "CC-BY-NC-4.0"}
REPOSITORIES = {  # by the prefix of their DOIs
    "10.5281": ZENODO,
    "10.17035": {"@type": "Organization", "name": "Cardiff University", "url": "https://www.cardiff.ac.uk"},
    "10.25442": {"@type": "Organization", "name": "HKU Data Repository", "url": "https://datahub.hku.hk"},
    "10.17877": {"@type": "Organization", "name": "TU Dortmund", "url": "https://data.tu-dortmund.de"},
    "10.48436": {"@type": "Organization", "name": "TU Wien Research Data", "url": "https://researchdata.tuwien.ac.at"},
    "10.6084": {"@type": "Organization", "name": "figshare", "url": "https://figshare.com"},
    "10.11588": {"@type": "Organization", "name": "heiDATA, Heidelberg University", "url": "https://heidata.uni-heidelberg.de"},
    "10.14469": {"@type": "Organization", "name": "Imperial College London", "url": "https://helix.imperial.ac.uk"},
    "10.15125": {"@type": "Organization", "name": "University of Bath", "url": "https://researchdata.bath.ac.uk"},
    "10.25377": {"@type": "Organization", "name": "University of Sussex", "url": "https://sussex.figshare.com"},
    "10.34810": {"@type": "Organization", "name": "CORA. Repositori de Dades de Recerca", "url": "https://dataverse.csuc.cat"},
    "10.34894": {"@type": "Organization", "name": "DataverseNL", "url": "https://dataverse.nl"},
    "10.48420": {"@type": "Organization", "name": "University of Manchester", "url": "https://figshare.manchester.ac.uk"},
    "10.82444": {"@type": "Organization", "name": "University of Warwick", "url": "https://warwick.ac.uk"}}
NPMRD = {"@type": "Organization", "name": "NP-MRD", "url": "https://np-mrd.org"}
NPMRD_PAPER = {"title": "NP-MRD: the Natural Products Magnetic Resonance Database", "doi": "10.1093/nar/gkab1052"}


def as_list(value) -> list:
    return value if isinstance(value, list) else [] if value in (None, "") else [value]


def bare_doi(value: str | None) -> str:
    found = re.search(r"10\.\d{4,9}/\S+$", value or "")
    return found.group(0) if found else ""


def filled(value: dict) -> dict:
    """The entries that say something."""
    return {k: v for k, v in value.items() if v not in (None, "", [], {})}


def licence(spdx: str) -> dict:
    name, url = LICENCES.get(spdx, (spdx, ""))
    return filled({"@type": "CreativeWork", "name": name, "url": url, "@id": spdx}) if spdx else {}


def person(given: str = "", family: str = "", orcid: str = "", affiliation: str = "") -> dict:
    orcid = re.sub(r"^https?://orcid\.org/", "", orcid or "")
    return {"given": given or "", "family": family or "", "affiliation": affiliation or "",
            "orcid": f"https://orcid.org/{orcid}" if orcid else ""}


def molecules(row: dict) -> list[dict]:
    """The compounds of an index row. Several structures are joined by '; ', but one name can contain that."""
    structures = [s for s in (row.get("smiles") or "").split("; ") if s]
    if len(structures) < 2:
        found = filled({"name": row.get("compound_name"), "molecularFormula": row.get("formula"), "smiles": row.get("smiles"),
                        "inChI": row.get("inchi"), "inChIKey": row.get("inchikey")})
        return [found] if found.get("smiles") or found.get("inChI") or found.get("name") else []
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    out = []
    for smiles in structures:
        mol = Chem.MolFromSmiles(smiles)
        out.append({"smiles": smiles} if mol is None else {
            "molecularFormula": CalcMolFormula(mol), "smiles": smiles, "inChI": Chem.MolToInchi(mol), "inChIKey": Chem.MolToInchiKey(mol)})
    return out


def from_chemotion(row: dict, metadata: dict) -> dict:
    """Chemotion publishes schema.org metadata of its own, with a DOI for every analysis."""
    published = metadata["hasPart"] if isinstance(metadata["hasPart"], dict) else metadata["hasPart"][0]
    about = published.get("about") or {}
    analyses = {}
    for a in as_list(about.get("hasPart")):
        spdx = (a.get("license") or {}).get("rightsIdentifier", "") if isinstance(a.get("license"), dict) else ""
        facts = filled({"doi": bare_doi(a.get("@id")), "url": a.get("url"), "licence": spdx, "created": a.get("dateCreated"),
                        "modified": a.get("dateModified"), "published": a.get("datePublished")})
        analyses |= {folder: facts for folder in as_list(a.get("analyses"))}
    molecule = about.get("hasBioChemEntityPart") or {}
    weight = (molecule.get("molecularWeight") or {}).get("value") if isinstance(molecule.get("molecularWeight"), dict) else None
    return {
        "doi": bare_doi(metadata.get("@id")), "url": metadata.get("url"), "description": metadata.get("description"),
        "keywords": [k["name"] if isinstance(k, dict) else k for k in as_list(metadata.get("keywords"))],
        "created": metadata.get("dateCreated"), "modified": metadata.get("dateModified"), "published": metadata.get("datePublished"),
        "publisher": {"@type": "Organization", "name": "Chemotion Repository", "url": "https://www.chemotion-repository.net"},
        "authors": [person(a.get("givenName"), a.get("familyName") or a.get("name"), a.get("identifier"),
                           "; ".join(x.get("name", "") for x in as_list(a.get("affiliation")) if isinstance(x, dict)))
                    for a in as_list(metadata.get("author"))],
        "molecules": [filled({**m, "iupacName": molecule.get("iupacName"), "molecularWeight": round(weight, 4) if weight else None})
                      for m in molecules(row)],
        "analyses": analyses,
    }


def from_acs(row: dict) -> dict:
    """The supporting information of an ACS article on Figshare: its authors, the article, and the DOI of the data."""
    study = {"url": f"https://doi.org/{row['doi']}", "publisher": ACS}
    if not (m := ACS_CREDIT.fullmatch(" ".join(row["credit"].split()))):
        return study
    data = m["items"].split(", ")
    names = m["people"].split("; ")
    split = [(n, FAMILY.fullmatch(n)) for n in names if n]
    return study | {
        # a sample may come from any of several items, so one DOI is given only if there is one
        "doi": data[0] if len(data) == 1 else "", "authors": [person(f["given"], f["family"]) if f else person(family=n) for n, f in split],
        "description": f"Raw NMR data published with the article: {m['title']}", "citations": [{"title": m["title"], "doi": row["doi"]}]}


def from_bmrb(row: dict) -> dict:
    """An entry of BMRB. Its title is among the clues; the fragment library's is that of the article about it."""
    library = BMRB_LIBRARY["title"] in row.get("extra_clues", "").split(";")
    return {
        "licence": "public domain" if row["licence"].startswith("public domain") else row["licence"], "doi": row.get("doi"),
        "url": f"https://bmrb.io/metabolomics/mol_summary/show_data.php?id={row['source_path'].split('/')[0]}", "publisher": BMRB,
        "modified": row.get("version"),
        "authors": [person(*name.split(" ", 1)) for name in row["credit"].split("; ") if name],
        "citations": [BMRB_LIBRARY, BMRB_PAPER] if library else [BMRB_PAPER]}


def credited(name: str) -> dict:
    """An author named as 'family, given' or as 'given family'."""
    family, comma, given = name.partition(",")
    if not comma:
        parts = FAMILY.fullmatch(name)
        given, family = (parts["given"], parts["family"]) if parts else ("", name)
    return person(given.strip(), family.strip())


def from_repository(row: dict) -> dict:
    """A record of Zenodo or a university's repository. The DOI of a paper about it follows the names of its authors."""
    names, _, paper = row["credit"].partition(" (paper: ")
    in_zenodo = row["source"] == "zenodo"  # also where the DOI is the one of the article
    return {
        "licence": ZENODO_LICENCES.get(row["licence"], row["licence"]), "doi": row.get("doi"),
        "url": f"https://zenodo.org/records/{row['source_path'].split('/')[0]}" if in_zenodo else f"https://doi.org/{row['doi']}",
        "publisher": ZENODO if in_zenodo else REPOSITORIES.get(row["doi"].split("/")[0]),
        "modified": row.get("version"),
        "authors": [credited(n) for n in names.split("; ") if n],
        "citations": [{"title": "Article about these data", "doi": paper.rstrip(")")}] if paper else []}


def study_of(row: dict, files: Path, collection: dict | None = None) -> dict:
    """The facts about a sample. `collection` holds what a person stated for a whole source."""
    study = {"id": row["id"], "name": row["original_name"], "licence": SPDX.get(row["licence"], row["licence"]), "molecules": molecules(row)}
    if row["source"] == "chemotion":
        study |= from_chemotion(row, json.loads(read_text(files / CHEMOTION)))
    elif row["source"] == "npmrd":
        study |= {"url": row["source_path"].split("#")[0], "publisher": NPMRD, "citations": [NPMRD_PAPER]}
    elif row["source"] == "bmrb":
        study |= from_bmrb(row)
    elif row["source"] in {"zenodo", "angewandte", "journals", "imperial"}:
        study |= from_repository(row)
    elif row["source"].startswith("acs-"):
        study |= from_acs(row)
    if collection:
        study["licence"] = collection.get("licence") or study["licence"]
        study["authors"] = [person(**a) for a in collection.get("authors", [])]
        if collection.get("publisher"):  # nmrXiv's viewer cites nmrXiv as the publisher where none is named
            study["publisher"] = {"@type": "Organization", "name": collection["publisher"]}
    return filled(study)


def role(author: dict) -> dict:
    name = f"{author['given']} {author['family']}".strip()
    who = {"@type": "Person", "name": name, "givenName": author["given"], "familyName": author["family"],
           "sameAs": author["orcid"], "affiliation": author["affiliation"], "@id": author["orcid"]}
    return {"@type": "Role", "roleName": "Researcher", "author": filled(who)}


def conforms_to(*urls: str) -> list[dict]:
    return [{"@type": "CreativeWork", "@id": u} for u in urls]


def molecule_entry(molecule: dict) -> dict:
    return filled({
        "@type": "MolecularEntity", "@id": molecule.get("inChIKey"),
        "dct:conformsTo": conforms_to("https://bioschemas.org/types/MolecularEntity/0.3-RELEASE-2019_09_02"), **molecule})


def bio_schema(study: dict, datasets: list[dict]) -> dict:
    """bio-schema.json: the keys and their order are nmrXiv's."""
    return filled({
        "@context": "https://schema.org",
        "@type": "Study",
        "@id": study.get("doi"),
        "dct:conformsTo": conforms_to("https://bioschemas.org/types/Study/0.3-DRAFT",
                                      "https://isa-specs.readthedocs.io/en/latest/isamodel.html#study"),
        "name": study["name"],
        "description": study.get("description"),
        "keywords": study.get("keywords"),
        "license": licence(study.get("licence", "")),
        "url": study.get("url"),
        "dateCreated": study.get("created"),
        "dateModified": study.get("modified"),
        "datePublished": study.get("published"),
        "about": filled({
            "@type": "ChemicalSubstance", "@id": study.get("doi"),
            "dct:conformsTo": conforms_to("https://bioschemas.org/types/ChemicalSubstance/0.3-RELEASE-2019_09_02"),
            "name": f"{study['name']}_sample", "url": study.get("url"),
            "hasBioChemEntityPart": [molecule_entry(m) for m in study.get("molecules", [])]}),
        "studyDomain": "Chemistry",
        "publisher": study.get("publisher"),
        "author": [role(a) for a in study.get("authors", [])],
        "citation": [filled({"@type": "ScholarlyArticle", "name": c["title"], "headline": c["title"], "@id": c.get("doi"),
                             "sameAs": f"https://doi.org/{c['doi']}" if c.get("doi") else None}) for c in study.get("citations", [])],
        "hasPart": datasets,
    })


def facts_for(study: dict, origin: str) -> dict:
    """What the source says about the analysis that a file or folder of the original belongs to."""
    parts = PurePosixPath(origin.split(": ")[0]).parts
    return next((facts for folder, facts in study.get("analyses", {}).items() if folder in parts), {})


def scalar(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)  # a JSON string is also a YAML string


def citation_cff(study: dict) -> str:
    """CITATION.cff as nmrXiv writes it. The format demands an author: without one, the publisher is named."""
    lines = ["cff-version: 1.2.0", 'message: "If you use this dataset, please cite it as below."', "type: dataset",
             f"title: {scalar(study['name'])}"]
    if text := re.sub(r"\s+", " ", study.get("description", "")).strip():
        lines.append(f"abstract: {scalar(text if len(text) <= 1000 else text[:1000] + '...')}")
    lines.append("authors:")
    for a in study.get("authors", []):
        known = filled({"family-names": a["family"], "given-names": a["given"], "orcid": a["orcid"], "affiliation": a["affiliation"]})
        lines += [f"{'    ' if n else '  - '}{k}: {scalar(v)}" for n, (k, v) in enumerate(known.items())]
    if not study.get("authors"):
        lines.append(f"  - name: {scalar(study.get('publisher', {}).get('name', 'Not recorded'))}")
    doi, url = study.get("doi"), study.get("url")
    if doi or url:
        lines.append("identifiers:")
    for kind, value in (("doi", doi), ("url", url)):
        if value:
            lines += [f"  - type: {kind}", f"    value: {scalar(value)}"]
    if doi:
        lines.append(f"doi: {scalar(doi)}")
    if site := study.get("publisher", {}).get("url"):
        lines.append(f"repository: {scalar(site)}")
    if url:
        lines.append(f"url: {scalar(url)}")
    if study.get("licence") == "public domain":  # `license` takes SPDX identifiers only
        lines.append(f"license-url: {scalar(LICENCES['public domain'][1])}")
    elif study.get("licence"):
        lines.append(f"license: {scalar(study['licence'])}")
    if study.get("published"):
        lines.append(f"date-released: {study['published'][:10]}")
    return "\n".join(lines) + "\n"
