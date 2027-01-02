"""Raw NMR data of papers in Angewandte Chemie, from the repositories where their authors put it.

The journal keeps no raw data itself. angewandte.json lists the deposits a person or Claude has looked at, by DOI
with '_' for '/', each with its paper. They are read like Zenodo records (see zenodo.py), so what other
repositories say about a deposit is brought into the form that Zenodo uses.
"""

from __future__ import annotations

from pathlib import Path
from urllib.parse import quote

from app.modules.dataset.common import UsageError
from app.modules.dataset.sources import zenodo

DATAVERSE = {"10.17877": "https://data.tu-dortmund.de"}
INVENIO = {"10.48436": "https://researchdata.tuwien.at"}
FIGSHARE = "https://api.figshare.com/v2/articles/"  # also answers for the universities that use Figshare


class Angewandte(zenodo.Zenodo):
    name = "angewandte"
    listed = Path(__file__).with_name("angewandte.json")

    def look_up(self, rid: str) -> dict:
        doi, options = rid.replace("_", "/", 1), self.records[rid]
        prefix, _, suffix = doi.partition("/")
        if prefix == "10.5281":
            record = zenodo.get_json(zenodo.API + suffix.removeprefix("zenodo."))
        elif "figshare" in options:
            record = from_figshare(zenodo.get_json(f"{FIGSHARE}{options['figshare']}"))
        elif prefix in DATAVERSE:
            home = DATAVERSE[prefix]
            record = from_dataverse(home, zenodo.get_json(f"{home}/api/datasets/:persistentId/?persistentId=doi:{quote(doi)}")["data"])
        elif prefix in INVENIO:
            api = f"{INVENIO[prefix]}/api/records/{suffix}"
            record = from_invenio(zenodo.get_json(api), zenodo.get_json(f"{api}/files"))
        else:
            raise UsageError(f"{self.name}: no way to read {doi}")
        wanted = options.get("archives")
        record["files"] = [f for f in record["files"] if not wanted or f["key"] in wanted]
        record["metadata"]["related_identifiers"] = [{"identifier": options["paper"]}] if options.get("paper") else []
        return {**record, "id": rid, "doi": doi}


def as_record(modified: str, creators: list[str], licence: str, files: list[tuple[str, int, str, str]]) -> dict:
    return {
        "modified": modified,
        "metadata": {"creators": [{"name": name} for name in creators], "license": {"id": licence.lower().replace(" ", "-")}},
        "files": [{"key": key, "size": size, "checksum": f"md5:{md5}", "links": {"self": url}} for key, size, md5, url in files]}


def from_figshare(about: dict) -> dict:
    files = [(f["name"], f["size"], f["computed_md5"], f["download_url"]) for f in about["files"]]
    return as_record(about["modified_date"], [a["full_name"] for a in about["authors"]], (about.get("license") or {}).get("name") or "", files)


def from_dataverse(home: str, about: dict) -> dict:
    version = about["latestVersion"]
    fields = {f["typeName"]: f["value"] for f in version["metadataBlocks"]["citation"]["fields"]}
    files = []
    for entry in version["files"]:
        file, folder = entry["dataFile"], entry.get("directoryLabel")
        files.append((f"{folder}/{file['filename']}" if folder else file["filename"], file["filesize"], file["md5"], f"{home}/api/access/datafile/{file['id']}"))
    licence = version.get("license") or version.get("termsOfUse") or ""
    return as_record(version["releaseTime"], [a["authorName"]["value"] for a in fields["author"]],
                     licence.get("name", "") if isinstance(licence, dict) else licence, files)


def from_invenio(about: dict, listing: dict) -> dict:
    files = [(e["key"], e["size"], e["checksum"].removeprefix("md5:"), e["links"]["content"]) for e in listing["entries"]]
    metadata = about["metadata"]
    return as_record(about["updated"], [c["person_or_org"]["name"] for c in metadata["creators"]],
                     next((r.get("id") or "" for r in metadata.get("rights", [])), ""), files)
