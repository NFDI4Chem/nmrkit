"""Raw NMR data behind papers of RSC, Nature, Wiley, Thieme and other journals, from the repositories where their authors put it.

journals.json lists the deposits that were looked at, by DOI with '_' for '/'. `left_out` names those that hold no
small molecule measured for its own sake, such as titrations and reactions followed over time. They are read like
the deposits of angewandte.py, from a few more repositories.

Some deposits have no zip file: every file of every experiment lies there by itself. With `loose` they are first
put into one archive here.
"""

from __future__ import annotations

import hashlib
import json
import re
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

from app.modules.dataset.common import is_junk
from app.modules.dataset.sources import angewandte, zenodo
from app.modules.dataset.sources.zenodo_groups import Group, group, readable

DATAVERSE = {**angewandte.DATAVERSE, "10.11588": "https://heidata.uni-heidelberg.de", "10.34810": "https://dataverse.csuc.cat",
             "10.34894": "https://dataverse.nl"}
EPRINTS = {"10.15125": "https://researchdata.bath.ac.uk"}
LICENCE_PAGE = re.compile(r"creativecommons\.org/(?:licenses|publicdomain)/([a-z-]+)/(\d\.\d)")
LOOSE = "files.zip"


class Journals(angewandte.Angewandte):
    name = "journals"
    listed = Path(__file__).with_name("journals.json")

    def look_up(self, rid: str) -> dict:
        prefix, _, suffix = rid.partition("_")
        doi = f"{prefix}/{suffix.replace('_', '/')}"
        options = self.records[rid]
        if prefix == "10.5281":
            record = zenodo.get_json(zenodo.API + suffix.removeprefix("zenodo."))
        elif prefix in DATAVERSE:
            home = DATAVERSE[prefix]
            about = zenodo.get_json(f"{home}/api/datasets/:persistentId/?persistentId=doi:{quote(options.get('spelled', doi))}")["data"]
            record = angewandte.from_dataverse(home, about)
        elif prefix in EPRINTS:
            number = int(suffix.rpartition("-")[2])
            record = from_eprints(zenodo.get_json(f"{EPRINTS[prefix]}/cgi/export/eprint/{number}/JSON/{number}.js"))
        else:
            return super().look_up(rid) | {"doi": doi}
        about = record["metadata"]
        licence = (about.get("license") or {}).get("id") or ""
        if page := LICENCE_PAGE.search(licence):  # a sentence with a link instead of a name
            about["license"] = {"id": f"cc-{page[1]}-{page[2]}"}
        about["related_identifiers"] = [{"identifier": options["paper"]}] if options.get("paper") else []
        if options.get("loose"):
            record["files"] = [{"key": LOOSE, "size": sum(f["size"] for f in record["files"]), "parts": record["files"]}]
        return {**record, "id": rid, "doi": doi}

    def groups(self, rid: str, file: dict, known: set[str]) -> tuple[str, dict[str, Group]]:
        if "parts" not in file:
            return super().groups(rid, file, known)
        key = f"{rid}/{file['key']}"
        parts = {readable(f["key"]): f for f in file["parts"] if not any(is_junk(p) for p in f["key"].split("/"))}
        found = group(list(parts), self.records[rid], file["key"][:-4])
        if all(f"{rid}/{label}" in known for label in found):
            return key, found
        inside = tuple({f"{e}/" for g in found.values() for e in g.experiments})
        single = {name for g in found.values() for name in (*g.experiments, *g.files)}
        wanted = [n for n, f in parts.items() if n in single or n.startswith(inside) or zenodo.wanted_document(n, f["size"])]
        local = self.cache / "archives" / rid / "loose.zip"
        local.parent.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(6) as pool, zipfile.ZipFile(local, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as out:
            for name, data in zip(wanted, pool.map(lambda n: get_whole(parts[n]), wanted)):
                out.writestr(name, data)
        z = zipfile.ZipFile(local)
        self.archives[key], self.locks[key] = z, zenodo.threading.Lock()
        return key, found


def get_whole(file: dict) -> bytes:
    """A small file, compared with the checksum of its repository."""
    with zenodo.request(file["links"]["self"]) as answer:
        data = answer.read()
    if f"md5:{hashlib.md5(data).hexdigest()}" != file["checksum"]:
        raise OSError(f"{file['key']} does not have the checksum that its repository states")
    return data


def from_eprints(about: dict | list) -> dict:
    about = about[0] if isinstance(about, list) else about
    documents = [d for d in about["documents"] if d.get("security", "public") == "public"]
    files = [(f["filename"], f["filesize"], f["hash"], f["uri"]) for d in documents for f in d["files"]]
    names = [", ".join(filter(None, (c["name"]["family"], c["name"]["given"]))) for c in about["creators"]]
    licences = {d["license"] for d in documents if d.get("license")}
    licence = {"cc_by": "cc-by-4.0", "cc0": "cc0-1.0"}.get(next(iter(licences)), "") if len(licences) == 1 else ""
    return angewandte.as_record(about.get("lastmod") or about["datestamp"], names, licence, files)
