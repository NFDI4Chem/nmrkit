"""Hands a checked sample to nmrXiv: the zip file with the original spectra and what describes them, and what nmrXiv answers.

nmrXiv takes samples of other programs at /api/v1/<sender>/upload. It fetches the zip from a link, and publishes the sample as soon as its own
validation passes. So nothing here is called before the person has confirmed exactly these samples.
"""

from __future__ import annotations

import json
import secrets
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath
from typing import Protocol

from app.modules.dataset.bags import folder_name
from app.modules.dataset.common import is_junk
from app.modules.uploads import assigned
from app.modules.uploads.files import STRUCTURES
from app.modules.uploads.structures import molfile

SENDER = "nmr-data"
LICENCES = {"CC0-1.0": "CC0 1.0 (public domain)", "CC-BY-4.0": "CC BY 4.0", "CC-BY-SA-4.0": "CC BY-SA 4.0"}
NEEDS = {"bruker": ("acqus", "acqu", "pdata"), "varian": ("fid", "log", "text", "procpar")}  # by which nmrXiv knows such a folder
PATIENCE = 60  # seconds
LINK_HOURS = 24
DONE = {"PUBLISHED", "FAILED"}


class Problem(Exception):
    """What nmrXiv or the way to it refuses, in words for the person."""


class Unclear(Problem):
    """Nobody knows whether nmrXiv has the sample."""


class Outbox(Protocol):
    """Where nmrXiv can fetch a file for a short time."""

    def put(self, name: str, file: Path) -> str:
        ...

    def remove(self, name: str) -> None:
        ...


class BucketOutbox:
    """A link into the storage that works for a day, for a file that lies there no longer than nmrXiv needs."""

    def __init__(self, s3, bucket: str, prefix: str = "uploads-to-nmrxiv/"):
        self.s3, self.bucket, self.prefix = s3, bucket, prefix

    def put(self, name: str, file: Path) -> str:
        self.s3.upload_file(str(file), self.bucket, self.prefix + name)
        return self.s3.generate_presigned_url("get_object", Params={"Bucket": self.bucket, "Key": self.prefix + name}, ExpiresIn=LINK_HOURS * 3600)

    def remove(self, name: str) -> None:
        self.s3.delete_object(Bucket=self.bucket, Key=self.prefix + name)


def problem_with(folder: Path, experiments: list[dict]) -> str:
    """Why nmrXiv would not recognise an experiment. Files are not made up for it."""
    for e in experiments:
        if missing := [n for n in NEEDS.get(e["form"], ()) if not (folder / e["name"] / n).exists()]:
            return f"nmrXiv cannot read experiment {e['name']}: {', '.join(missing)} missing"
    return ""


def names_there(experiments: list[dict]) -> dict[str, str]:
    """The names in nmrXiv: a plain number says what it is, as in 3_hsqc."""
    return {e["name"]: f"{e['name']}_{e['kind']}" if e["name"].isdigit() and e["kind"] else e["name"] for e in experiments}


def description(sample: dict, details: dict, assigned_rows: list[dict] = ()) -> dict:
    """Like the publication-metadata.json of the electronic lab notebook NOBS, which nmrXiv reads."""
    structure, name = sample["structure"], folder_name(sample["name"])
    compound = sample.get("compound") or sample["name"]
    said = "Fits the structure" if sample["verdict"] == "fits" else f"Looked at by the submitter: {sample['reason']}"
    # nmrXiv leaves out all authors if an ORCID iD comes as a web address.
    authors = [{"@type": "Person", "givenName": a["given"], "familyName": a["family"], **({"identifier": a["orcid"]} if a.get("orcid") else {}),
                **({"affiliation": {"@type": "Organization", "name": a["affiliation"]}} if a.get("affiliation") else {})} for a in details["authors"]]
    text = " ".join(filter(None, [details.get("description", "").strip(), f"Quick check of the NMR dataset browser: {said}."]))
    study = {"@type": "Study", "name": name, "description": text, "license": {"@type": "CreativeWork", "rightsIdentifier": details["licence"]}, "author": authors,
             "keywords": [], "about": {"@type": "ChemicalSubstance", "name": compound, "hasBioChemEntityPart": {
                 "@type": "MolecularEntity", "name": compound, "molecularFormula": structure["formula"], "inChI": structure["inchi"],
                 "inChIKey": structure["inchikey"], "smiles": structure["smiles"]}}}
    datasets = [{"@type": "Dataset", "name": name, "assignments": {"atom_peaks": peaks}} for e, name in names_there(sample["experiments"]).items()
                if (peaks := assigned.peaks_of(assigned_rows, e))]
    if datasets:
        study["about"]["hasPart"] = datasets
    if details.get("doi"):
        study["citation"] = [{"@type": "CreativeWork", "@id": f"https://doi.org/{details['doi']}", "url": f"https://doi.org/{details['doi']}"}]
    return {"@context": "https://schema.org", "@type": "Study", "name": name, "description": text, "license": study["license"], "author": authors, "hasPart": [study]}


def pack(folder: Path, sample: dict, details: dict, target: Path, assigned_rows: list[dict] = (), extras: Path | None = None) -> list[str]:
    """Writes the zip and gives the files in it. Other files that came with the spectra go along only if the person said so, and structure files among them
    never: nmrXiv could take one for the structure of the sample."""
    name, there = folder_name(sample["name"]), names_there(sample["experiments"])
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        z.writestr("sample/publication-metadata.json", json.dumps(description(sample, details, assigned_rows), ensure_ascii=False, indent=1))
        z.writestr(f"sample/{name}/{sample['structure']['inchikey']}.mol", molfile(sample["structure"]["smiles"]))
        if assigned_rows:
            z.writestr(f"sample/{name}/assignments.nmredata.sdf", assigned.nmredata(sample, assigned_rows, there))
        for x in sample.get("extras", []) if extras and details.get("extras") else []:
            if PurePosixPath(x["name"]).suffix.lower() not in STRUCTURES:
                z.write(extras / x["name"], f"sample/{name}/{x['name']}")
        for e in sample["experiments"]:
            place = folder / e["name"]
            for file in sorted(place.rglob("*")) if place.is_dir() else [place]:
                if file.is_file() and not is_junk(file.name):
                    inside = PurePosixPath(there[e["name"]], *file.relative_to(place).parts)
                    z.write(file, f"sample/{name}/{inside}")
        return z.namelist()


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *_):  # the token must not follow to another place
        return None


class NmrXiv:
    def __init__(self, address: str, callback: str):
        """`callback` is the address of this browser, which nmrXiv notes."""
        self.address, self.callback = address.rstrip("/"), callback
        self.opener = urllib.request.build_opener(NoRedirect)

    def _ask(self, path: str, token: str, body: dict | None = None) -> tuple[int, dict]:
        request = urllib.request.Request(self.address + path, data=json.dumps(body).encode() if body else None, method="POST" if body else "GET",
                                         headers={"Accept": "application/json", "Content-Type": "application/json", "Authorization": f"Bearer {token}"})
        try:
            with self.opener.open(request, timeout=PATIENCE) as answer:
                return answer.status, json.loads(answer.read() or b"{}")
        except urllib.error.HTTPError as e:
            try:
                said = json.loads(e.read())
            except ValueError:
                said = {}
            return e.code, said if isinstance(said, dict) else {}
        except (OSError, ValueError) as e:  # no answer, or none that can be read. The request may have arrived all the same.
            raise Unclear("nmrXiv did not answer") from e

    def who(self, token: str) -> str:
        """The name of the person whose token it is."""
        status, said = self._ask("/api/auth/user/info", token)
        if status in {401, 403}:
            raise Problem("nmrXiv does not accept this token")
        if status != 200:
            raise Problem(f"nmrXiv could not check the token ({status})")
        found = said.get("data") or said.get("user") or said
        return " ".join(filter(None, [found.get("first_name"), found.get("last_name")])) or found.get("name") or found.get("username") or "your account"

    def send(self, external: str, link: str, token: str) -> None:
        status, said = self._ask(f"/api/v1/{SENDER}/upload", token, {"external_id": external, "callback_url": self.callback, "zip_url": link})
        if status >= 500:
            raise Unclear(f"nmrXiv had a problem ({status})")
        if status not in {200, 201, 202}:
            raise Problem(f"nmrXiv refused the sample: {said.get('error') or said.get('message') or status}")

    def state(self, external: str, token: str) -> dict:
        """{status, url, doi, identifier}; the status is PUBLISHED once the sample is public, and UNKNOWN if nmrXiv does not have it."""
        status, said = self._ask(f"/api/v1/{SENDER}/status/{urllib.parse.quote(external)}", token)
        if status in {401, 403}:
            raise Problem("nmrXiv does not accept the token any more")
        if status == 404:
            return {"status": "UNKNOWN"}
        if status != 200:
            raise Unclear(f"nmrXiv had a problem ({status})")
        found = said.get("data")
        if isinstance(found, dict):  # still a draft
            return {"status": str(found.get("status") or "RECEIVED")}
        study = found[0] if found else {}
        url = study.get("public_url") or ""
        return {"status": "PUBLISHED" if study.get("is_public") else "PUBLISHING", "identifier": study.get("identifier") or "", "doi": study.get("doi") or "",
                "url": url if url.startswith("https://") else ""}


def new_name() -> str:
    return f"{secrets.token_urlsafe(24)}.zip"
