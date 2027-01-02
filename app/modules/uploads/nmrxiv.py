"""Hands a checked sample to nmrXiv: the zip file with the original spectra and what describes them, and what nmrXiv answers.

nmrXiv takes samples of other programs at /api/v1/<sender>/upload. It fetches the zip from a link, and publishes the sample as soon as its own
validation passes. So nothing here is called before the person has confirmed exactly these samples.
"""

from __future__ import annotations

import json
import secrets
import time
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
# Those of nmrXiv that are made for data and texts, by their SPDX id, with nmrXiv's names for them. It has others for programs and databases.
LICENCES = {
    "CC-BY-4.0": ("Creative Commons Attribution 4.0 International (CC BY 4.0)", "Others may use and change the data, also commercially, if they name you. Recommended by nmrXiv."),
    "CC0-1.0": ("Creative Commons Zero v1.0 Universal (CC0 1.0)", "You give up your rights. Others may use the data for anything, without naming you."),
    "CC-BY-SA-4.0": ("Creative Commons Attribution Share Alike 4.0 International (CC BY-SA 4.0)", "As CC BY, and what others make of the data must have this licence too."),
    "CC-BY-NC-4.0": ("Creative Commons Attribution Non Commercial 4.0 International (CC BY-NC 4.0)", "As CC BY, but not for commercial use."),
    "CC-BY-NC-SA-4.0": ("Creative Commons Attribution Non Commercial Share Alike 4.0 International (CC BY-NC-SA 4.0)", "As CC BY-SA, but not for commercial use."),
}
ROLES = ("Researcher", "ContactPerson", "DataCollector", "DataCurator", "DataManager", "Distributor", "Editor", "HostingInstitution", "Producer", "ProjectLeader", "ProjectManager",
         "RegistrationAgency", "RelatedPerson", "ResearchGroup", "RightsHolder", "Sponsor", "Supervisor", "WorkPackageLeader", "Other")  # as nmrXiv asks for them
RETURN = "/api/uploads/account/return"  # where nmrXiv sends a person back to who connected their account
NEEDS = {"bruker": ("acqus", "acqu", "pdata"), "varian": ("fid", "log", "text", "procpar")}  # by which nmrXiv knows such a folder
PATIENCE = 60  # seconds
LINK_HOURS = 24
DONE = {"PUBLISHED", "FAILED"}
REMEMBERED = 600  # seconds for which we know what nmrXiv can do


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


def authors_of(details: dict) -> list[dict]:
    def one(a: dict) -> dict:
        # nmrXiv leaves out all authors if an ORCID iD comes as a web address.
        place = {"@type": "Organization", "name": a.get("affiliation"), "@id": a.get("ror")}
        more = {"honorificPrefix": a.get("title"), "email": a.get("email"), "roleName": a.get("role"), "identifier": a.get("orcid"),
                "affiliation": {k: v for k, v in place.items() if v} if a.get("affiliation") else None}
        return {"@type": "Person", "givenName": a["given"], "familyName": a["family"], **{k: v for k, v in more.items() if v}}

    return [one(a) for a in details["authors"]]


def citations_of(details: dict) -> list[dict]:
    # One that was waiting before the page asked for more than the DOI has only that.
    found = details.get("citations") or ([{"doi": details["doi"]}] if details.get("doi") else [])
    links = [{"@id": f"https://doi.org/{c['doi']}", "url": f"https://doi.org/{c['doi']}", "doi": c["doi"]} if c.get("doi") else {} for c in found]
    return [{"@type": "ScholarlyArticle", **link, **{k: c[k2] for k, k2 in (("title", "title"), ("authors", "authors"), ("citation_text", "text")) if c.get(k2)}} for c, link in zip(found, links)]


def keywords_of(details: dict) -> list[dict]:
    return [{"@type": "DefinedTerm", "name": k} for k in details.get("keywords", [])]


def study(sample: dict, details: dict, assigned_rows: list[dict] = ()) -> dict:
    structure, name = sample["structure"], folder_name(sample["name"])
    compound = sample.get("compound") or sample["name"]
    said = "Fits the structure" if sample["verdict"] == "fits" else f"Looked at by the submitter: {sample['reason']}"
    text = " ".join(filter(None, [details.get("description", "").strip() if details.get("publish_as") != "project" else "", f"Quick check of the NMR dataset browser: {said}."]))
    made = {"@type": "Study", "name": name, "description": text, "license": {"@type": "CreativeWork", "rightsIdentifier": details["licence"]}, "author": authors_of(details),
            "keywords": keywords_of(details), "about": {"@type": "ChemicalSubstance", "name": compound, "hasBioChemEntityPart": {
                 "@type": "MolecularEntity", "name": compound, "molecularFormula": structure["formula"], "inChI": structure["inchi"],
                 "inChIKey": structure["inchikey"], "smiles": structure["smiles"]}}}
    datasets = [{"@type": "Dataset", "name": name, "assignments": {"atom_peaks": peaks}} for e, name in names_there(sample["experiments"]).items()
                if (peaks := assigned.peaks_of(assigned_rows, e))]
    if datasets:
        made["about"]["hasPart"] = datasets
    if cited := citations_of(details):
        made["citation"] = cited
    return made


def description(samples: list[dict], details: dict, assigned_rows: list[list[dict]]) -> dict:
    """Like the publication-metadata.json of the electronic lab notebook NOBS, which nmrXiv reads."""
    parts = [study(s, details, rows) for s, rows in zip(samples, assigned_rows)]
    whole = {"@context": "https://schema.org", "@type": "Study", "name": parts[0]["name"], "description": parts[0]["description"], "license": parts[0]["license"], "author": parts[0]["author"], "hasPart": parts}
    if details.get("publish_as") == "project":
        whole |= {"name": details["name"], "description": details["description"], "keywords": keywords_of(details), "citation": citations_of(details)}
    return whole


def pack(given: list[tuple[Path, dict, list[dict], Path | None]], details: dict, target: Path) -> list[str]:
    """Writes the zip and gives the files in it. `given` is for each sample its folder, what is known of it, its assigned peaks, and the folder of the other files that
    came with the spectra. Those go along only if the person said so, and structure files among them never: nmrXiv could take one for the structure of the sample."""
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        z.writestr("sample/publication-metadata.json", json.dumps(description([s for _, s, _, _ in given], details, [rows for _, _, rows, _ in given]), ensure_ascii=False, indent=1))
        for folder, sample, assigned_rows, extras in given:
            name, there = folder_name(sample["name"]), names_there(sample["experiments"])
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
        self.can: tuple[float, dict] = (0, {})

    def _ask(self, path: str, token: str, body: dict | None = None, method: str = "", patience: int = PATIENCE) -> tuple[int, dict]:
        request = urllib.request.Request(self.address + path, data=json.dumps(body).encode() if body else None, method=method or ("POST" if body else "GET"),
                                         headers={"Accept": "application/json", "Content-Type": "application/json", **({"Authorization": f"Bearer {token}"} if token else {})})
        try:
            with self.opener.open(request, timeout=patience) as answer:
                return answer.status, json.loads(answer.read() or b"{}")
        except urllib.error.HTTPError as e:
            try:
                said = json.loads(e.read())
            except ValueError:
                said = {}
            return e.code, said if isinstance(said, dict) else {}
        except (OSError, ValueError) as e:  # no answer, or none that can be read. The request may have arrived all the same.
            raise Unclear("nmrXiv did not answer") from e

    def features(self) -> dict:
        """What this nmrXiv can do beyond taking single samples: {connect, publications}. An older one does not know the question."""
        known_until, found = self.can
        if time.monotonic() >= known_until:
            try:
                status, said = self._ask(f"/api/v1/{SENDER}/features", "", patience=5)
                if status in {200, 404}:  # any other answer can be different soon
                    found = {k: said.get(k) is True for k in ("connect", "publications")} if status == 200 else {}
                self.can = time.monotonic() + (REMEMBERED if status in {200, 404} else REMEMBERED / 10), found
            except Unclear:
                self.can = time.monotonic() + REMEMBERED / 10, found
        return found

    # Connecting an account: the person agrees in nmrXiv and comes back with a code, for which this server gets the token.

    def door(self, state: str, challenge: str, orcid: bool) -> str:
        """The page of nmrXiv where the person agrees. With `orcid` they sign in with ORCID there, as they did here."""
        return f"{self.address}/connect/{SENDER}?" + urllib.parse.urlencode({"redirect_uri": self.callback.rstrip("/") + RETURN, "state": state, "code_challenge": challenge, **({"via": "orcid"} if orcid else {})})

    def exchange(self, code: str, verifier: str) -> str:
        status, said = self._ask(f"/api/v1/{SENDER}/token", "", {"code": code, "code_verifier": verifier, "redirect_uri": self.callback.rstrip("/") + RETURN})
        if status != 200 or not isinstance(said.get("token"), str):
            raise Problem("nmrXiv did not connect the account. Please try again.")
        return said["token"]

    def revoke(self, token: str) -> None:
        """A token that nmrXiv made for us stops working. One that the person made stays as it is."""
        self._ask(f"/api/v1/{SENDER}/token", token, method="DELETE", patience=10)

    def who(self, token: str) -> str:
        """The name of the person whose token it is."""
        status, said = self._ask("/api/auth/user/info", token)
        if status in {401, 403}:
            raise Problem("nmrXiv does not accept this token")
        if status != 200:
            raise Problem(f"nmrXiv could not check the token ({status})")
        found = said.get("data") or said.get("user") or said
        return " ".join(filter(None, [found.get("first_name"), found.get("last_name")])) or found.get("name") or found.get("username") or "your account"

    def send(self, external: str, link: str, token: str, details: dict) -> None:
        project = {"publish_as": "project", **({"release_date": details["release_date"]} if details.get("release_date") else {})} if details.get("publish_as") == "project" else {}
        status, said = self._ask(f"/api/v1/{SENDER}/upload", token, {"external_id": external, "callback_url": self.callback, "zip_url": link, **project})
        if status >= 500:
            raise Unclear(f"nmrXiv had a problem ({status})")
        if status not in {200, 201, 202}:
            raise Problem(f"nmrXiv refused the sample: {said.get('error') or said.get('message') or status}")

    def state(self, external: str, token: str) -> dict:
        """{status, samples, project}. The status is PUBLISHED once the samples are public, EMBARGO if they wait for their date, and UNKNOWN if nmrXiv does not have them.
        `samples` has {name, url, doi, identifier} of each, `project` the same of the publication that they form together."""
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

        def about(item: dict, url: str) -> dict:
            return {"name": item.get("name") or "", "identifier": str(item.get("identifier") or ""), "doi": item.get("doi") or "", "url": url if (url or "").startswith("https://") else ""}

        samples = found or []
        project = said.get("project") or {}
        public = bool(samples) and all(s.get("is_public") for s in samples)
        return {"status": "PUBLISHED" if public else "EMBARGO" if project.get("status") == "embargo" else "PUBLISHING", "samples": [about(s, s.get("public_url")) for s in samples],
                "project": about(project, project.get("url")) if project else None}


def new_name() -> str:
    return f"{secrets.token_urlsafe(24)}.zip"
