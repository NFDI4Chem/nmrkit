"""Published nmrXiv samples, from the BagIt archives that nmrXiv keeps in its public bucket. Only read, never changed."""

from __future__ import annotations

import datetime as dt
import io
import json
import re
import urllib.request
import zipfile
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from app.modules.dataset.sources import Sample, Source
from app.modules.dataset.storage import connect, md5

BUCKET = "nmrxiv-public"
PREFIX = "archive/"
BAG = re.compile(r"^archive/(S\d+)\.zip$")
PUBLIC_LIST = "https://nmrxiv.org/api/v1/list/samples?page={}"
UNCLEAR = re.compile(r"©|\bunknown\b|specified in the description", re.I)
READ_AHEAD = 1 << 17


class RemoteFile(io.RawIOBase):
    """An object in the bucket that is read in parts, so that a bag's metadata does not cost the whole bag."""

    def __init__(self, s3, key: str, size: int) -> None:
        self.s3, self.key, self.size, self.at = s3, key, size, 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.at

    def seek(self, offset: int, whence: int = 0) -> int:
        self.at = offset + (0, self.at, self.size)[whence]
        return self.at

    def readinto(self, buffer) -> int:
        end = min(self.at + len(buffer), self.size)
        if self.at >= end:
            return 0
        answer = self.s3.get_object(Bucket=BUCKET, Key=self.key, Range=f"bytes={self.at}-{end - 1}")
        data = answer["Body"].read()
        buffer[:len(data)] = data
        self.at += len(data)
        return len(data)


def list_page(number: int) -> dict:
    request = urllib.request.Request(PUBLIC_LIST.format(number), headers={"User-Agent": "nmrkit"})
    with urllib.request.urlopen(request, timeout=120) as answer:
        return json.load(answer)


def public_samples(page=list_page) -> dict[str, str]:
    """The number of every sample that nmrXiv lists as public, with the CAS numbers it gives."""
    first = page(1)
    with ThreadPoolExecutor(3) as pool:
        pages = [first, *pool.map(page, range(2, first["meta"]["last_page"] + 1))]
    return {s["identifier"].rsplit(":", 1)[1]: joined(m.get("cas") for m in s.get("molecules") or [])
            for p in pages for s in p["data"] if s.get("identifier") and s.get("is_public")}


def joined(values) -> str:
    return "; ".join(dict.fromkeys(str(v).strip() for v in values if v and str(v).strip()))


def person(role: dict) -> str:
    return (role.get("author") or role).get("name", "")


def licence_limits(licence: str) -> tuple[str, str]:
    """(limits on sharing an anonymised copy, reason to make none) for a licence as nmrXiv words it."""
    if not licence or UNCLEAR.search(licence):
        return "", "no clear licence"
    if "No Derivatives" in licence:
        return "internal only: the licence does not allow sharing changed copies", ""
    return "", ""


def describe(number: str, study: dict | None, size: int, etag: str) -> Sample:
    """What bio-schema.json says about the sample."""
    sample = Sample(path=f"https://nmrxiv.org/{number}", title=number, version=f"md5 {etag}, {size} bytes")
    if not study:
        sample.review = "the bag has no metadata: compound, authors and licence are unknown"
        sample.hold = "no clear licence"
        return sample
    licence = study.get("license") or {}
    sample.licence = licence.get("name", "") if isinstance(licence, dict) else str(licence)
    sample.sharing, sample.hold = licence_limits(sample.licence)
    project = study.get("isPartOf") or {}
    people = joined(person(a) for a in study.get("author") or [] if a)
    sample.credit = joined([people, project.get("name")])
    sample.doi = study.get("@id", "")
    if modified := study.get("dateModified"):
        sample.version = f"{modified}, {sample.version}"
    molecules = (study.get("about") or {}).get("hasBioChemEntityPart") or []
    molecules = [m for m in molecules if m]
    for field, key in (("name", "iupacName"), ("smiles", "smiles"), ("inchi", "inChI"), ("inchikey", "inChIKey"),
                       ("formula", "molecularFormula")):
        setattr(sample, field, joined(m.get(key) or (m.get("name") if key == "iupacName" else "") for m in molecules))
    sample.title = study.get("name") or number
    datasets = [d.get("name", "") for d in study.get("hasPart") or [] if d]
    words = [sample.title, *(m.get("name") for m in molecules), *(re.sub(r"\[[^\]]*\]$", "", d) for d in datasets)]
    sample.clues = ";".join(dict.fromkeys(w.strip().replace(";", " ") for w in words if w and w.strip()))
    if len(molecules) != 1:
        sample.review = f"{len(molecules)} compounds listed" if molecules else "no compound listed"
    return sample


class NmrXiv(Source):
    name = "nmrxiv"
    names_compounds = True

    def __init__(self, cache: Path | None = None, s3=None, today: str | None = None, public=public_samples) -> None:
        super().__init__(cache)
        self.s3 = s3 or connect()
        self.public = public
        self.today = today or dt.date.today().isoformat()

    def study(self, entry: tuple[str, int, str]) -> dict | None:
        key, size, _ = entry
        with zipfile.ZipFile(io.BufferedReader(RemoteFile(self.s3, key, size), READ_AHEAD)) as bag:
            name = next((n for n in bag.namelist() if n.endswith("/nmrxiv-meta/bio-schema.json")), None)
            return json.loads(bag.read(name)) if name else None

    def samples(self, known: set[str] = frozenset()) -> Iterator[Sample]:
        pages = self.s3.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=PREFIX)
        entries = [(o["Key"], o["Size"], o["ETag"].strip('"')) for page in pages for o in page.get("Contents", [])
                   if BAG.match(o["Key"])]
        entries.sort(key=lambda e: int(BAG.match(e[0])[1][1:]))
        public = self.public()
        embargoed = hidden = 0
        with ThreadPoolExecutor(16) as pool:
            for entry, study in zip(entries, pool.map(self.study, entries)):
                number = BAG.match(entry[0])[1]
                if ((study or {}).get("datePublished") or "")[:10] > self.today:
                    embargoed += 1
                elif number not in public:
                    hidden += 1
                else:
                    sample = describe(number, study, entry[1], entry[2])
                    sample.cas = public[number]
                    yield sample
        print(f"{self.name}: left out {embargoed} with a release date in the future, {hidden} that nmrXiv does not list as public")

    def fetch(self, sample: Sample, folder: Path) -> None:
        number = sample.path.rsplit("/", 1)[1]
        target = folder / f"{number}.zip"
        self.s3.download_file(BUCKET, f"{PREFIX}{number}.zip", str(target))
        size = int(re.search(r"(\d+) bytes$", sample.version)[1])
        etag = re.search(r"md5 ([0-9a-f]+)(-\d+)?,", sample.version)
        if target.stat().st_size != size or (not etag[2] and md5(target) != etag[1]):
            raise OSError(f"{number}.zip did not arrive intact")
