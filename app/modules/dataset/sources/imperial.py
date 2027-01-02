"""Raw NMR data that chemists of Imperial College London deposit, mostly one entry for each spectrum of a named compound.

imperial.json lists the samples: the DOI of the first entry with '_' for '/', and in `also` the entries with more
spectra of the same compound. `several` marks archives with more than one compound. What an entry is called and which
files it has is read at DataCite. The files come from the repository's public pages, one every ten seconds, as its
robots.txt asks; its API is closed to programs and not used.

The title names the compound, and many entries have its drawing. A structure is taken only if all names that can
be read and all drawings agree.
"""

from __future__ import annotations

import html
import re
import threading
import time
import zipfile
from pathlib import Path
from urllib.parse import unquote

from app.modules.dataset import labels
from app.modules.dataset.common import UsageError
from app.modules.dataset.sources import angewandte, journals, zenodo
from app.modules.dataset.sources.zenodo_groups import Group, group

DATACITE = "https://api.datacite.org/dois/"
PAUSE = 10.0
WANTED = re.compile(r"\.(?:zip|jdf|cdxml?|mol)$", re.I)
OPENING = re.compile(r"^(?:\d: NMR: |(?:NMR (?:Experimental )?data|NMR|NMR spectrum|1H NMR spectrum|full characterisation data|novel synthesis|synthesis) (?:for|of) ?)?"
                     r"(?:compound (?=\d))?", re.I)
CLOSING = re.compile(r"(?:[,.]?\s*(?:\(?(?:1H|13C|19F|11B|31P|199Hg)(?:-(?:1H|13C))?(?: NMR)?\)?|HMBC|HSQC|HMQC|COSY|NOESY|NMR(?: data)?|CDCl3|CD3OD|dmso-d6|"
                     r"(?:keto|enol)(?: form)?|synthesis data|for an undergraduate synthesis laboratory))+[.,\s]*$", re.I)
NUMBER_FIRST = re.compile(r"^(?:compound )?(?:[A-Z]-)?\d{0,2}[A-Za-z]{0,2}\d?(?:-D)?(?::|[,.](?=\s))\s*")
NUMBER_LAST = re.compile(r",? (?:\((?:propofol [^()]*|\d+[a-z]?|\d+-d)\)|\[\([^()]*\)-\d+-d\]|\d+[a-z]?)$")
_turn = threading.Lock()
_last = [0.0]


class Imperial(journals.Journals):
    name = "imperial"
    listed = Path(__file__).with_name("imperial.json")

    def look_up(self, rid: str) -> dict:
        options = self.records[rid]
        dois = [d.replace("_", "/") for d in (rid, *options.get("also", []))]
        entries = [zenodo.get_json(DATACITE + doi)["data"]["attributes"] for doi in dois]
        licences = {licence_of(e) for e in entries}
        record = angewandte.as_record(max(e["updated"] for e in entries), list(dict.fromkeys(c["name"] for e in entries for c in e["creators"])),
                                      next(iter(licences)) if len(licences) == 1 else "", [])
        parts = {}
        for entry in entries:
            for link in entry["relatedIdentifiers"]:
                url = link["relatedIdentifier"]
                if link["relationType"] == "HasPart" and WANTED.search(url):
                    parts[f"{entry['doi'].rpartition('/')[2]}/{unquote(url.rpartition('/')[2])}"] = url
        if options.get("paper"):
            record["metadata"]["related_identifiers"] = [{"identifier": options["paper"]}]
        record["files"] = [{"key": journals.LOOSE, "size": 0, "parts": parts}] if parts else []
        return {**record, "id": rid, "doi": dois[0], "titles": [title_in(e["titles"][0]["title"]) for e in entries]}

    def groups(self, rid: str, file: dict, known: set[str]) -> tuple[str, dict[str, Group]]:
        key, options = f"{rid}/{file['key']}", dict(self.records[rid])
        if not options.pop("several", False):
            options |= {"whole": self.record(rid)["titles"][0], "keep_mixtures": True}
            if f"{rid}/{options['whole']}" in known:
                return key, {options["whole"]: Group(options["whole"], "")}
        local = self.cache / "archives" / rid / "loose.zip"
        local.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(local, "w", zipfile.ZIP_STORED) as out:
            for name, url in file["parts"].items():
                out.writestr(name, in_turn(url))
        flat = local.with_suffix(".flat")
        with zipfile.ZipFile(local) as z, zipfile.ZipFile(flat, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as out:
            for name, info, data in zenodo.walk(z):
                out.writestr(zipfile.ZipInfo(name, info.date_time), data, zipfile.ZIP_DEFLATED)
        flat.replace(local)
        z = zipfile.ZipFile(local)
        self.archives[key], self.locks[key] = z, threading.Lock()
        return key, group(z.namelist(), options, file["key"][:-4])

    def match(self, record: dict, titles: dict[str, str], found: dict[str, list]) -> dict[str, labels.Match]:
        rid = str(record["id"])
        if self.records[rid].get("several"):
            return super().match(record, titles, found)
        names = list(dict.fromkeys(filter(None, map(name_in, record["titles"]))))
        read = labels.read_names([spelled(n) for n in names])
        structures = {s["inchikey"]: (s, "name in the title of the entry") for s in read.values()}
        unread = []
        key = f"{rid}/{journals.LOOSE}"
        folder = self.cache / "drawings" / rid
        if key in self.archives:
            for info in self.archives[key].infolist():
                if Path(info.filename).suffix.lower() in labels.STRUCTURE_FILES and not info.is_dir():
                    target = folder / zenodo.safe(info.filename)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with self.locks[key]:
                        target.write_bytes(self.archives[key].read(info))
        for path in sorted(p for p in folder.rglob("*") if p.is_file()):
            drawn = labels.structures_in(path)
            unread += [path.name] * (len(drawn) != 1)
            for s in drawn:
                structures.setdefault(s["inchikey"], (s, f"structure file {path.name}"))
        title = next(iter(titles.values()))
        match = labels.Match(title, name=names[0] if names else "")
        skeletons = {k.partition("-")[0] for k in structures}
        if len(skeletons) == 1:  # a drawing may leave out the stereochemistry that the name states
            structure, match.evidence = max(structures.values(), key=lambda s: (s[0]["smiles"].count("@") + len(re.findall(r"[/\\]", s[0]["smiles"])), "title" in s[1]))
            for column, value in structure.items():
                setattr(match, column, value)
        elif structures:
            match.review = "the name and the drawings of the entry give different structures"
        elif unread:
            match.review = "the drawing of the entry does not give one structure"
        return {title: match}


def licence_of(entry: dict) -> str:
    """The licence of an entry, among statements about its metadata."""
    found = {(r.get("rightsIdentifier") or "").lower() for r in entry.get("rightsList", [])} - {""}
    return next(iter(found)) if len(found) == 1 else ""


def title_in(title: str) -> str:
    """What an entry's title calls the compound, without the words about the measurement."""
    title = html.unescape(title).strip()
    try:
        title = title.encode("cp1252").decode("utf-8")  # some titles were converted twice
    except UnicodeError:
        pass
    return CLOSING.sub("", OPENING.sub("", title)).strip(" ,.'") or title


def name_in(title: str) -> str:
    """The compound's name, without its number in front or behind."""
    name = NUMBER_LAST.sub("", NUMBER_FIRST.sub("", title)).strip()
    return name if re.search(r"[A-Za-z]{4}", name) else ""


def spelled(name: str) -> str:
    """A name as OPSIN reads it."""
    return re.sub(r"(?<=carboxylate) amide$", "", re.sub(r"deutero", "deuterio", name, flags=re.I))


def in_turn(url: str) -> bytes:
    """A file of the repository, ten seconds after the one before."""
    if not url.startswith("https://helix.imperial.ac.uk/records/"):
        raise UsageError(f"not a file of the repository: {url}")
    with _turn:
        time.sleep(max(0.0, _last[0] + PAUSE - time.time()))
        try:
            with zenodo.request(url) as answer:
                return answer.read()
        finally:
            _last[0] = time.time()
