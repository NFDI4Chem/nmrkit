"""Package anonymised samples as BagIt bags, laid out like the ones nmrXiv publishes.

A bag is built from anonymised/<id>/ alone, so nothing in it can come from original/::

    ROOT/standardised/index.csv                           the rows of anonymised/index.csv, and checksums
    ROOT/standardised/<id>/bagit.txt, bag-info.txt, manifest-sha256.txt, tagmanifest-sha256.txt
    ROOT/standardised/<id>/data/<id>/                     the anonymised files, byte for byte
    ROOT/standardised/<id>/data/<id>/nmrxiv-meta/         <id>.nmrium and bio-schema.json
"""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import shutil
import tempfile
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

from app.modules.dataset import varian
from app.modules.dataset.anonymise import PUBLIC_COLUMNS
from app.modules.dataset.bruker import parameter
from app.modules.dataset.common import Blocked, UsageError, files_of, manifest_of, natural, read_text, sha256, tree_digest
from app.modules.dataset.reader import experiments_in, parse, reader_command
from app.modules.dataset.registry import ID_RE, pick, read_csv, write_csv

META = "nmrxiv-meta"
BAG_COLUMNS = [*PUBLIC_COLUMNS, "not_in_viewer", "files", "bytes", "anonymised_sha256", "manifest_sha256", "bag_version"]
BAG_VERSION = "2"  # raise it when the bag of an unchanged sample would come out differently
BAGIT_TXT = "BagIt-Version: 1.0\nTag-File-Character-Encoding: UTF-8\n"
TAG_FILES = ["bag-info.txt", "bagit.txt", "manifest-sha256.txt"]
OBO = "http://purl.obolibrary.org/obo/"
# Names and terms as nmrXiv writes them, keyed by the experiment name that nmr-cli reports.
TECHNIQUES = {
    "cosy": ("correlation spectroscopy", "CHMO:0000599"),
    "dept": ("distortionless enhancement with polarization transfer", "CHMO:0000596"),
    "hmbc": ("heteronuclear multiple bond coherence", "CHMO:0000601"),
    "hmqc": ("heteronuclear multiple quantum coherence", "CHMO:0000603"),
    "hsqc": ("heteronuclear single quantum coherence", "CHMO:0000604"),
}
ONE_PULSE = {"1H": "CHMO:0000593", "13C": "CHMO:0000595"}
# Property name, term, key in the spectrum's info, unit
VARIABLES = [
    ("NMR solvent", "NMR:1000330", "solvent", None),
    ("acquisition nucleus", "NMR:1400083", "nucleus", None),
    ("NMR spectrum by dimensionality", "NMR:1000117", "dimension", None),
    ("NMR probe", "OBI:0000516", "probeName", None),
    ("Temperature", "NCIT:C25206", "temperature", OBO + "UO_0000012"),
    ("irradiation frequency", "NMR:1400026", "originFrequency", OBO + "UO_0000325"),
    ("magnetic field strength", "NMR:1400253", "fieldStrength", OBO + "UO_0000228"),
    ("number of scans", "NMR:1400087", "numberOfScans", "scans"),
    ("nuclear magnetic resonance pulse sequence", "CHMO:0001841", "pulseSequence", None),
    ("Spectral Width", "NCIT:C156496", "spectralWidth", OBO + "UO_0000169"),
    ("number of data points", "NMR:1000176", "numberOfPoints", "points"),
    ("relaxation time measurement", "FIX:0000202", "relaxationTime", OBO + "UO_0000010"),
]


def as_list(value) -> list:
    return value if isinstance(value, list) else [value]


def experiment_of(path: str) -> str:
    """The experiment a file belongs to: '<id>/1/pdata/1/1r' gives '<id>/1', a JCAMP or JEOL file is its own."""
    parts = PurePosixPath(path).parts
    return "/".join(parts[:3] if parts[1] in {"jcamp", "jeol"} else parts[:2])


def payload_of(source: Path) -> list[Path]:
    """The anonymised files that go into the bag.

    Readers that find a processed spectrum do not look at the raw signal any more. One that
    cannot be shown is therefore left out: without its parameters, or an imaginary part alone.
    """
    parts = {"1r": 1, "1i": 1, "2rr": 2, "2ri": 2, "2ir": 2, "2ii": 2, "3rrr": 3, "3iii": 3}
    files = files_of(source)
    there = set(files)

    def usable(f: Path) -> bool:
        if f.parent.parent.name != "pdata":
            return True
        dimension = max((parts.get(p.name, 0) for p in there if p.parent == f.parent), default=0)
        if any(f.parent / name not in there for name in ("procs", "proc2s", "proc3s")[:dimension]):
            return False
        return f.name not in parts or f.parent / ("1r", "2rr", "3rrr")[parts[f.name] - 1] in there

    return [f for f in files if usable(f)]


def own_info(folder: Path) -> dict:
    """What the parameter files say about a Bruker or Varian experiment, under the names nmr-cli uses."""
    if (folder / "procpar").is_file():
        facts = varian.facts(read_text(folder / "procpar"))
        nuclei, program, solvent = [n for n in facts["nuclei"].split("-") if n], facts["program"], facts["solvent"]
        dimension = max(len(nuclei), 1)
    elif (folder / "acqus").is_file():
        texts = [read_text(p) for p in (folder / "acqus", folder / "acqu2s") if p.is_file()]
        nuclei = [n for n in (parameter(t, "NUC1") for t in texts) if n and n != "off"]
        program, solvent = parameter(texts[0], "PULPROG"), parameter(texts[0], "SOLVENT")
        dimension = 2 if len(texts) > 1 or (folder / "ser").is_file() else 1
    else:
        return {}
    known = re.search(r"cosy|dept|hmbc|hmqc|hsqc|noesy|roesy|tocsy", program, re.I)
    return {"nucleus": nuclei, "dimension": dimension, "pulseSequence": program, "solvent": solvent,
            "experiment": known.group(0).lower() if known else "1d" if dimension < 2 else ""}


def opened(nmrium: dict) -> dict[str, dict]:
    """The info of the first spectrum of every experiment in the viewer file, by the path below data/."""
    infos: dict[str, dict] = {}
    for spectrum in nmrium["nmriumState"]["data"]["spectra"]:
        infos.setdefault(experiment_of(spectrum["selector"]["files"][0]), spectrum["info"])
    return infos


def describe_experiments(sid: str, payload: Path, nmrium: dict) -> tuple[dict[str, dict], list[str]]:
    """The info of every experiment, and the names of those that NMRium did not open.

    Not opened are 2D Varian experiments, and those that came without a part of their files.
    """
    seen, infos, closed = opened(nmrium), {}, []
    for name in experiments_in(payload):
        path = f"{sid}/{name}"
        extra = own_info(payload / name)
        infos[path] = {**extra, **{k: v for k, v in seen.get(path, {}).items() if v not in (None, "")}}
        if (payload / name / "procpar").is_file() and "temperature" in infos[path]:
            infos[path]["temperature"] = round(infos[path]["temperature"] + 273.15, 2)  # Varian gives Celsius
        if path not in seen:
            closed.append(name)
    # an experiment that failed to load is in this list too, so its error message adds nothing
    if not seen and any(not (payload / name / "procpar").is_file() for name in closed):
        raise Blocked(f"nmr-cli opened none of {len(infos)} experiments")
    return infos, closed


def tidy_nmrium(sid: str, output: dict) -> dict:
    """The viewer file, with ids and an order that are the same every time."""
    data = output["nmriumState"]["data"]
    root = str(uuid.uuid5(uuid.NAMESPACE_OID, sid))
    paths = sorted({e["relativePath"] for s in data["sources"] for e in s["entries"]})
    spectra = sorted(data["spectra"], key=lambda s: (natural(PurePosixPath(experiment_of(s["selector"]["files"][0]))),
                                                     sorted(s["selector"]["files"])))
    for n, spectrum in enumerate(spectra):
        spectrum["id"] = str(uuid.uuid5(uuid.NAMESPACE_OID, f"{sid}/{n}"))
        spectrum["selector"]["root"] = root
    return {"nmriumState": {"data": {"spectra": spectra, "molecules": [],
                                     "sources": [{"id": root, "entries": [{"relativePath": p} for p in paths]}]},
                            "version": output["nmriumState"]["version"]},
            "images": [], "logs": []}  # the log holds times and nothing about the sample


def term(tid: str) -> str:
    return OBO + tid.replace(":", "_")


def conforms_to(*urls: str) -> list[dict]:
    return [{"@type": "CreativeWork", "@id": u} for u in urls]


def dataset_entry(sid: str, path: str, info: dict) -> dict:
    nuclei = [n for n in as_list(info.get("nucleus")) if n]
    experiment = str(info.get("experiment") or "").lower()
    name, tid = TECHNIQUES.get(experiment, (experiment, None))
    if experiment in {"", "1d"} and nuclei:
        name, tid = f"{nuclei[0]} nuclear magnetic resonance spectroscopy", ONE_PULSE.get(nuclei[0])
    technique = {"@type": "DefinedTerm", "name": name or "nuclear magnetic resonance spectroscopy"}
    if tid:
        technique.update({"url": term(tid), "@id": tid, "inDefinedTermSet": {
            "@type": "DefinedTermSet", "name": "Chemical Methods Ontology", "url": OBO + "chmo.owl"}})
    variables = []
    for label, pid, key, unit in VARIABLES:
        value = nuclei if key == "nucleus" else info.get(key)
        if value not in (None, "", []):
            entry = {"@type": "PropertyValue", "name": label, "propertyID": pid, "value": value}
            variables.append({**entry, "unitCode": unit} if unit else entry)
    keywords = [info.get("solvent"), f"{info['dimension']}D" if info.get("dimension") else None, *nuclei]
    return {
        "@type": "Dataset",
        "@id": path,
        "dct:conformsTo": conforms_to("https://schema.org/Dataset",
                                      "https://isa-specs.readthedocs.io/en/latest/isamodel.html#assay"),
        "name": f"{sid}[{path.split('/', 1)[1]}]",
        "description": path,  # nmrXiv's bag viewer finds the experiment's files with this
        "keywords": [k for k in keywords if k],
        "measurementTechnique": technique,
        "variableMeasured": variables,
    }


def bio_schema(sid: str, infos: dict[str, dict]) -> dict:
    """nmrXiv's study description, without compound, people, DOI, citation and licence."""
    return {
        "@context": "https://schema.org",
        "@type": "Study",
        "@id": sid,
        "dct:conformsTo": conforms_to("https://bioschemas.org/types/Study/0.3-DRAFT",
                                      "https://isa-specs.readthedocs.io/en/latest/isamodel.html#study"),
        "name": sid,
        "about": {
            "@type": "ChemicalSubstance", "@id": sid, "name": f"{sid}_sample",
            "dct:conformsTo": conforms_to("https://bioschemas.org/types/ChemicalSubstance/0.3-RELEASE-2019_09_02")},
        "studyDomain": "Chemistry",
        "hasPart": [dataset_entry(sid, path, info) for path, info in infos.items()],
    }


def readable_size(size: int) -> str:
    value, unit = float(size), "B"
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            break
        value /= 1024
    return f"{value:.2f} {unit}"


def write_manifest(path: Path, checksums: dict[str, str]) -> None:
    path.write_text("".join(f"{v} {k}\n" for k, v in sorted(checksums.items())), encoding="utf-8")


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=1, ensure_ascii=False), encoding="utf-8")


def build_bag(sid: str, source: Path, bag: Path, command: list[str]) -> list[str]:
    """Write the bag. Returns the experiments that the viewer file does not cover."""
    payload = bag / "data" / sid
    for f in payload_of(source):
        target = payload / f.relative_to(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f, target)
    output, problems = parse(payload, command)
    if not output:
        raise Blocked("; ".join(problems[:5]))
    nmrium = tidy_nmrium(sid, output)
    infos, closed = describe_experiments(sid, payload, nmrium)
    (payload / META).mkdir()
    write_json(payload / META / f"{sid}.nmrium", nmrium)
    write_json(payload / META / "bio-schema.json", bio_schema(sid, infos))

    files = [p for p in payload.rglob("*") if p.is_file()]
    size = sum(p.stat().st_size for p in files)
    (bag / "bagit.txt").write_text(BAGIT_TXT, encoding="utf-8")
    (bag / "bag-info.txt").write_text(
        f"Bag-Software-Agent: nmrkit dataset bag {BAG_VERSION}\nPayload-Oxum: {size}.{len(files)}\n"
        f"Bag-Size: {readable_size(size)}\nBagging-Date: {dt.date.today().isoformat()}\n", encoding="utf-8")
    write_manifest(bag / "manifest-sha256.txt", {p.relative_to(bag).as_posix(): sha256(p) for p in files})
    write_manifest(bag / "tagmanifest-sha256.txt", {name: sha256(bag / name) for name in TAG_FILES})
    return closed


def read_manifest(path: Path) -> dict[str, str]:
    lines = [line.split(None, 1) for line in read_text(path).splitlines() if line.strip()]
    if any(len(x) != 2 for x in lines):
        raise ValueError
    return {name: checksum for checksum, name in lines}


def bag_problems(sid: str, bag: Path, source: Path) -> list[str]:
    """Why this is not a valid bag of the anonymised sample; empty if it is."""
    missing = [n for n in [*TAG_FILES, "tagmanifest-sha256.txt"] if not (bag / n).is_file()]
    if missing:
        return [f"missing {', '.join(missing)}"]
    try:
        payload, tags = read_manifest(bag / "manifest-sha256.txt"), read_manifest(bag / "tagmanifest-sha256.txt")
    except ValueError:
        return ["a manifest cannot be read"]
    problems = []
    if read_text(bag / "bagit.txt") != BAGIT_TXT:
        problems.append("bagit.txt is not the expected declaration")
    if tags != {n: sha256(bag / n) for n in TAG_FILES}:
        problems.append("tag files differ from tagmanifest-sha256.txt")
    files = [p for p in bag.rglob("*") if p.is_file()]
    found = {p.relative_to(bag).as_posix(): sha256(p) for p in files}
    in_data = {k: v for k, v in found.items() if k.startswith("data/")}
    if in_data != payload:
        wrong = sorted(k for k in in_data.keys() | payload.keys() if in_data.get(k) != payload.get(k))
        problems.append(f"{len(wrong)} files differ from manifest-sha256.txt, first {wrong[0]}")
    if set(found) - set(in_data) != {*TAG_FILES, "tagmanifest-sha256.txt"}:
        problems.append("extra files beside data/")
    oxum = re.search(r"^Payload-Oxum: (.*)$", read_text(bag / "bag-info.txt"), re.M)
    if not oxum or oxum.group(1) != f"{sum((bag / k).stat().st_size for k in in_data)}.{len(in_data)}":
        problems.append("Payload-Oxum is wrong")

    top = f"data/{sid}/"
    meta = {f"{top}{META}/{sid}.nmrium", f"{top}{META}/bio-schema.json"}
    if {k[len(top):]: v for k, v in in_data.items() if k.startswith(top) and k not in meta} != {f.relative_to(source).as_posix(): sha256(f) for f in payload_of(source)} \
            or any(not k.startswith(top) for k in in_data):
        problems.append("the spectra are not those in anonymised/")
    return problems + description_problems(sid, bag, source)


def description_problems(sid: str, bag: Path, source: Path) -> list[str]:
    """Whether the viewer file and the study description fit the files."""
    meta, problems = bag / "data" / sid / META, []
    try:
        data = json.loads(read_text(meta / f"{sid}.nmrium"))["nmriumState"]["data"]
        named = {p for s in data["spectra"] for p in s["selector"]["files"]} | {
            e["relativePath"] for s in data["sources"] for e in s["entries"]}
        described = [part["description"] for part in json.loads(read_text(meta / "bio-schema.json"))["hasPart"]]
    except (OSError, ValueError, KeyError, TypeError):
        return [f"{META} is missing or cannot be read"]
    if any(not (bag / "data" / p).is_file() for p in named):
        problems.append("the .nmrium names files that are not in the bag")
    if described != [f"{sid}/{name}" for name in experiments_in(source)]:
        problems.append("bio-schema.json does not describe the experiments in the bag")
    return problems


def samples(root: Path) -> list[dict]:
    rows = read_csv(root / "anonymised" / "index.csv")
    if not rows:
        raise UsageError("nothing to do: no anonymised/index.csv under --root")
    for row in rows:
        if not ID_RE.match(row["id"]):
            raise UsageError(f"index.csv holds a malformed id: {row['id']!r}")
    return rows


def make_bag(root: Path, row: dict, old: dict, command: list[str], force: bool = False) -> tuple[dict, str, list[str]]:
    """Build one bag from its row of anonymised/index.csv. Returns the index row, 'built', 'current' or '', and problems."""
    home, sid = root / "standardised", row["id"]
    source, final = root / "anonymised" / sid, home / sid
    if not source.is_dir():
        return row, "", ["no anonymised copy"]
    digest = tree_digest(manifest_of(source))
    if not force and final.is_dir() and (old.get("anonymised_sha256"), old.get("bag_version")) == (digest, BAG_VERSION):
        return {**old, **row}, "current", []
    home.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".building-", dir=home) as staging:
        out = Path(staging) / sid
        closed: list[str] = []
        try:
            closed = build_bag(sid, source, out, command)
            problems = bag_problems(sid, out, source)
        except Blocked as e:
            problems = [str(e)]
        except (OSError, ValueError, KeyError, TypeError, IndexError) as e:
            problems = [f"could not be processed: {type(e).__name__}"]
        if final.is_dir():
            shutil.rmtree(final)  # made by an earlier run
        if problems:
            return row, "", problems
        os.replace(out, final)
    files = [p for p in (final / "data").rglob("*") if p.is_file()]
    return {**row, "not_in_viewer": ";".join(closed), "files": str(len(files)), "bytes": str(sum(p.stat().st_size for p in files)),
            "anonymised_sha256": digest, "manifest_sha256": sha256(final / "manifest-sha256.txt"),
            "bag_version": BAG_VERSION}, "built", []


def report(row: dict, state: str, problems: list[str]) -> None:
    if problems:
        print(f"{row['id']}  FAILED  " + "; ".join(problems), flush=True)
    elif state == "built":
        note = f"  (NMRium does not open {row['not_in_viewer']})" if row["not_in_viewer"] else ""
        print(f"{row['id']}  built  {row['files']} files{note}", flush=True)


def bag(a, rules) -> int:
    root = Path(a.root)
    home, index = root / "standardised", root / "standardised" / "index.csv"
    everything = samples(root)
    rows = pick(everything, a)
    command = reader_command()
    home.mkdir(parents=True, exist_ok=True)
    done = {r["id"]: r for r in read_csv(index)}

    def save() -> None:
        write_csv(index, [done[k] for k in sorted(done)], BAG_COLUMNS)

    counts = {"built": 0, "current": 0, "failed": 0}
    if a.all:  # a sample taken out of anonymised/ must not live on here
        listed = {r["id"] for r in everything}
        for folder in [p for p in home.iterdir() if ID_RE.match(p.name) and p.name not in listed]:
            shutil.rmtree(folder)
            print(f"{folder.name}  removed, no longer in anonymised/")
        done = {k: v for k, v in done.items() if k in listed}
        save()
    with ThreadPoolExecutor(max(1, a.jobs)) as pool:
        for row, state, problems in pool.map(lambda r: make_bag(root, r, done.get(r["id"], {}), command, a.force), rows):
            counts[state or "failed"] += 1
            done.pop(row["id"], None)
            if state:
                done[row["id"]] = row
            save()
            report(row, state, problems)
    print(f"{counts['built']} built, {counts['failed']} failed, {counts['current']} already up to date (bag version {BAG_VERSION})")
    return 1 if counts["failed"] else 0


def validate(a, rules) -> int:
    root = Path(a.root)
    index = {r["id"]: r for r in read_csv(root / "standardised" / "index.csv")}
    everything = samples(root)
    rows = pick(everything, a)
    bad = 0

    def problems_of(row: dict) -> list[str]:
        sid = row["id"]
        folder, source = root / "standardised" / sid, root / "anonymised" / sid
        if not folder.is_dir() or not source.is_dir():
            return ["bag or anonymised copy is missing"]
        problems = bag_problems(sid, folder, source)
        if index.get(sid, {}).get("manifest_sha256") != sha256(folder / "manifest-sha256.txt"):
            problems.append("index.csv has another checksum")
        return problems

    if a.all:
        listed = {r["id"] for r in everything} | {"index.csv"}
        for name in sorted({p.name for p in (root / "standardised").glob("*")} | set(index)):
            if name not in listed:
                bad += 1
                print(f"standardised/{name}  INVALID  not in anonymised/index.csv")
    with ThreadPoolExecutor() as pool:
        for row, problems in zip(rows, pool.map(problems_of, rows)):
            if problems:
                bad += 1
                print(f"{row['id']}  INVALID  " + "; ".join(problems[:5]))
    print(f"{len(rows)} checked, {bad} with problems")
    return 1 if bad else 0
