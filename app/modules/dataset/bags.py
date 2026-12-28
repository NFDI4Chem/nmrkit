"""Package samples as BagIt bags that are laid out like the ones nmrXiv publishes.

They hold everything the source says about the sample: compound, authors, licence, DOI and citation.
What a person states for a whole collection, for example the author of data that was never published,
is read from ROOT/standardised/collections.json::

    {"<source>": {"licence": "CC0-1.0", "publisher": "...", "authors": [{"given": "", "family": "", "affiliation": "", "orcid": ""}]}}

A sample of nmrXiv keeps the bag nmrXiv published, byte for byte. For any other source the bag is
built from original/<id>/, so it names the compound and must not be used for training::

    ROOT/standardised/<id>/bagit.txt, bag-info.txt, manifest-sha256.txt, tagmanifest-sha256.txt
    ROOT/standardised/<id>/data/<sample name>/10_1h/       one folder for each experiment, files as received
    ROOT/standardised/<id>/data/<sample name>/<key>.sdf    the structures
    ROOT/standardised/<id>/data/<sample name>/nmrxiv-meta/ <id>.nmrium, bio-schema.json, CITATION.cff, images/
"""

from __future__ import annotations

import base64
import datetime as dt
import hashlib
import json
import os
import re
import shutil
import tempfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

from app.modules.dataset import jeol, publication, scales, varian
from app.modules.dataset.anonymise import PUBLIC_COLUMNS
from app.modules.dataset.bruker import is_tuning_curve, parameter
from app.modules.dataset.common import JCAMP_EXT, Blocked, UsageError, files_of, label, natural, norm, read_text, sha256, unpack
from app.modules.dataset.corrections import Exclusions, correct_solvent, label_solvent, load_corrections
from app.modules.dataset.jcamp import clean_jcamp
from app.modules.dataset.reader import Readers, failure, reader_command
from app.modules.dataset.registry import pick, read_csv, write_csv

META = "nmrxiv-meta"
COLLECTIONS = "standardised/collections.json"
COMPOUNDS, COMPOUND_SAMPLES = "original/compounds.csv", "original/compound-samples.csv"
BAG_COLUMNS = [*PUBLIC_COLUMNS, "not_in_viewer", "doubtful_phase", "doubtful_axis", "corrected_axis", "moved_scale", "doubtful_scale",
               "files", "bytes", "made_from", "manifest_sha256", "bag_version"]
WITHOUT_BAG = {"held", "withheld"}  # no clear licence, or the label is known to be wrong
BAG_VERSION = "4"  # raise it when the bag of an unchanged sample would come out differently
AGENT = "nmrkit dataset bag"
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

FILES = re.compile(r"[/\\\x00-\x1f]")  # not in the name of a folder
TAKEN = re.compile(r"\d+$|jcamp/|jeol/")  # where an experiment of the original went in the anonymised copy
EXPERIMENT = re.compile(r"cosy|dept|hmbc|hmqc|hsqc|noesy|roesy|tocsy|inadequate|jres", re.I)
# Spectra are processed and pictures taken as nmrXiv does it. In a few very noisy spectra the
# picking of peaks or the phase correction takes hours or all memory; then it is left out.
READ_OPTIONS = [{"p": True, "s": True, "d": True}, {"p": True, "s": True}, {"s": True}]
KILLED = failure(b"", -9)
ONE_D = re.compile(r"noesy\w*pr|tnnoesy|presat", re.I)  # noesypr1d is a 1H spectrum without the water signal
MAX_NAME = 120  # letters in the name of a folder


def as_list(value) -> list:
    return value if isinstance(value, list) else [value]


def payload_of(source: Path) -> list[Path]:
    """The files of an experiment that go into the bag.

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


def nucleus_of_middle(carrier: str | None, base: str | None) -> str:
    """Some converted JEOL files call every spectrum 1H; the middle of the spectrum in ppm tells. The same rule as in nmr-cli."""
    try:
        middle = (float(carrier) / float(base) - 1) * 1e6
    except (TypeError, ValueError, ZeroDivisionError):
        return "1H"
    return "13C" if 60 < middle < 160 else "19F" if middle < -30 else "1H"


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
        if dimension == 1 and nuclei == ["1H"]:
            nuclei = [nucleus_of_middle(*(parameter(texts[0], key) for key in ("SFO1", "BF1")))]
    else:
        return {}
    return named({"nucleus": nuclei, "dimension": dimension, "pulseSequence": program, "solvent": solvent})


def jcamp_info(path: Path) -> dict:
    head = {label(k): v.strip(" ^\r") for k, v in re.findall(r"^##([^=\n]+)=(.*)$", read_text(path), re.M)}
    nucleus = head.get(label(".OBSERVE NUCLEUS"), "")
    program = head.get(label(".PULSE SEQUENCE"), "") or head.get(label("$PULPROG"), "").strip("<> ")
    twod = "ND" in head.get(label("DATA TYPE"), "").upper().split() or label("NTUPLES") in head and "2D" in head.get(label("NTUPLES"), "").upper()
    other = head.get(label(".INDIRECT NUCLEUS"), "") or head.get(label("$NUC2"), "").strip("<> ") if twod else ""
    return named({"nucleus": [n for n in (nucleus, other) if n], "dimension": 2 if twod else 1, "pulseSequence": program,
                  "solvent": head.get(label(".SOLVENT NAME"), "")})


def jeol_info(path: Path) -> dict:
    facts = jeol.facts(path.read_bytes())
    nuclei = [n for n in facts["nuclei"].split("-") if n]
    return named({"nucleus": nuclei, "dimension": max(len(nuclei), 1), "pulseSequence": facts["program"], "solvent": facts["solvent"]})


def named(info: dict) -> dict:
    """With the name of the experiment, as far as the pulse program tells it."""
    known = EXPERIMENT.search(info["pulseSequence"])
    if known and info["dimension"] < 2 and ONE_D.search(info["pulseSequence"]):
        known = None
    return {**info, "experiment": known.group(0).lower() if known else "1d" if info["dimension"] < 2 else ""}


def short_name(info: dict) -> str:
    """'1h', '13c' or 'hsqc': what nmrXiv's users add to the number of an experiment, as in 3_hsqc."""
    experiment, nuclei = info.get("experiment", ""), [re.sub(r"\W", "", n).lower() for n in as_list(info.get("nucleus"))]
    if experiment not in {"", "1d"}:
        return experiment
    return nuclei[0] if nuclei and info.get("dimension") == 1 else "2d" if info.get("dimension") == 2 else "nmr"


def folder_name(name: str) -> str:
    """The sample name, usable as a folder on every system and in S3."""
    return FILES.sub("-", name).strip(" .")[:MAX_NAME].strip(" .") or "sample"


def sources_of(files: Path, report: dict, fix: dict, work: Path) -> list[tuple[str, list[Path], dict]]:
    """The experiments of the original: where each comes from, its files and what they say.

    The same experiments as in the anonymised copy, in the same order: measured ones only, and each raw signal once.
    """
    wanted = {k: v.split(", ")[0] for k, v in report.get("experiments", {}).items() if TAKEN.match(v)}
    excluded = Exclusions(fix)
    found = {}
    for shown, tree in unpack(files, work, []):
        for origin in [k for k in wanted if (k.rpartition(": ")[0] + ": " if ": " in k else "") == shown]:
            path = tree / origin[len(shown):]
            if path.is_dir():
                inner = {p.parent for p in path.rglob("*") if p.name in {"acqus", "procpar"}} - {path}
                own = [p for p in payload_of(path) if p.suffix.lower() != ".zip" and not inner & set(p.parents)
                       and not excluded(shown + p.relative_to(tree).as_posix())]
                found[origin] = (path, own, own_info(path))
            elif path.is_file():
                found[origin] = (path.parent, [path], jcamp_info(path) if path.suffix.lower() in JCAMP_EXT else jeol_info(path))
    if missing := set(wanted) - set(found):
        raise Blocked(f"{len(missing)} experiments of the original were not found")
    order = sorted(found, key=lambda k: ("/" in wanted[k], natural(PurePosixPath(wanted[k]))))
    return [(origin, *found[origin]) for origin in order]


def numbers(origins: list[str]) -> list[int]:
    """The numbers the experiments have on the spectrometer. Counted from 1 if two are the same or one has none."""
    names = [PurePosixPath(o.rpartition(": ")[2]).name for o in origins]
    given = [int(n) for n in names if re.fullmatch(r"\d{1,6}", n)]
    others = len(names) - len(given)
    if len(set(given)) < len(given) or not given:
        return list(range(1, len(names) + 1))
    spare = iter(range(max(given) + 1, max(given) + 1 + others))
    return [int(n) if re.fullmatch(r"\d{1,6}", n) else next(spare) for n in names]


def write_structures(folder: Path, molecules: list[dict]) -> None:
    """One .sdf file for each structure, drawn from its SMILES. NMRium shows it beside the spectra."""
    from rdkit import Chem
    from rdkit.Chem import AllChem
    for n, molecule in enumerate(molecules, 1):
        mol = Chem.MolFromSmiles(molecule.get("smiles", "")) if molecule.get("smiles") else None
        if mol is not None:
            AllChem.Compute2DCoords(mol)
            (folder / f"{molecule.get('inChIKey') or f'structure-{n}'}.sdf").write_text(Chem.MolToMolBlock(mol) + "$$$$\n", encoding="utf-8")


def experiment_of(path: str) -> str:
    """'menthol/3_hsqc/pdata/1/2rr' belongs to 'menthol/3_hsqc'."""
    return "/".join(PurePosixPath(path).parts[:2])


def tidy_nmrium(output: dict) -> dict:
    """The viewer file with paths below data/, so that a reader that opens the bag finds its files.

    A spectrum's name is the path of its experiment. nmrXiv's viewer needs it to give each spectrum its own peaks,
    because the file names are the same for all Bruker data.
    """
    data = output["nmriumState"]["data"]
    for source in data["sources"]:
        source["entries"] = [{**e, "relativePath": e["relativePath"].removeprefix("data/")} for e in source["entries"]]
    for item in [*data["spectra"], *(data.get("molecules") or [])]:
        if files := (item.get("selector") or {}).get("files"):
            item["selector"]["files"] = [f.removeprefix("data/") for f in files]
    for spectrum in data["spectra"]:
        if str(spectrum["info"].get("name", "")).startswith("data/"):
            spectrum["info"]["name"] = spectrum["info"]["name"].removeprefix("data/")
        elif PurePosixPath(spectrum["selector"]["files"][0]).suffix:  # JCAMP and JEOL files are found by their file name
            spectrum["info"]["name"] = experiment_of(spectrum["selector"]["files"][0])
        elif spectrum["info"].get("dimension") == 2:  # those of Varian are named after the pulse program
            spectrum["info"]["name"] = experiment_of(spectrum["selector"]["files"][0])
    data["spectra"].sort(key=lambda s: natural(PurePosixPath(experiment_of(s["selector"]["files"][0]))))
    return output


def term(tid: str) -> str:
    return OBO + tid.replace(":", "_")


def dataset_entry(study: dict, folder: str, origin: str, info: dict) -> dict:
    """One experiment. nmrXiv's bag viewer finds the files, the spectrum and the peaks through `description`."""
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
    for title, pid, key, unit in VARIABLES:
        value = nuclei if key == "nucleus" else info.get(key)
        if value not in (None, "", []):
            entry = {"@type": "PropertyValue", "name": title, "propertyID": pid, "value": value}
            variables.append({**entry, "unitCode": unit} if unit else entry)
    keywords = [info.get("solvent"), f"{info['dimension']}D" if info.get("dimension") else None, *nuclei]
    said = publication.facts_for(study, origin)
    return publication.filled({
        "@type": "Dataset",
        "@id": said.get("doi"),
        "dct:conformsTo": publication.conforms_to("https://schema.org/Dataset",
                                                  "https://isa-specs.readthedocs.io/en/latest/isamodel.html#assay"),
        "name": f"{study['name']}[{folder}]",
        "description": folder,
        "keywords": [k for k in keywords if k],
        "license": publication.licence(said.get("licence") or study.get("licence", "")),
        "url": said.get("url"),
        "dateCreated": said.get("created"),
        "dateModified": said.get("modified"),
        "datePublished": said.get("published"),
        "measurementTechnique": technique,
        "variableMeasured": variables,
    })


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
    path.write_text(json.dumps(value, indent=4, ensure_ascii=False), encoding="utf-8")


def seal(bag: Path) -> None:
    """Write the four files that make the folder a bag."""
    files = [p for p in (bag / "data").rglob("*") if p.is_file()]
    size = sum(p.stat().st_size for p in files)
    (bag / "bagit.txt").write_text(BAGIT_TXT, encoding="utf-8")
    (bag / "bag-info.txt").write_text(
        f"Bag-Software-Agent: {AGENT} {BAG_VERSION}\nPayload-Oxum: {size}.{len(files)}\n"
        f"Bag-Size: {readable_size(size)}\nBagging-Date: {dt.date.today().isoformat()}\n", encoding="utf-8")
    write_manifest(bag / "manifest-sha256.txt", {p.relative_to(bag).as_posix(): sha256(p) for p in files})
    write_manifest(bag / "tagmanifest-sha256.txt", {name: sha256(bag / name) for name in TAG_FILES})


def read_bag(bag: Path, readers: Readers, hints: dict) -> tuple[dict, dict[str, dict]]:
    """The viewer file, and the info of the first spectrum of every experiment in it."""
    for options in READ_OPTIONS:
        output, problems = readers.parse(bag / "data", options, hints)
        if KILLED in problems:  # the computer ran out of memory, and the sample may not be to blame
            output, problems = readers.parse(bag / "data", options, hints)
        if output:
            break
    else:
        raise Blocked("; ".join(problems[:5]))
    nmrium = tidy_nmrium(output)
    seen: dict[str, dict] = {}
    for spectrum in nmrium["nmriumState"]["data"]["spectra"]:
        seen.setdefault(PurePosixPath(spectrum["selector"]["files"][0]).parts[1], spectrum["info"])
    return nmrium, seen


def add_readable(payload: Path, closed: list[str], rules: dict) -> bool:
    """Put a simpler copy beside each JCAMP file that NMRium does not open, with the same points.

    Some programs wrap the spectrum in a block that NMRium's reader skips.
    """
    added = False
    for path in [p for name in closed for p in sorted((payload / name).iterdir()) if p.suffix.lower() in JCAMP_EXT]:
        for n, text in enumerate(clean_jcamp(read_text(path), rules, []), 1):
            path.with_name(f"{path.stem}-readable-{n}.jdx").write_text(text, encoding="utf-8")
            added = True
    return added


def hydrogens(study: dict) -> dict:
    """The hydrogens of a sample that is one known compound, and those on O, N or S. Counterions without carbon don't count."""
    from rdkit import Chem
    known = study.get("molecules", [])
    mol = Chem.MolFromSmiles(known[0].get("smiles") or "") if len(known) == 1 else None
    if not mol or not mol.GetNumAtoms():
        return {}
    parts = [p for p in Chem.GetMolFrags(mol, asMols=True) if any(a.GetAtomicNum() == 6 for a in p.GetAtoms())]
    counts = [(a.GetTotalNumHs(includeNeighbors=True), a.GetAtomicNum()) for p in parts for a in p.GetAtoms()]
    return {"hydrogens": sum(n for n, _ in counts), "exchangeable": sum(n for n, z in counts if z in {7, 8, 16})}


def relabel(payload: Path, folders: dict[str, str], fix: dict, rules: dict) -> str:
    """Write the real solvent into the files, for the whole sample or for single experiments. Returns a note about it."""
    note = ""
    if "solvent" in fix:
        correct_solvent(payload, {k: fix[k] for k in ("solvent", "rereference") if k in fix}, rules, [])
        note = f" The files named another solvent; corrected to {fix['solvent']}" + (
            ", and the shift scale moved to match." if fix.get("rereference") else ".")
    single = {**({name: fix["solvent"] for name in folders} if "solvent" in fix else {}), **fix.get("solvents", {})}
    for experiment, solvent in single.items():
        if experiment not in folders:
            raise Blocked(f"no experiment {experiment} whose solvent could be corrected")
        folder = payload / folders[experiment]
        for path in [p for p in folder.iterdir() if p.name == "acqus" or p.suffix.lower() in {".jdf", *JCAMP_EXT}]:
            label_solvent(path, rules["_solvents"][norm(solvent)])
    if fix.get("solvents"):
        note += " The files of some spectra named another solvent; corrected in " + ", ".join(
            f"{folders[e]} to {s}" for e, s in fix["solvents"].items()) + "."
    return note


def build_bag(row: dict, home: Path, bag: Path, readers: Readers, rules: dict, fix: dict | None = None,
              collection: dict | None = None, scale: list[dict] | None = None) -> dict[str, list[str]]:
    """Write the bag of the sample in original/<id>/. `scale` holds its rows of review/scales.csv.

    Returns the experiments with a remark, by the column of the index: those that NMRium does not open, whose automatic
    phase correction looks wrong, whose files do not say how the second axis was measured, and whose scale was moved.
    """
    fix = fix or {}
    study = publication.study_of(row, home / "files", collection)
    payload = bag / "data" / folder_name(study["name"])
    payload.mkdir(parents=True)
    report = json.loads(read_text(home / "anonymise-report.json"))
    experiments = []
    with tempfile.TemporaryDirectory(prefix="bag-") as work:
        found = sources_of(home / "files", report, fix, Path(work))
        if not found:
            raise Blocked("no measured spectrum")
        for number, (origin, base, files, info) in zip(numbers([f[0] for f in found]), found):
            name = f"{number}_{short_name(info)}"
            for f in files:
                if is_tuning_curve(f.parent, rules) or f.name.endswith(".csv.tmp") or f.name == "Icon\r":  # a folder icon of macOS
                    continue
                # NMRium does not see names that start with a dot
                target = payload.joinpath(name, *[FILES.sub("-", part).lstrip(".") or "-" for part in f.relative_to(base).parts])
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(f, target)
            experiments.append((name, origin, info))
    # the names that the experiments have in the anonymised copy; corrections and the list of scales use them
    folders = {taken: name for name, origin, _ in experiments for taken in report["experiments"][origin].split(", ")}
    if note := relabel(payload, folders, fix, rules):
        study["description"] = (study.get("description", "") + note).strip()
    twod = {name: as_list(info.get("nucleus")) for name, _, info in experiments if info.get("dimension") == 2}
    oned = {name: as_list(info.get("nucleus"))[0] for name, _, info in experiments if info.get("dimension") == 1 and info.get("nucleus")}
    known, doubtful = scales.shifts_for([] if fix.get("rereference") else scale or [], folders, twod, payload, oned)
    hints = {**hydrogens(study), "experiments": known}
    write_structures(payload, study.get("molecules", []))
    nmrium, seen = read_bag(bag, readers, hints)
    if add_readable(payload, [name for name, _, _ in experiments if name not in seen], rules):
        nmrium, seen = read_bag(bag, readers, hints)
    if not seen and not all((payload / name / "procpar").is_file() for name, _, _ in experiments):  # NMRium has no 2D Varian
        raise Blocked(f"nmr-cli opened none of {len(experiments)} experiments")
    datasets = []
    for name, origin, info in sorted(experiments, key=lambda e: natural(Path(e[0]))):
        info = {**info, **{k: v for k, v in seen.get(name, {}).items() if v not in (None, "")}}
        if (payload / name / "procpar").is_file() and "temperature" in info:
            info["temperature"] = round(info["temperature"] + 273.15, 2)  # Varian gives Celsius
        if info.get("dimension") == 1 and ONE_D.search(str(info.get("pulseSequence") or "")):
            info["experiment"] = "1d"  # nmr-cli goes by the first letters of the pulse program
        datasets.append(dataset_entry(study, name, origin, info))
    meta = payload / META
    (meta / "images").mkdir(parents=True)
    for picture in nmrium["images"]:
        if picture["image"]:
            (meta / "images" / f"{picture['id']}.png").write_bytes(base64.b64decode(picture["image"]))
    write_json(meta / f"{row['id']}.nmrium", nmrium)
    write_json(meta / "bio-schema.json", publication.bio_schema(study, datasets))
    (meta / "CITATION.cff").write_text(publication.citation_cff(study), encoding="utf-8")
    seal(bag)
    logs, spectra = nmrium.get("logs") or [], nmrium["nmriumState"]["data"]["spectra"]

    def logged(*starts: str) -> list[str]:
        ids = {log["meta"]["id"] for log in logs if log.get("message", "").startswith(starts)}
        return [PurePosixPath(s["selector"]["files"][0]).parts[1] for s in spectra if s["id"] in ids]

    pictured = {p["id"] for p in nmrium["images"] if p["image"]}
    picked = any(log.get("message", "").startswith("Detected peaks") for log in logs)
    return {"no_picture": [PurePosixPath(s["selector"]["files"][0]).parts[1] for s in spectra if s["id"] not in pictured],
            "no_picking": [] if picked or not spectra else ["all"],
            # nmr-cli reads raw 2D spectra of Varian, NMRium does not and leaves them out
            "not_in_viewer": [name for name, _, _ in experiments if name not in seen or name in logged("Read by nmr-cli only")],
            "doubtful_phase": logged("Phase is doubtful"),
            "doubtful_axis": logged("Indirect axis is doubtful"),
            "corrected_axis": logged("Corrected the axis", "Corrected the nucleus"), "moved_scale": sorted(set(known) & set(seen)), "doubtful_scale": doubtful}


def unpack_published(home: Path, bag: Path) -> list[str]:
    """nmrXiv's own bag, unchanged. Returns the experiments that its viewer file does not cover."""
    archive = next((home / "files").glob("*.zip"))
    with zipfile.ZipFile(archive) as z:
        for info in z.infolist():
            if ".." in PurePosixPath(info.filename).parts or info.filename.startswith("/"):
                raise Blocked("the published bag holds an unsafe path")
        z.extractall(bag)
    schema = next(bag.glob(f"data/*/{META}/bio-schema.json"), None)
    viewer = next(bag.glob(f"data/*/{META}/*.nmrium"), None)
    if not schema or not viewer:
        return []
    files = [f for s in json.loads(read_text(viewer))["nmriumState"]["data"]["spectra"] for f in s["selector"]["files"]]
    described = [part["description"] for part in json.loads(read_text(schema)).get("hasPart") or [] if part and part.get("description")]
    return [d for d in described if not any(f"/{d}/" in f or f.endswith(f"/{d}") for f in files)]


def add_structures(rows: list[dict], compounds: list[dict], links: list[dict]) -> None:
    """Give samples that only state a CAS number the structure that the compound table has for it."""
    known = {c["compound_id"]: c for c in compounds}
    sole = {link["sample_id"]: known[link["compound_id"]] for link in links
            if link["compounds_in_sample"] == "1" and link["compound_id"] in known}
    for row in rows:
        if not row.get("smiles") and row["id"] in sole:
            row.update({k: sole[row["id"]][k] for k in ("formula", "smiles", "inchi", "inchikey")})


def fingerprint(row: dict, fix: dict, collection: dict, scale: list[dict]) -> str:
    """Changes when the original, its corrections or what is known about it change."""
    used = {k: row.get(k) or "" for k in ("source", "source_path", "original_name", "compound_name", "formula", "smiles", "inchi",
                                          "inchikey", "licence", "content_sha256", "version")}
    return hashlib.sha256(json.dumps([used, fix, collection, scale], sort_keys=True).encode()).hexdigest()


def is_current(old: dict, made_from: str) -> bool:
    return (old.get("made_from"), old.get("bag_version")) == (made_from, BAG_VERSION)


def make_bag(root: Path, row: dict, public: dict, fix: dict, collection: dict, scale: list[dict],
             readers: Readers, rules: dict) -> tuple[dict, list[str]]:
    """Build ROOT/standardised/<id>/ from ROOT/original/<id>/. Returns its row for the index, and problems.

    A bag that is already there is replaced only by one that is valid.
    """
    top, sid = root / "standardised", row["id"]
    top.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".building-", dir=top) as staging:
        out, home, remarks = Path(staging) / sid, root / "original" / sid, {}
        try:
            if row["source"] == "nmrxiv":
                remarks = {"not_in_viewer": unpack_published(home, out)}
            else:
                remarks = build_bag(row, home, out, readers, rules, fix, collection, scale)
            problems = bag_problems(out)
        except Blocked as e:
            problems = [str(e)]
        except (OSError, ValueError, KeyError, TypeError, IndexError, StopIteration, zipfile.BadZipFile) as e:
            problems = [f"could not be processed: {type(e).__name__}: {e}"[:200]]
        if problems:
            return {"id": sid}, problems
        if (top / sid).is_dir():
            shutil.rmtree(top / sid)
        os.replace(out, top / sid)
    files = [p for p in (top / sid / "data").rglob("*") if p.is_file()]
    return {**{k: public.get(k, "") for k in PUBLIC_COLUMNS}, "id": sid, "sharing": row.get("sharing") or "",
            **{column: ";".join(names) for column, names in remarks.items()},
            "files": str(len(files)), "bytes": str(sum(p.stat().st_size for p in files)),
            "made_from": fingerprint(row, fix, collection, scale), "manifest_sha256": sha256(top / sid / "manifest-sha256.txt"),
            "bag_version": BAG_VERSION}, []


def read_manifest(path: Path) -> dict[str, str]:
    lines = [line.split(None, 1) for line in read_text(path).splitlines() if line.strip()]
    return {name: checksum for checksum, name in lines}


def bag_problems(bag: Path) -> list[str]:
    """Why this is not a valid bag that a viewer can use; empty if it is."""
    missing = [n for n in [*TAG_FILES, "tagmanifest-sha256.txt"] if not (bag / n).is_file()]
    if missing:
        return [f"missing {', '.join(missing)}"]
    try:
        payload, tags = read_manifest(bag / "manifest-sha256.txt"), read_manifest(bag / "tagmanifest-sha256.txt")
    except ValueError:
        return ["a manifest cannot be read"]
    problems = []
    if any(not (bag / n).is_file() or sha256(bag / n) != checksum for n, checksum in tags.items()):
        problems.append("tag files differ from tagmanifest-sha256.txt")
    found = {p.relative_to(bag).as_posix(): sha256(p) for p in (bag / "data").rglob("*") if p.is_file()}
    if found != payload:
        wrong = sorted(k for k in found.keys() | payload.keys() if found.get(k) != payload.get(k))
        problems.append(f"{len(wrong)} files differ from manifest-sha256.txt, first {wrong[0]}")
    if {p.name for p in bag.iterdir()} != {"data", *TAG_FILES, "tagmanifest-sha256.txt"}:
        problems.append("extra files beside data/")
    oxum = re.search(r"^Payload-Oxum: (\S+)", read_text(bag / "bag-info.txt"), re.M)
    if oxum and oxum.group(1) != f"{sum((bag / k).stat().st_size for k in found)}.{len(found)}":
        problems.append("Payload-Oxum is wrong")
    if f"Bag-Software-Agent: {AGENT}" in read_text(bag / "bag-info.txt"):  # nmrXiv's own bags are taken as they are
        problems += description_problems(bag)
    return problems


def description_problems(bag: Path) -> list[str]:
    """Whether the viewer file and the study description fit the files."""
    payload, problems = next((bag / "data").iterdir()), []
    try:
        data = json.loads(read_text(next((payload / META).glob("*.nmrium"))))["nmriumState"]["data"]
        named = {p for s in data["spectra"] for p in s["selector"]["files"]}
        described = [part["description"] for part in json.loads(read_text(payload / META / "bio-schema.json"))["hasPart"]]
    except (OSError, ValueError, KeyError, TypeError, StopIteration):
        return [f"{META} is missing or cannot be read"]
    if any(not (bag / "data" / p).is_file() for p in named):
        problems.append("the .nmrium names files that are not in the bag")
    if sorted(described) != sorted(p.name for p in payload.iterdir() if p.is_dir() and p.name != META):
        problems.append("bio-schema.json does not describe the experiments in the bag")
    return problems


def report(row: dict, problems: list[str]) -> None:
    if problems:
        print(f"{row['id']}  FAILED  " + "; ".join(problems), flush=True)
    else:
        note = f"  (NMRium does not open {row['not_in_viewer']})" if row["not_in_viewer"] else ""
        note += f"  (no picture of {row['no_picture']})" if row.get("no_picture") else ""
        note += "  (peaks not picked)" if row.get("no_picking") else ""
        print(f"{row['id']}  built  {row['files']} files{note}", flush=True)


def samples(root: Path) -> list[dict]:
    """The samples that may have a bag."""
    rows = [r for r in read_csv(root / "original" / "index.csv") if r["anonymised"] and r["anonymised"] not in WITHOUT_BAG]
    if not rows:
        raise UsageError("nothing to do: no sample in original/index.csv has gone through 'run'")
    return rows


def bag(a, rules) -> int:
    root = Path(a.root)
    everything = samples(root)
    rows = pick(everything, a)
    add_structures(everything, read_csv(root / COMPOUNDS), read_csv(root / COMPOUND_SAMPLES))
    fixes = load_corrections(root, {r["id"] for r in read_csv(root / "original" / "index.csv")}, rules)
    stated = json.loads(read_text(root / COLLECTIONS)) if (root / COLLECTIONS).is_file() else {}
    listed = scales.by_sample(read_csv(root / scales.SCALES))
    public = {r["id"]: r for r in read_csv(root / "anonymised" / "index.csv")}
    index = root / "standardised" / "index.csv"
    done = {r["id"]: r for r in read_csv(index)}
    counts = {"built": 0, "failed": 0, "current": 0}

    def save() -> None:
        write_csv(index, [done[k] for k in sorted(done)], BAG_COLUMNS)

    index.parent.mkdir(parents=True, exist_ok=True)
    if a.all:  # a sample that is held or withheld now must not live on here
        for sid in set(done) - {r["id"] for r in everything}:
            shutil.rmtree(index.parent / sid, ignore_errors=True)
            del done[sid]
            print(f"{sid}  removed, it may not have a bag any more")
        save()

    def one(row: dict) -> tuple[dict, list[str]] | None:
        sid, collection = row["id"], stated.get(row["source"], {})
        fix, scale, old = fixes.get(sid, {}), listed.get(sid, []), done.get(sid, {})
        if not a.force and is_current(old, fingerprint(row, fix, collection, scale)) and (index.parent / row["id"]).is_dir():
            return None
        return make_bag(root, row, public.get(row["id"], {}), fix, collection, scale, readers, rules)

    with Readers(reader_command()) as readers, ThreadPoolExecutor(max(1, a.jobs)) as pool:
        for result in pool.map(one, rows):
            if result is None:
                counts["current"] += 1
                continue
            row, problems = result
            counts["failed" if problems else "built"] += 1
            if not problems:
                done[row["id"]] = row
                save()
            report(row, problems)
    print(f"{counts['built']} built, {counts['failed']} failed, {counts['current']} already up to date (bag version {BAG_VERSION})")
    return 1 if counts["failed"] else 0


def validate(a, rules) -> int:
    home = Path(a.root) / "standardised"
    rows, bad = pick(read_csv(home / "index.csv"), a), 0

    def problems_of(row: dict) -> list[str]:
        if not (home / row["id"]).is_dir():
            return ["the bag is missing"]
        problems = bag_problems(home / row["id"])
        if not problems and row["manifest_sha256"] != sha256(home / row["id"] / "manifest-sha256.txt"):
            problems.append("index.csv has another checksum")
        return problems

    with ThreadPoolExecutor() as pool:
        for row, problems in zip(rows, pool.map(problems_of, rows)):
            if problems:
                bad += 1
                print(f"{row['id']}  INVALID  " + "; ".join(problems[:5]))
    if a.all:
        for name in sorted({p.name for p in home.iterdir() if p.is_dir()} - {r["id"] for r in rows}):
            bad += 1
            print(f"standardised/{name}  INVALID  not in the index")
    print(f"{len(rows)} checked, {bad} with problems")
    return 1 if bad else 0
