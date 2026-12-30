"""BMRB: reference spectra of small molecules (entries bmse...), with raw data and a structure for each entry.

Every entry has a NMR-STAR file that says which experiments belong to which sample, and one download with all
its files. An entry measured at several concentrations or in several solvents becomes several samples.
"""

from __future__ import annotations

import re
import shutil
import tempfile
import threading
import time
import urllib.error
import urllib.request
import zipfile
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from app.modules.dataset.common import Blocked
from app.modules.dataset.sources import Sample, Source

ENTRIES = "https://bmrb.io/ftp/pub/bmrb/metabolomics/entry_directories/"
DOWNLOAD = "https://bmrb.io/metabolomics/mol_summary/zip_entry_directory.php?id={}"
LICENCE = 'public domain (bmrb.io: "disseminates (worldwide in the public domain)")'
ENTRY = re.compile(r'href="(bmse\d+)/"')
SET = re.compile(r"(?:^|/)nmr/([^/]+)")
TOKEN = re.compile(r"""^;(?P<text>.*?)^;(?=\s|\Z)|'(?P<single>.*?)'(?=\s|\Z)|"(?P<double>.*?)"(?=\s|\Z)|(?P<comment>\#[^\n]*)|(?P<bare>\S+)""",
                   re.M | re.S | re.X)
# What the entries call a solvent, and its name in rules.json as the spectrometers write it.
SOLVENTS = {"d2o": "D2O", "cdcl3": "CDCl3", "chloroform-d": "CDCl3", "dmso": "DMSO", "dmso-d6": "DMSO", "methanol": "MeOD", "methanol-d4": "MeOD",
            "cd3od": "MeOD", "ethanol": "EtOD", "benzene": "C6D6", "acetone": "Acetone", "acetone-d6": "Acetone"}
EMPTY = {".", "?", "", "na", "n/a"}
READERS, DOWNLOADS, ATTEMPTS = 8, 3, 5


def get(url: str) -> bytes:
    for attempt in range(1, ATTEMPTS + 1):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "nmrkit"}), timeout=300) as answer:
                return answer.read()
        except urllib.error.HTTPError as e:
            if e.code not in {429, 500, 502, 503, 504} or attempt == ATTEMPTS:
                raise
        except OSError:
            if attempt == ATTEMPTS:
                raise
        time.sleep(2 ** attempt)


def read_star(text: str) -> dict[str, list[str]]:
    """The values of every tag, in order. Which saveframe they come from is not kept."""
    found: dict[str, list[str]] = {}
    words = [(m.lastgroup, m[m.lastgroup]) for m in TOKEN.finditer(text) if m.lastgroup != "comment"]
    at = 0
    while at < len(words):
        kind, word = words[at]
        at += 1
        if kind != "bare":
            continue
        if word == "loop_":
            tags = []
            while at < len(words) and words[at][0] == "bare" and words[at][1].startswith("_"):
                tags.append(words[at][1])
                at += 1
            column = 0
            while at < len(words) and words[at] != ("bare", "stop_"):
                if not tags:
                    break
                found.setdefault(tags[column % len(tags)], []).append(words[at][1].strip())
                column += 1
                at += 1
        elif word.startswith("_") and at < len(words):
            found.setdefault(word, []).append(words[at][1].strip())
            at += 1
    return found


def stated(values: list[str] | None) -> list[str]:
    return list(dict.fromkeys(" ".join(v.split()) for v in values or [] if v.strip().lower() not in EMPTY))


def sets_of_samples(star: dict[str, list[str]]) -> dict[str, list[str]]:
    """The folders below nmr/ for every sample. A folder that is given to no single sample stands alone."""
    sample_of = dict(zip(star.get("_Experiment.ID", []), star.get("_Experiment.Sample_ID", [])))
    owners: dict[str, set[str]] = {}
    for experiment, path in zip(star.get("_Experiment_file.Experiment_ID", []), star.get("_Experiment_file.Directory_path", [])):
        if name := SET.search(path):
            owners.setdefault(name[1], set()).add(sample_of.get(experiment, ""))
    samples: dict[str, list[str]] = {}
    for folder, ids in sorted(owners.items()):
        alone = len(ids) != 1 or not ids - EMPTY
        samples.setdefault(folder if alone else f"sample_{next(iter(ids))}", []).append(folder)
    return samples


def solvents_of_samples(star: dict[str, list[str]]) -> dict[str, str]:
    """The solvent of every sample. The parameter files often name the one of an earlier measurement."""
    parts: dict[str, dict[str, float]] = {}
    columns = [star.get(f"_Sample_component.{c}", []) for c in ("Sample_ID", "Type", "Mol_common_name", "Concentration_val")]
    if len(set(map(len, columns))) != 1:
        return {}
    for sample, kind, name, share in zip(*columns):
        if kind.lower() == "solvent":
            parts.setdefault(sample, {})[name.lower()] = float(share) if re.fullmatch(r"\d+(\.\d+)?", share) else 0
    found = {}
    for sample, shares in parts.items():
        if len(shares) > 1 and not all(shares.values()) and "h2o" not in shares:
            continue  # a mixture that does not say what there is more of
        main = max(shares, key=shares.get)
        if main == "h2o":
            found[f"sample_{sample}"] = "H2O+D2O" if "d2o" in shares else "H2O"
        elif main in SOLVENTS:
            found[f"sample_{sample}"] = SOLVENTS[main]
    return found


def shift_reference(star: dict[str, list[str]]) -> str:
    pairs = zip(star.get("_Chem_shift_ref.Atom_type", []), star.get("_Chem_shift_ref.Mol_common_name", []))
    stated_ones = list(dict.fromkeys(f"{atom} {name}" for atom, name in pairs if name.lower() not in EMPTY))
    return f"shift reference stated by BMRB: {', '.join(stated_ones)}" if stated_ones else ""


def from_inchi(inchi: str) -> tuple[str, str]:
    """InChIKey and SMILES, if RDKit is installed. Many entries give the InChI only."""
    try:
        from rdkit import Chem, RDLogger
    except ImportError:
        return "", ""
    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromInchi(inchi)
    return Chem.InchiToInchiKey(inchi) or "", Chem.MolToSmiles(mol) if mol else ""


def describe(entry: str, star: dict[str, list[str]]) -> list[Sample]:
    """One sample for each physical sample of the entry; none if the entry has no spectra."""
    def first(tag: str) -> str:
        return next(iter(stated(star.get(tag))), "")

    inchis = [i for i in stated(star.get("_Chem_comp.InChI_code")) if i.startswith("InChI=1S/")]
    inchis = inchis or [i for i in stated(star.get("_Chem_comp_descriptor.Descriptor")) if i.startswith("InChI=1S/")][:1]
    smiles = dict(zip(star.get("_Chem_comp_SMILES.Type", []), star.get("_Chem_comp_SMILES.String", [])))
    people = [" ".join(stated([a, b])) for a, b in zip(star.get("_Entry_author.Given_name", []), star.get("_Entry_author.Family_name", []))]
    names = stated(star.get("_Chem_comp.Name"))
    words = [entry, first("_Entry.Title"), first("_Entry.BMRB_internal_directory_name"), *names]
    for tag in ("_Chem_comp_common_name.Name", "_Chem_comp_systematic_name.Name", "_Entity.Name", "_Assembly.Name",
                "_Sample_component.Vendor_product_name"):
        words += stated(star.get(tag))
    structures = [from_inchi(i) for i in inchis]
    title = first("_Entry.Title")
    if first("_Entry.Type") == "compound library":  # the title is that of the whole library
        title = names[0] if names else title
    review = [] if inchis else ["no InChI given"]
    if len(inchis) > 1:
        review.append(f"{len(inchis)} compounds listed")
    facts = dict(
        title=title or entry, name="; ".join(names) or title, inchi="; ".join(inchis),
        inchikey="; ".join(key for key, _ in structures if key),
        smiles=smiles.get("isomeric") or "; ".join(s for _, s in structures if s),
        formula=first("_Chem_comp.Formula").replace(" ", "") if len(inchis) < 2 else "",
        licence=LICENCE, credit="; ".join(p for p in dict.fromkeys(people) if p), doi=first("_Entry.DOI"),
        version=max(stated(star.get("_Release.Date")) + stated(star.get("_Entry.Last_release_date")), default=""),
        clues=";".join(dict.fromkeys(w.replace(";", " ") for w in words if w)), review="; ".join(review),
        note=shift_reference(star))
    solvents = solvents_of_samples(star)
    return [Sample(path=f"{entry}/{name}", solvent=solvents.get(name, ""), **facts) for name in sets_of_samples(star)]


def keep_sets(entry_zip: Path, target: Path, wanted: set[str]) -> None:
    """Copy the zip without the spectra of the entry's other samples."""
    with zipfile.ZipFile(entry_zip) as old, zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as new:
        for info in old.infolist():
            folder = SET.search(info.filename)
            if not folder or folder[1] in wanted:
                with old.open(info) as source, new.open(info, "w") as copy:
                    shutil.copyfileobj(source, copy, 1 << 20)


class Bmrb(Source):
    name = "bmrb"

    def __init__(self, cache: Path | None = None, fetch_url=get) -> None:
        super().__init__(cache)
        self.get = fetch_url
        self.sets: dict[str, tuple[set[str], bool]] = {}  # folders of each sample, and whether that is all the entry has
        self.turn = threading.Semaphore(DOWNLOADS)

    def samples(self, known: set[str] = frozenset()) -> Iterator[Sample]:
        entries = sorted(set(ENTRY.findall(self.get(ENTRIES).decode())))
        without = 0
        with ThreadPoolExecutor(READERS) as pool:
            for entry, data in zip(entries, pool.map(lambda e: self.get(f"{ENTRIES}{e}/{e}.str"), entries)):
                star = read_star(data.decode("utf-8", "replace"))
                samples, sets = describe(entry, star), sets_of_samples(star)
                without += not samples
                for sample in samples:
                    self.sets[sample.path] = (set(sets[sample.path.split("/")[1]]), len(samples) == 1)
                    yield sample
        print(f"{self.name}: {without} of {len(entries)} entries have no spectra")

    def fetch(self, sample: Sample, folder: Path) -> None:
        entry = sample.path.split("/")[0]
        wanted, whole = self.sets[sample.path]
        with tempfile.TemporaryDirectory(prefix="bmrb-") as work:
            received = Path(work) / f"{entry}.zip"
            with self.turn:
                received.write_bytes(self.get(DOWNLOAD.format(entry)))
            with zipfile.ZipFile(received) as z:
                if broken := z.testzip():
                    raise OSError(f"{entry}: {broken} did not arrive intact")
                if not any((m := SET.search(n)) and m[1] in wanted for n in z.namelist()):
                    raise Blocked("the download has no spectra of this sample")
            if whole:
                shutil.move(received, folder / received.name)
            else:
                keep_sets(received, folder / received.name, wanted)
