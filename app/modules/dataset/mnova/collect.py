"""Collect what the authors stored in MestReNova documents (.mnova).

With files, prints what each holds as JSON. With --bucket, reads every .mnova below original/, also inside
zip archives, and writes these tables to --root; --upload copies them to mnova/ in the bucket:

  documents.csv                one row per document
  spectra.csv.gz               one row per spectrum, with its parameters
  multiplets.csv.gz            the authors' multiplets: shift, pattern, couplings, number of atoms
  assignments.csv.gz           one row per assigned shift of an atom, or of one of its hydrogens
  structures.csv               the molecules drawn in the documents, compared with the sample's compound
  structure-suggestions.csv    samples without a compound whose documents show one single structure
  documents.jsonl.gz           everything that was read, molfiles included
  summary.json                 the numbers per source

Shifts that MestReNova predicted are left out. All tables name compounds: never copy them to anonymised/.
"""

from __future__ import annotations

import csv
import gzip
import io
import json
import re
import string
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

from app.modules.dataset.common import UsageError
from app.modules.dataset.mnova.reader import MnovaError, read
from app.modules.dataset.storage import connect
from app.modules.dataset.tables import read_table

INDEX, PREFIX = "original/index.csv", "mnova/"
TAIL = 65536
BATCH, THREADS = 200, 10  # files that one process takes at a time, and how many of them it reads at once
ATTEMPTS = 3
PARAMETERS = {
    "title": "Title", "comment": "Comment", "experiment": "Experiment", "nucleus": "Nucleus", "solvent": "Solvent",
    "temperature_K": "Temperature", "frequency_MHz": "Spectrometer Frequency", "pulse_sequence": "Pulse Sequence",
    "scans": "Number of Scans", "relaxation_delay_s": "Relaxation Delay", "acquisition_time_s": "Acquisition Time",
    "spectral_width_Hz": "Spectral Width", "lowest_frequency_Hz": "Lowest Frequency", "points": "Spectral Size",
    "acquired_points": "Acquired Size", "receiver_gain": "Receiver Gain", "pulse_width_us": "Pulse Width",
    "probe": "Probe", "instrument": "Spectrometer", "origin": "Origin", "acquired": "Acquisition Date",
}
PLACE = ["sample_id", "source", "file", "member"]
COLUMNS = {
    "documents.csv": PLACE + ["bytes", "version", "spectra", "multiplets", "molecules", "assigned_atoms",
                              "assignment_edits", "automatic_assignments", "problem"],
    "spectra.csv.gz": PLACE + ["spectrum", "copies", *PARAMETERS, "multiplets"],
    "multiplets.csv.gz": PLACE + ["spectrum", "nucleus", "solvent", "shift", "multiplicity", "couplings_Hz", "atoms", "label"],
    "assignments.csv.gz": PLACE + ["molecule", "atom", "element", "label", "hydrogen", "nucleus", "shift", "low", "high",
                                   "solvent", "spectrum", "multiplicity", "couplings_Hz", "correlations"],
    "structures.csv": PLACE + ["molecule", "smiles", "inchikey", "heavy_atoms", "assigned_atoms", "sample_inchikey", "agrees",
                               "samples_of_paper_with_it"],
    "structure-suggestions.csv": ["sample_id", "source", "source_path", "original_name", "smiles", "inchikey",
                                  "documents", "review"],
}


class RemoteFile(io.RawIOBase):
    """An object in the bucket, read in pieces, so that a zip archive need not be fetched whole."""

    def __init__(self, s3, bucket: str, key: str, size: int):
        self.s3, self.bucket, self.key, self.size = s3, bucket, key, size
        self.position = 0
        self.tail_start = max(0, size - TAIL)
        self.tail: bytes | None = None

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        self.position = offset + {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}[whence]
        return self.position

    def _range(self, start: int, end: int) -> bytes:
        answer = self.s3.get_object(Bucket=self.bucket, Key=self.key, Range=f"bytes={start}-{end - 1}")
        return answer["Body"].read()

    def read(self, size: int = -1) -> bytes:
        end = self.size if size is None or size < 0 else min(self.size, self.position + size)
        if end <= self.position:
            return b""
        if self.position >= self.tail_start:
            if self.tail is None:
                self.tail = self._range(self.tail_start, self.size)
            part = self.tail[self.position - self.tail_start:end - self.tail_start]
        else:
            part = self._range(self.position, end)
        self.position += len(part)
        return part


def is_document(name: str) -> bool:
    return name.lower().endswith(".mnova") and "__MACOSX" not in name and not name.rsplit("/", 1)[-1].startswith("._")


def find_files(s3, bucket: str) -> list[tuple[str, int]]:
    """All .mnova and .zip files of the samples."""
    letters = string.digits + string.ascii_uppercase

    def listing(prefix: str) -> list[tuple[str, int]]:
        pages = s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix)
        return [(o["Key"], o["Size"]) for page in pages for o in page.get("Contents", [])
                if o["Size"] and (is_document(o["Key"]) or o["Key"].lower().endswith(".zip"))]

    prefixes = [f"original/N{a}{b}" for a in letters for b in letters]
    with ThreadPoolExecutor(32) as pool:
        return [found for part in pool.map(listing, prefixes) for found in part]


def _retry(action):
    for attempt in range(ATTEMPTS):
        try:
            return action()
        except (MnovaError, zipfile.BadZipFile):
            raise
        except Exception:
            if attempt == ATTEMPTS - 1:
                raise


def _record(key: str, member: str, data: bytes) -> dict:
    record = {"file": key, "member": member, "bytes": len(data)}
    try:
        record["document"] = read(data)
    except MnovaError as error:
        record["problem"] = str(error)
    return record


def read_file(s3, bucket: str, key: str, size: int) -> list[dict]:
    """The documents in one file of the bucket: itself, or those in an archive."""
    try:
        if not key.lower().endswith(".zip"):
            return [_record(key, "", _retry(lambda: s3.get_object(Bucket=bucket, Key=key)["Body"].read()))]
        archive = _retry(lambda: zipfile.ZipFile(RemoteFile(s3, bucket, key, size)))
        return [_record(key, member.filename, _retry(lambda: archive.read(member)))
                for member in archive.infolist() if is_document(member.filename)]
    except Exception as error:  # a damaged archive must not end the run
        return [{"file": key, "member": "", "bytes": size, "problem": f"cannot be opened: {error}"[:200]}]


def _read_batch(job: tuple) -> list[dict]:
    bucket, files = job
    s3 = connect()
    with ThreadPoolExecutor(THREADS) as pool:
        return [r for records in pool.map(lambda f: read_file(s3, bucket, *f), files) for r in records]


def _batches(bucket: str, files: list) -> list[tuple]:
    """Spread the files so that a source with large documents does not end up in one batch."""
    count = max(1, len(files) // BATCH)
    return [(bucket, files[n::count]) for n in range(count)]


def _joined(value) -> str:
    return "/".join(str(v) for v in value) if isinstance(value, list) else str(value or "")


def _number(value) -> str:
    return "" if value is None else f"{value:.4f}".rstrip("0").rstrip(".")


def _in_columns(line: str) -> str:
    """An atom line whose coordinates are too large for their columns, with smaller ones."""
    atom = re.match(r"\s*" + r"\s*".join([r"(-?\d+\.\d{4})"] * 3) + r"(?= [A-Z*])", line)
    if not atom or atom.end() == 30:
        return line
    return "".join(f"{float(v) / 10000:10.4f}" for v in atom.groups()) + line[atom.end():]


def structure(molfile: str) -> dict | None:
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    molecule = Chem.MolFromMolBlock(molfile)
    if molecule is None:
        # Abbreviations such as COOEt can point to atoms that are not in the file.
        lines = [_in_columns(x) for x in molfile.split("\n") if not re.match(r"M  S[A-Z]{2} ", x)]
        molecule = Chem.MolFromMolBlock("\n".join(lines))
    if molecule is None or not molecule.GetNumAtoms() or any(a.GetAtomicNum() == 0 for a in molecule.GetAtoms()):
        return None
    return {"smiles": Chem.MolToSmiles(molecule), "inchikey": Chem.MolToInchiKey(molecule),
            "heavy_atoms": molecule.GetNumHeavyAtoms()}


def _assigned(molecule: dict) -> int:
    return sum(any(e["shifts"] for e in atom["entries"]) for atom in molecule["atoms"])


def _molecules(document: dict) -> list[dict]:
    """The molecules without copies: a document repeats one for every page, partly without the assignments."""
    kept: list[dict] = []
    for molecule in sorted(document["molecules"], key=_assigned, reverse=True):
        skeleton = [a.get("element") for a in molecule["atoms"]], molecule["molfile"].split("\n")[4 + len(molecule["atoms"]):]
        facts = _facts(molecule)
        if not any(skeleton == s and facts <= f for s, f, _ in kept):
            kept.append((skeleton, facts, molecule))
    return [m for _, _, m in kept]


def _facts(molecule: dict) -> set:
    return {(a["index"], e["hydrogen"], s["nucleus"], round(s["value"], 3))
            for a in molecule["atoms"] for e in a["entries"] for s in e["shifts"]}


def _correlations(molecule: dict, entry: dict) -> str:
    names = []
    for kind, links in entry["correlations"].items():
        partners = [f"{atom + 1}.{hydrogen}" for atom, hydrogen in links]
        names.append(f"{kind}:{','.join(partners)}")
    return " ".join(names)


def add_rows(tables: dict[str, list], place: dict, record: dict) -> None:
    """The rows of one document. Atoms count from 1; hydrogen 0 is the atom itself."""
    document = record.get("document")
    if not document:
        tables["documents.csv"].append({**place, "bytes": record["bytes"], "problem": record["problem"]})
        return
    first: dict[str, int] = {}
    number: dict[int, int] = {}
    copies: Counter = Counter()
    for i, spectrum in enumerate(document["spectra"]):
        # A 1D spectrum is stored again as the trace of each 2D spectrum.
        same = json.dumps(spectrum["parameters"], sort_keys=True)
        number[i] = first.setdefault(same, len(first) + 1)
        copies[number[i]] += 1
    multiplets, of_spectrum = {}, defaultdict(dict)
    for i, spectrum in enumerate(document["spectra"]):
        for multiplet in spectrum["multiplets"]:
            multiplets[multiplet["id"]] = multiplet
            of_spectrum[number[i]][multiplet["id"]] = multiplet
    solvent = {number[i]: _joined(s["parameters"].get("Solvent")) for i, s in enumerate(document["spectra"])}
    seen = set()
    for i, spectrum in enumerate(document["spectra"]):
        n = number[i]
        if n in seen:
            continue
        seen.add(n)
        values = {column: _joined(spectrum["parameters"].get(name)) for column, name in PARAMETERS.items()}
        tables["spectra.csv.gz"].append(
            {**place, "spectrum": n, "copies": copies[n], **values, "multiplets": len(of_spectrum[n]) or ""})
        for m in of_spectrum[n].values():
            tables["multiplets.csv.gz"].append({
                **place, "spectrum": n, "nucleus": values["nucleus"], "solvent": values["solvent"],
                "shift": _number(m["shift"]), "multiplicity": m["multiplicity"] or "",
                "couplings_Hz": " ".join(_number(j) for j in m["couplings"]), "atoms": m["atoms"] or "", "label": m["label"] or ""})
    molecules = _molecules(document)
    solvents = {s for s in solvent.values() if s}
    for n, molecule in enumerate(molecules, 1):
        tables["structures.csv"].append({**place, "molecule": n, **(structure(molecule["molfile"]) or {}),
                                         "assigned_atoms": _assigned(molecule) or ""})
        for atom in molecule["atoms"]:
            for entry in atom["entries"]:
                for shift in entry["shifts"]:
                    spectrum = number.get(shift.get("spectrum"))
                    multiplet = multiplets.get(shift.get("multiplet"), {})
                    tables["assignments.csv.gz"].append({
                        **place, "molecule": n, "atom": atom["index"] + 1, "element": atom.get("element", ""),
                        "label": atom["label"] or "", "hydrogen": entry["hydrogen"], "nucleus": shift["nucleus"] or "",
                        "shift": _number(shift["value"]), "low": _number(shift["low"]), "high": _number(shift["high"]),
                        "solvent": solvent.get(spectrum) or (next(iter(solvents)) if len(solvents) == 1 else ""),
                        "spectrum": spectrum or "", "multiplicity": multiplet.get("multiplicity") or "",
                        "couplings_Hz": " ".join(_number(j) for j in multiplet.get("couplings", [])),
                        "correlations": _correlations(molecule, entry)})
    history = document["history"]
    tables["documents.csv"].append({
        **place, "bytes": record["bytes"], "version": document["version"] or "", "spectra": len(first),
        "multiplets": sum(len(m) for m in of_spectrum.values()) or "", "molecules": len(molecules) or "",
        "assigned_atoms": max(map(_assigned, molecules), default=0) or "",
        "assignment_edits": history.get("Edit Molecule NMR Assignment", ""),
        "automatic_assignments": history.get("NMR Automatic Assignment", ""),
        "problem": "; ".join(sorted({m["error"] for m in molecules if m["error"]}))})


def compare_structures(tables: dict[str, list], index: dict[str, dict]) -> None:
    """Compare the drawings with the index, and list what they say about samples without a compound.

    Authors reuse a document for the next compound and leave the old drawing in it, so a structure that
    several compound numbers of one paper show says nothing about any of them.
    """
    def paper(sid: str) -> str:
        return index[sid]["source_path"].split("#")[0]

    shown, papers = defaultdict(set), defaultdict(set)
    for row in tables["structures.csv"]:
        if row.get("inchikey"):
            shown[row["sample_id"]].add((row["inchikey"], row["smiles"]))
            papers[paper(row["sample_id"]), row["inchikey"][:14]].add(row["sample_id"])
    for row in tables["structures.csv"]:
        known = index[row["sample_id"]]["inchikey"]
        row["sample_inchikey"] = known
        if row.get("inchikey"):
            row["samples_of_paper_with_it"] = len(papers[paper(row["sample_id"]), row["inchikey"][:14]])
            if known:
                row["agrees"] = ("yes" if row["inchikey"] == known else
                                 "except stereo" if row["inchikey"][:14] == known[:14] else "no")
    for sid, structures in sorted(shown.items()):
        sample = index[sid]
        if sample["inchikey"] or sample["smiles"] or len(structures) != 1:
            continue
        inchikey, smiles = next(iter(structures))
        if "." in smiles or len(papers[paper(sid), inchikey[:14]]) > 1:
            continue
        documents = {(r["file"], r["member"]) for r in tables["structures.csv"] if r["sample_id"] == sid}
        tables["structure-suggestions.csv"].append({
            "sample_id": sid, "source": sample["source"], "source_path": sample["source_path"],
            "original_name": sample["original_name"], "smiles": smiles, "inchikey": inchikey,
            "documents": len(documents), "review": sample["review"]})


def summary(tables: dict[str, list]) -> dict:
    result: dict[str, Counter] = defaultdict(Counter)
    samples: dict[tuple, set] = defaultdict(set)
    for row in tables["documents.csv"]:
        count = result[row["source"]]
        count["documents"] += 1
        count["not readable"] += "version" not in row
        samples[row["source"], "samples"].add(row["sample_id"])
        for column in ("multiplets", "molecules", "assigned_atoms"):
            if row.get(column):
                samples[row["source"], f"samples with {column.replace('_', ' ')}"].add(row["sample_id"])
    for name, column in (("spectra.csv.gz", "spectra"), ("multiplets.csv.gz", "multiplets")):
        for row in tables[name]:
            result[row["source"]][column] += 1
    for row in tables["assignments.csv.gz"]:
        result[row["source"]][f"assigned {row['nucleus']} shifts"] += 1
    for row in tables["structure-suggestions.csv"]:
        result[row["source"]]["structure suggestions"] += 1
    for (source, name), ids in samples.items():
        result[source][name] = len(ids)
    return {source: dict(sorted(count.items())) for source, count in sorted(result.items())}


def write_tables(folder: Path, tables: dict[str, list]) -> list[Path]:
    paths = []
    for name, columns in COLUMNS.items():
        text = io.StringIO(newline="")
        writer = csv.DictWriter(text, columns, restval="")
        writer.writeheader()
        writer.writerows(tables[name])
        data = text.getvalue().encode("utf-8-sig")
        paths.append(folder / name)
        paths[-1].write_bytes(gzip.compress(data, mtime=0) if name.endswith(".gz") else data)
    return paths


def _public(document: dict) -> dict:
    """The document without the places in the file, which mean nothing outside it."""
    return {**document, "spectra": [{k: v for k, v in s.items() if k != "offset"} for s in document["spectra"]],
            "molecules": [{k: v for k, v in m.items() if k not in ("offset", "end")} for m in document["molecules"]]}


def run(a, rules, s3=None) -> int:
    if a.files:
        for path in a.files:
            record = _record(str(path), "", path.read_bytes())
            if "document" in record:
                record["document"] = _public(record["document"])
            print(json.dumps(record, indent=1, ensure_ascii=False))
        return 0
    if not a.bucket or not a.root:
        raise UsageError("give .mnova files, or --bucket and --root")
    s3 = s3 or connect()
    index = {r["id"]: r for r in read_table(s3, a.bucket, INDEX)[0]}
    files = [(key, size) for key, size in find_files(s3, a.bucket)
             if (row := index.get(key.split("/")[1])) and a.source in (None, row["source"])]
    print(f"{len(files)} documents and archives to look into", flush=True)
    a.root.mkdir(parents=True, exist_ok=True)
    tables: dict[str, list] = {name: [] for name in COLUMNS}
    everything = a.root / "documents.jsonl.gz"
    with ProcessPoolExecutor(a.workers) as pool, gzip.open(everything, "wt", encoding="utf-8", compresslevel=5) as out:
        for records in pool.map(_read_batch, _batches(a.bucket, files)):
            for record in records:
                sid = record["file"].split("/")[1]
                place = {"sample_id": sid, "source": index[sid]["source"], "file": record["file"], "member": record["member"]}
                add_rows(tables, place, record)
                if "document" in record:
                    out.write(json.dumps({**place, "document": _public(record["document"])}, ensure_ascii=False) + "\n")
    for rows in tables.values():
        rows.sort(key=lambda row: (row.get("sample_id"), row.get("file", ""), row.get("member", "")))
    compare_structures(tables, index)
    paths = write_tables(a.root, tables) + [everything, a.root / "summary.json"]
    counts = summary(tables)
    paths[-1].write_text(json.dumps(counts, indent=1), encoding="utf-8")
    print(json.dumps(counts, indent=1))
    if a.upload:
        for path in paths:
            s3.put_object(Bucket=a.bucket, Key=PREFIX + path.name, Body=path.read_bytes())
        print(f"uploaded {len(paths)} files to {PREFIX}")
    return 0
