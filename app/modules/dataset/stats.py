"""Count what the dataset in an S3 bucket holds: compounds, samples, spectra and how they were measured.

The figures come from the tables in the bucket and from the parameters of every spectrum in anonymised/.
Nothing is written to the bucket. Two files are written to --root:

  spectra.csv   one row per spectrum: sample, source, format, nuclei, experiment, solvent, field, probe, ...
                It is also the memory of the command: a later run reads only new and changed spectra.
  stats.json    the figures, as rows of chart, source, group, label and count. It names no compound.

Every chart is counted for each source and for "all". The compounds of the sources do not add up to
"all", because a compound can occur in several of them.

Samples imported since `dataset compounds` last ran are not in its table yet. They are counted as compounds by
their InChIKey, and the figure "samples not in the compound table" says how many there are. As long as it is
not zero, the numbers of compounds are preliminary.

A spectrum is one raw data set. A JCAMP file counts only in samples that have no raw data, because
beside raw data it is mostly an export of the same spectrum.
"""

from __future__ import annotations

import csv
import datetime as dt
import json
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from app.modules.dataset import jeol, varian
from app.modules.dataset.anonymise import proton_mhz
from app.modules.dataset.bags import EXPERIMENT, ONE_D
from app.modules.dataset.bruker import parse_parameters
from app.modules.dataset.common import UsageError, label
from app.modules.dataset.registry import ID_ALPHABET, read_csv
from app.modules.dataset.storage import connect
from app.modules.dataset.tables import read_table

WORKERS = 48
JCAMP_HEAD = 8000  # bytes; the parameters come before the points
READER = "2"  # raise it when a spectrum is read differently, so that a later run reads all of them again
COLUMNS = ["reader", "id", "source", "path", "etag", "format", "counted", "dimension", "nuclei", "experiment", "program", "solvent", "mhz",
           "temperature", "scans", "probe", "processed"]
ALL = "all"
SHOWN = 15  # labels of a long list that are kept for each source; the others are counted as OTHER
OTHER, NOT_STATED = "Other", "Not stated"

# Bruker's solvent table says DMSO where JEOL and JCAMP files say DMSO-d6: the same solvent
SOLVENTS = {"DMSO": "DMSO-d6", "Acetone": "Acetone-d6", "MeOD": "CD3OD", "Pyr": "Pyridine-d5", "THF": "THF-d8", "Tol": "Toluene-d8",
            "Toluene": "Toluene-d8", "DMF": "DMF-d7", "TFA": "TFA-d", "Cyclohexane": "Cyclohexane-d12", "None": ""}
MAGNETS = [60, 80, 90, 200, 250, 270, 300, 360, 400, 500, 600, 700, 750, 800, 850, 900, 950, 1000, 1100, 1200]
# Tried in this order: hsqcdietgpsi with a TOCSY step is an HSQC-TOCSY, and so on
EXPERIMENTS = [("HSQC-TOCSY", r"hsqc\w*(?:tocsy|dipsi|ml)"), ("DOSY", r"dosy|ledbp|stebp|dstebp|dbppste|bppste"),
               ("TOCSY", r"tocsy|dipsi|mlev"), ("NOESY", r"noesy"), ("ROESY", r"roesy"), ("HMBC", r"hmbc"), ("HMQC", r"hmqc"),
               ("HSQC", r"hsqc"), ("COSY", r"cosy"), ("INADEQUATE", r"inad"), ("J-resolved", r"jres"), ("HETCOR", r"hetcor|hxco")]
ONE_D_EXPERIMENTS = [("DEPT", r"dept"), ("APT", r"\bapt|jmod|attached"), ("Selective 1D", r"sel(?:co|no|ro|ml|dpfg|zg|na)")]
# The two or three letters that name a Bruker probe, and what the probe is built for
PROBES = {"BBO": "Broadband observe", "BBF": "Broadband observe", "BBFO": "Broadband observe", "DUL": "Carbon observe", "DCH": "Carbon observe",
          "TXO": "Carbon observe", "QNP": "Four nuclei (QNP)", "BBI": "Inverse", "TBI": "Inverse", "TXI": "Inverse", "TCI": "Inverse",
          "QCI": "Inverse", "QXI": "Inverse", "TBO": "Broadband observe", "SEI": "Inverse"}
OLD_PROBES = [("Inverse", r"multinuclear inverse"), ("Broadband observe", r"broadband observe"), ("Carbon observe", r"dual 13C")]
PROBE = re.compile(r"\b(CPP?|PA|PI|CRP?|CP)?\s?(?:[\d.]*\s)?(BBFO|BBO|BBF|DUL|DCH|TXO|QNP|BBI|TBI|TXI|TCI|QCI|QXI|TBO|SEI)", re.I)
PROBE_ID = re.compile(r"Z\d{5,6}[_/]\d{4}")

NUCLEI = {"Proton": "1H", "Carbon13": "13C", "Nitrogen15": "15N", "Fluorine19": "19F", "Phosphorus31": "31P"}  # as JEOL writes them
ELEMENT = re.compile(r"([A-Z][a-z]?)(\d*)")
WEIGHTS = [100, 200, 300, 400, 500, 600, 700, 800, 1000]
ELEMENTS = {"N": "Nitrogen", "O": "Oxygen", "S": "Sulfur", "P": "Phosphorus", "F": "Fluorine", "Cl": "Chlorine", "Br": "Bromine",
            "I": "Iodine", "Si": "Silicon", "B": "Boron"}
NON_METALS = {"H", "D", "T", "C", "Se", "Te", "As", "He", "Ne", "Ar", "Kr", "Xe", "At", "Ge", "Sb", *ELEMENTS}
LICENCES = [("CDLA-Sharing", r"CDLA-Sharing"), ("CDLA-Permissive", r"CDLA-Permissive"), ("ODC-DbCL", r"DbCL"), ("CC0", r"CC0|CC-zero"),
            ("CC BY-NC-ND", r"BY-NC-ND"), ("CC BY-NC-SA", r"BY-NC-SA"), ("CC BY-NC", r"BY-NC|Attribution-NonCommercial"),
            ("CC BY-ND", r"BY-ND"), ("CC BY-SA", r"BY-SA"), ("CC BY", r"CC.BY"), ("Public domain", r"public domain")]
STATES = {"clean": "Ready for training", "held": "On hold: no clear licence", "blocked": "Blocked by the check, or no usable signal",
          "withheld": "Taken out by hand"}
# What structure elucidation usually asks for; the last one is the full set
SETS = [("¹H", ["1H"]), ("¹³C", ["13C"]), ("COSY", ["COSY"]), ("HSQC or HMQC", ["HSQC"]), ("HMBC", ["HMBC"]), ("NOESY or ROESY", ["NOE"]),
        ("¹H and ¹³C", ["1H", "13C"]), ("¹H, ¹³C, COSY, HSQC and HMBC", ["1H", "13C", "COSY", "HSQC", "HMBC"])]
SAME_USE = {"HMQC": "HSQC", "NOESY": "NOE", "ROESY": "NOE"}


# --- one spectrum ---------------------------------------------------------------------------------------------

def experiment_name(program: str, dimension: int, nuclei: list[str]) -> str:
    """The name chemists use, as far as the pulse program tells it."""
    if dimension > 1:
        return next((name for name, pattern in EXPERIMENTS if re.search(pattern, program, re.I)), "Other 2D")
    if EXPERIMENT.search(program) or re.search("jmod|apt|sel", program, re.I):  # noesypr1d is an ordinary 1H spectrum
        if not ONE_D.search(program):
            found = next((name for name, pattern in ONE_D_EXPERIMENTS if re.search(pattern, program, re.I)), "")
            if found:
                return found
    return nuclei[0] if nuclei else "Other 1D"


def magnet(mhz: str) -> str:
    """400 for 399.9 or 401: the size people call the magnet by."""
    if not mhz:
        return ""
    nearest = min(MAGNETS, key=lambda m: abs(m - float(mhz)))
    return str(nearest) if abs(nearest - float(mhz)) <= 0.025 * nearest else OTHER


def whole(value: str, low: float, high: float) -> str:
    try:
        return str(round(float(value))) if low <= float(value) <= high else ""
    except (TypeError, ValueError):
        return ""


def fact_row(nuclei: list[str], dimension: int, program: str, solvent: str, mhz: str, temperature="", scans="", probe="") -> dict:
    nuclei = [NUCLEI.get(n, n) for n in nuclei if n and n not in {"off", "Unknown"}]
    return {"dimension": dimension, "nuclei": "-".join(nuclei), "experiment": experiment_name(program, dimension, nuclei),
            "program": program, "solvent": SOLVENTS.get(solvent, solvent), "mhz": magnet(mhz),
            "temperature": whole(temperature, 100, 500), "scans": whole(scans, 1, 10**7), "probe": probe.strip()}


def bruker_facts(acqus: str, acqu2s: str, twod: bool) -> dict:
    first = {k: v.strip("<> ") for k, v in reversed(parse_parameters(acqus))}
    second = {k: v.strip("<> ") for k, v in reversed(parse_parameters(acqu2s))} if twod else {}
    nucleus = first.get("$NUC1", "")
    return fact_row([nucleus, second.get("$NUC1", "")], 2 if twod else 1, first.get("$PULPROG", ""), first.get("$SOLVENT", ""),
                    proton_mhz(nucleus, first.get("$BF1", "")), first.get("$TE", ""), first.get("$NS", ""), first.get("$PROBHD", ""))


def varian_facts(procpar: str) -> dict:
    facts, values = varian.facts(procpar), varian.values_of(procpar)
    nuclei = facts["nuclei"].split("-")
    celsius = whole(values.get("temp", ""), -150, 200)
    mhz = facts["mhz"] or proton_mhz(nuclei[0], values.get("sfrq", ""))
    return fact_row(nuclei, len(nuclei), facts["program"], facts["solvent"], mhz,
                    str(float(celsius) + 273.15) if celsius else "", values.get("ct") or values.get("nt", ""))


def jeol_facts(blob: bytes) -> dict:
    facts, order = jeol.facts(blob), ">" if blob[8] == 0 else "<"
    numbers = {name: jeol.struct.unpack_from(order + "di"[kind == 1], raw, 16)[0] for name, kind, raw in jeol.records(blob) if kind in (1, 2)}
    nuclei = facts["nuclei"].split("-")
    celsius = numbers.get("temp_get")
    return fact_row(nuclei, len(nuclei), facts["program"], facts["solvent"], facts["mhz"],
                    str(celsius + 273.15) if celsius is not None and celsius < 200 else str(celsius or ""),
                    str(numbers.get("total_scans") or numbers.get("scans") or ""))


def jcamp_facts(text: str) -> dict:
    head = {label(k): v.strip(" ^\r") for k, v in re.findall(r"^##([^=\n]+)=(.*)$", text, re.M)}

    def value(key: str) -> str:
        return head.get(label(key), "")

    twod = "ND" in value("DATA TYPE").upper().split() or "2D" in value("NTUPLES").upper() or value("NUM DIM") == "2"
    listed = [n.strip(" ^<>") for n in value(".NUCLEUS").split(",") if n.strip(" ^<>")]
    first = value(".OBSERVE NUCLEUS") or (listed[-1] if listed else "")
    # .NUCLEUS lists F1 first; in a homonuclear spectrum both are the same
    nuclei = [first, listed[0]] if twod and len(listed) > 1 else [first]
    return fact_row(nuclei, 2 if twod else 1, value(".PULSE SEQUENCE"), value(".SOLVENT NAME"),
                    proton_mhz(first, value(".OBSERVE FREQUENCY")), scans=value(".AVERAGES"))


# --- all spectra of the bucket ----------------------------------------------------------------------------------

def list_objects(s3, bucket: str, top: str) -> dict[str, tuple[int, str]]:
    """Size and ETag of every file. The first letters of the ids are listed at the same time, which is much faster."""
    def one(prefix: str) -> list:
        return [(o["Key"], (o["Size"], o["ETag"].strip('"'))) for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix)
                for o in page.get("Contents", [])]
    with ThreadPoolExecutor(WORKERS) as pool:
        return {key: facts for found in pool.map(one, [f"{top}/N{c}" for c in ID_ALPHABET]) for key, facts in found}


def spectra_of(files: dict[str, tuple[int, str]]) -> dict[str, tuple[str, str, str, bool]]:
    """Folder or file of each spectrum: sample, format, parameter file, whether it is 2D."""
    found = {}
    for key in files:
        parts = key.split("/")
        if len(parts) < 4:
            continue
        home, name = "/".join(parts[:3]), parts[-1]
        if len(parts) == 4 and name == "acqus":
            twod = f"{home}/ser" in files or f"{home}/acqu2s" in files and f"{home}/fid" not in files
            found[home] = (parts[1], "Bruker", key, twod)
        elif len(parts) == 4 and name == "procpar":
            found[home] = (parts[1], "Varian/Agilent", key, False)
        elif parts[2] == "jeol" and name.endswith(".jdf"):
            found[key] = (parts[1], "JEOL", key, False)
        elif parts[2] == "jcamp" and name.endswith(".jdx"):
            found[key] = (parts[1], "JCAMP only", key, False)
    return found


def read_spectra(s3, bucket: str, files: dict, sources: dict[str, str], known: list[dict]) -> list[dict]:
    before = {(r["path"], r["etag"]): r for r in known if r.get("reader") == READER}
    spectra = {path: s for path, s in spectra_of(files).items() if s[0] in sources}  # a new sample may not be in the tables yet
    processed = {"/".join(k.split("/")[:3]) for k in files if re.search(r"/pdata/[^/]+/(?:1r|2rr)$", k)}
    with_raw = {sid for sid, kind, _, _ in spectra.values() if kind != "JCAMP only"}

    def get(key: str, last: int | None = None) -> bytes:
        return s3.get_object(Bucket=bucket, Key=key, **({"Range": f"bytes=0-{last}"} if last else {}))["Body"].read()

    def text(key: str, last: int | None = None) -> str:
        blob = get(key, last)
        try:
            return blob.decode("utf-8")
        except UnicodeDecodeError:
            return blob.decode("latin-1")

    def one(item) -> dict:
        path, (sid, kind, key, twod) = item
        etag = files[key][1]
        row = before.get((path, etag))
        if row is None:
            if kind == "Bruker":
                second = f"{path}/acqu2s"
                facts = bruker_facts(text(key), text(second) if twod and second in files else "", twod)
            elif kind == "Varian/Agilent":
                facts = varian_facts(text(key))
            elif kind == "JEOL":
                facts = jeol_facts(get(key))
            else:
                facts = jcamp_facts(text(key, JCAMP_HEAD))
            row = {"reader": READER, "path": path, "etag": etag, "format": kind, **facts}
        return {**row, "id": sid, "source": sources[sid], "counted": "yes" if kind != "JCAMP only" or sid not in with_raw else "",
                "processed": "yes" if path in processed else ""}

    with ThreadPoolExecutor(WORKERS) as pool:
        return list(pool.map(one, sorted(spectra.items())))


# --- the figures ------------------------------------------------------------------------------------------------

def superscript(nucleus: str) -> str:
    return re.sub(r"\d", lambda d: "⁰¹²³⁴⁵⁶⁷⁸⁹"[int(d[0])], nucleus)


def probe_type(name: str) -> str:
    """What the probe is built for."""
    if found := PROBE.search(name):
        cold = (found[1] or "").upper().startswith("C")
        return f"{PROBES[found[2].upper()]}, {'cryogenic' if cold else 'room temperature'}"
    if re.search(r"\bMAS\b", name):
        return "Solid state (MAS)"
    old = next((kind for kind, pattern in OLD_PROBES if re.search(pattern, name, re.I)), "")
    return f"{old}, room temperature" if old else OTHER if name else NOT_STATED


def full_probe_names(names: set[str]) -> dict[str, str]:
    """TopSpin 4 may give only the number of a probe. Its full name is in the files of another spectrum."""
    by_number = {number[0].replace("/", "_"): name for name in sorted(names) if (number := PROBE_ID.search(name)) and number[0] != name}
    return {name: by_number.get(name, name) for name in names}


def atoms(formula: str) -> Counter:
    """C10H16O, also with salts: C5H14NO.Cl or 2C2H6O."""
    total: Counter = Counter()
    for part in re.sub(r"[+-]\d*$|[\[\]\s]", "", formula).split("."):
        times = re.match(r"\d+", part)
        for element, count in ELEMENT.findall(part):
            total[element] += int(count or 1) * int(times[0] if times else 1)
    return total


def weight_class(weight: float) -> str:
    top = next((w for w in WEIGHTS if weight < w), None)
    if top is None:
        return f"{WEIGHTS[-1]} or more"
    below = WEIGHTS[WEIGHTS.index(top) - 1] if top != WEIGHTS[0] else 0
    return f"{below}–{top}" if below else f"under {top}"


def licence_name(licence: str) -> str:
    return next((name for name, pattern in LICENCES if re.search(pattern, licence, re.I)), "No clear licence")


def add_new_samples(index: list[dict], compounds: list[dict], links: list[dict]) -> tuple[list[dict], dict[str, list[str]], int]:
    """Compounds, their samples, and the number of samples that the compound table does not know yet.

    The new samples join the compound with their InChIKey, or make a new one. If stereoisomers share that key,
    they join the first; `dataset compounds` looks closer.
    """
    source_of = {r["id"]: r["source"] for r in index}
    compounds = [dict(c) for c in compounds]
    of_sample: dict[str, list[str]] = defaultdict(list)
    for link in links:
        if link["sample_id"] in source_of:
            of_sample[link["compound_id"]].append(link["sample_id"])
    linked = {link["sample_id"] for link in links}
    by_key: dict[str, dict] = {}
    for c in compounds:
        by_key.setdefault(c["inchikey"], c)
    new = [r for r in index if r["id"] not in linked]
    for r in new:
        if not (key := r["inchikey"]):
            continue
        if key not in by_key:
            by_key[key] = {"compound_id": key, "inchikey": key, "formula": r["formula"], "samples": "0", "sources": ""}
            compounds.append(by_key[key])
        c = by_key[key]
        of_sample[c["compound_id"]].append(r["id"])
        c["samples"] = str(int(c["samples"]) + 1)
        c["sources"] = "; ".join(sorted({*filter(None, c["sources"].split("; ")), r["source"]}))
    return compounds, of_sample, len(new)


def group_sources(groups: list[str], *tables: list[dict]) -> None:
    """Count several small sources as one: "small=x,y" puts x and y under the name small."""
    name_of = {source: name for name, _, members in (g.partition("=") for g in groups) for source in members.split(",")}
    for table in tables:
        for r in table:
            if "sources" in r:  # a compound
                r["sources"] = "; ".join(sorted({name_of.get(s, s) for s in r["sources"].split("; ")}))
            else:
                r["source"] = name_of.get(r["source"], r["source"])


def few(count: int, largest: int) -> str:
    return str(count) if count < largest else f"{largest} or more"


class Figures:
    def __init__(self):
        self.counts: dict[tuple[str, str], Counter] = defaultdict(Counter)

    def add(self, chart: str, sources, name: str, group: str = "", count: int = 1) -> None:
        for source in {ALL, *sources}:
            self.counts[chart, source][group, name] += count

    def rows(self, long_lists: set[str]) -> list[dict]:
        kept = defaultdict(set)
        for (chart, _), counts in self.counts.items():
            kept[chart] |= {key for key, _ in counts.most_common(SHOWN if chart in long_lists else None)}
        rows = []
        for (chart, source), counts in sorted(self.counts.items()):
            merged: Counter = Counter()
            for key, count in counts.items():
                merged[key if key in kept[chart] else (key[0], OTHER)] += count
            rows += [{"chart": chart, "source": source, "group": group, "label": name, "count": count}
                     for (group, name), count in sorted(merged.items(), key=lambda x: (-x[1], x[0]))]
        return rows


def count_spectra(figures: Figures, spectra: list[dict]) -> None:
    probes = full_probe_names({r["probe"] for r in spectra if r["format"] == "Bruker"})
    for r in spectra:
        def add(chart: str, name: str, group: str = "", r=r) -> None:
            figures.add(chart, [r["source"]], name or NOT_STATED, group)

        twod = str(r["dimension"]) != "1"
        nuclei = superscript(r["nuclei"])
        name = superscript(r["experiment"]) if r["experiment"][:1].isdigit() else r["experiment"]
        add("totals", "spectra")
        add("nucleus", nuclei.replace("-", ", ") if twod else nuclei, "2D" if twod else "1D")
        add("solvent", r["solvent"])
        add("temperature", f"{r['temperature']} K" if r["temperature"] else "")
        add("experiment", name, "2D" if twod else "1D")
        add("pulse_program", r["program"])
        add("scans", r["scans"])
        add("magnet", r["mhz"])
        add("manufacturer", r["format"])
        if r["format"] == "Bruker":
            add("probe_type", probe_type(probes[r["probe"]]))
            add("probe_model", probes[r["probe"]])


def count_exports(figures: Figures, spectra: list[dict]) -> None:
    """The JCAMP files that are not counted, and how many of them have no raw data of the same kind beside them."""
    raw = {(r["id"], r["nuclei"]) for r in spectra if r["counted"]}
    for r in spectra:
        if not r["counted"]:
            figures.add("exports", [r["source"]], "beside raw data")
            if (r["id"], r["nuclei"]) not in raw:
                figures.add("exports", [r["source"]], "without raw data of the same nuclei")


def count_samples(figures: Figures, index: list[dict], spectra: list[dict], of_sample: dict[str, list[str]], compounds: list[dict],
                  licences: dict[str, str]) -> None:
    measured: dict[str, set[str]] = defaultdict(set)
    number: Counter = Counter()
    for r in spectra:
        number[r["id"]] += 1
        measured[r["id"]].add(SAME_USE.get(r["experiment"], r["experiment"]))
    source_of = {r["id"]: r["source"] for r in index}
    known = {sid for cid, sids in of_sample.items() if cid for sid in sids}
    for r in index:
        figures.add("totals", [r["source"]], "samples")
        figures.add("structure", [r["source"]], "With a known structure" if r["id"] in known else "Without a structure")
        figures.add("state", [r["source"]], STATES.get(r["anonymised"], r["anonymised"] or "Not processed yet"))
        figures.add("licence", [r["source"]], licence_name(r["licence"] or licences.get(r["source"], "")))
    for sid, count in number.items():
        figures.add("totals", [source_of[sid]], "samples with spectra")
        figures.add("spectra_per_sample", [source_of[sid]], few(count, 10))
        for name, needed in SETS:
            if measured[sid].issuperset(needed):
                figures.add("sample_sets", [source_of[sid]], name)
    for compound in compounds:
        by_source = defaultdict(set)
        for sid in of_sample[compound["compound_id"]]:
            by_source[source_of[sid]] |= measured.get(sid, set())
        everything = set().union(*by_source.values())
        for name, needed in SETS:
            if everything.issuperset(needed):
                figures.counts["compound_sets", ALL]["", name] += 1
            for source, there in by_source.items():
                if there.issuperset(needed):
                    figures.counts["compound_sets", source]["", name] += 1


def count_compounds(figures: Figures, compounds: list[dict]) -> None:
    try:
        from rdkit import Chem
    except ImportError as e:
        raise UsageError("stats needs RDKit for the molecular weights") from e
    table = Chem.GetPeriodicTable()
    for c in compounds:
        sources = c["sources"].split("; ")

        def add(chart: str, name: str, sources=sources) -> None:
            figures.add(chart, sources, name)

        add("totals", "compounds")
        add("samples_per_compound", few(int(c["samples"]), 6))
        add("sources_per_compound", str(len(sources)))
        content = atoms(c["formula"])
        if not content:
            add("weight", NOT_STATED)
            continue
        add("weight", weight_class(sum(table.GetAtomicWeight({"D": "H", "T": "H"}.get(e, e)) * n for e, n in content.items())))
        for element in content:
            if element in ELEMENTS:
                add("element", ELEMENTS[element])
        if set(content) - NON_METALS:
            add("element", "A metal")


def load_spectra(s3, bucket: str, root: str, index: list[dict]) -> list[dict]:
    """The parameters of every spectrum in anonymised/, remembered in spectra.csv."""
    memory = Path(root) / "spectra.csv"
    memory.parent.mkdir(parents=True, exist_ok=True)
    files = list_objects(s3, bucket, "anonymised")
    spectra = read_spectra(s3, bucket, files, {r["id"]: r["source"] for r in index}, read_csv(memory) if memory.exists() else [])
    with open(memory, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, COLUMNS)
        writer.writeheader()
        writer.writerows(spectra)
    return spectra


def command(a) -> str:
    """The command that makes these figures again."""
    given = [f"--{name} {' '.join(values)}" for name, values in (("licence", a.licence), ("group", a.group)) if values]
    return " ".join(["python -m app.cli dataset stats --bucket", a.bucket, "--root work", *given])


def run(a, rules, s3=None) -> int:
    s3 = s3 or connect()
    index, _, _ = read_table(s3, a.bucket, "original/index.csv")
    compounds, _, _ = read_table(s3, a.bucket, "original/compounds.csv")
    links, _, _ = read_table(s3, a.bucket, "original/compound-samples.csv")
    if not index or not compounds:
        raise UsageError(f"{a.bucket} needs original/index.csv and original/compounds.csv; run import and compounds first")
    spectra = load_spectra(s3, a.bucket, a.root, index)
    group_sources(a.group, index, spectra, compounds)
    compounds, of_sample, new = add_new_samples(index, compounds, links)
    counted = [r for r in spectra if r["counted"]]
    figures = Figures()
    count_spectra(figures, counted)
    count_exports(figures, spectra)
    count_samples(figures, index, counted, of_sample, compounds, dict(x.split("=", 1) for x in a.licence))
    count_compounds(figures, compounds)
    if new:
        figures.counts["totals", ALL]["", "samples not in the compound table"] = new
    rows = figures.rows({"solvent", "temperature", "pulse_program", "scans", "probe_model", "nucleus"})
    made = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    (Path(a.root) / "stats.json").write_text(json.dumps({"made": made, "command": command(a), "rows": rows}, ensure_ascii=False, indent=0), encoding="utf-8")
    total = figures.counts["totals", ALL]
    print(f"{total['', 'compounds']} compounds, {total['', 'samples']} samples, {total['', 'spectra']} spectra "
          f"in {total['', 'samples with spectra']} samples")
    if new:
        print(f"preliminary: {new} samples are not in the compound table yet and were counted by InChIKey; run compounds")
    print(f"{len(spectra) - len(counted)} JCAMP files beside raw data are not counted")
    return 0
