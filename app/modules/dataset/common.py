"""Helpers shared by the dataset commands."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
import zipfile
from pathlib import Path

STRUCTURE_EXT = {".mol", ".sdf", ".sd", ".mol2", ".cdx", ".cdxml", ".cml", ".smi", ".smiles", ".inchi", ".cif", ".xyz"}
JCAMP_EXT = {".jdx", ".dx", ".jcamp"}
RUN_PATTERN = r"AV\w*-\d{4}[A-Z]\d+"  # run names of the spectrometers, e.g. AV600-0101X01
VENDOR_NAMES = {"acqus", "acqu2s", "acqu3s", "fid", "ser", "pdata", "procs", "proc2s", "proc3s", "1r", "1i", "2rr", "procpar"}
MAX_ZIP_BYTES = 8 * 1024**3
NUMBER = r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?"
NUMERIC_VALUE = re.compile(rf"^(?:\(\d+\.\.\d+\)\s*)?(?:(?:{NUMBER}|yes|no)[\s,]*)*$", re.I)
TEXT_VALUE = re.compile(r"^[A-Za-z0-9_.+\-^()/*,=<>: \t]*$")
CAS_RE = re.compile(r"(?<![\d\-])(?<!\d\.)(\d{2,7})[-_](\d{2})[-_](\d)(?!\d|-|\.\d)")


class Blocked(Exception):
    """The sample must not be published."""


class UsageError(Exception):
    """The command cannot start: wrong id, locked index and similar."""


# Modules that move files or tables around, but do not decide what an anonymised copy holds.
NOT_IN_VERSION = {"articles.py", "bags.py", "bucket_bags.py", "compounds.py", "drawings.py", "formulas.py",
                  "grouping.py", "importer.py", "labels.py", "match.py", "publication.py", "reader.py",
                  "stats.py", "storage.py", "tables.py"}
RULES = Path(__file__).with_name("rules.json")


def load_rules(path: Path) -> dict:
    source = path.read_bytes()
    rules = json.loads(source)
    # The allow-list and the code that shapes the output are both part of the version.
    code = b"".join(f.read_bytes() for f in sorted(Path(__file__).parent.glob("*.py")) if f.name not in NOT_IN_VERSION)
    rules["version"] += "-" + hashlib.sha256(source + code).hexdigest()[:8]
    rules["_num"] = set(rules["numeric_parameters"])
    rules["_text"] = set(rules["text_parameters"])
    rules["_solvents"] = {norm(s): s for s in rules["solvents"]}
    rules["_solvents"] |= {norm(other): s for s, others in rules["solvent_synonyms"].items() for other in others}
    rules["_varian"] = {"number": set(rules["varian_numeric_parameters"]), "text": set(rules["varian_text_parameters"])}
    rules["_jeol"] = {"number": set(rules["jeol_numeric_parameters"]), "text": set(rules["jeol_text_parameters"])}
    rules["_jnum"] = {label(k) for k in rules["jcamp_numeric_fields"]}
    rules["_jtext"] = {label(k) for k in rules["jcamp_text_fields"]}
    rules["_jdata"] = {label(k) for k in rules["jcamp_data_fields"]}
    rules["_jtypes"] = {label(k) for k in rules["jcamp_spectrum_types"]}
    rules["_generic"] = {norm(w) for w in rules["generic_words"]} | set(rules["_solvents"])
    return rules


def read_text(path: Path) -> str:
    data = path.read_bytes()
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        text = data.decode("latin-1")
    return text.replace("\r\n", "\n")


def title_lines(text: str) -> list[str]:
    """The compound part of a title, without the group, person and amount lines."""
    out = []
    for line in text.splitlines():
        m = re.match(r"\s*Code\b[:\s]*(.*)", line, re.I)
        if m and m.group(1).strip(" ?-"):
            out.append(m.group(1).strip())
    return out


def norm(text: str) -> str:
    """Lower case, umlauts and accents folded, letters and digits only."""
    text = text.lower()
    for a, b in (("ä", "ae"), ("ö", "oe"), ("ü", "ue"), ("ß", "ss"), ("a\u0308", "ae"), ("o\u0308", "oe"), ("u\u0308", "ue")):
        text = text.replace(a, b)
    text = unicodedata.normalize("NFKD", text)
    return re.sub(r"[^a-z0-9]", "", text)


def label(text: str) -> str:
    """JCAMP labels are compared without case, spaces, dashes, slashes and underscores."""
    return re.sub(r"[\s\-/_]", "", text).upper()


def natural(path: Path) -> list:
    """Sort key that puts 2 before 10."""
    return [[(0, int(t), "") if t.isdigit() else (1, 0, t.lower()) for t in re.split(r"(\d+)", p) if t] for p in path.parts]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def files_of(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*")
                  if p.is_file() and not any(is_junk(x) for x in p.relative_to(folder).parts))


def tree_digest(manifest: dict[str, str]) -> str:
    """One checksum for a whole folder: relative paths and contents, not dates."""
    return hashlib.sha256("".join(f"{k}\0{v}\n" for k, v in sorted(manifest.items())).encode()).hexdigest()


def manifest_of(folder: Path) -> dict[str, str]:
    return {p.relative_to(folder).as_posix(): sha256(p) for p in files_of(folder)}


def valid_cas(m: re.Match) -> bool:
    digits = (m.group(1) + m.group(2))[::-1]
    return sum(int(d) * (i + 1) for i, d in enumerate(digits)) % 10 == int(m.group(3))


def is_junk(name: str) -> bool:
    return name.startswith("._") or name in {".DS_Store", "__MACOSX", "Thumbs.db"}


def lower_vendor_names(tree: Path) -> None:
    """Some old archives hold FID and PROCPAR in capitals; the formats use small letters."""
    for path in sorted(tree.rglob("*"), reverse=True):  # what is in a folder comes before the folder
        small = path.with_name(path.name.lower())
        if path.name != small.name and small.name in VENDOR_NAMES and not small.exists():
            path.rename(small)


def unpack(src: Path, work: Path, notes: list[str]) -> list[tuple[str, Path]]:
    """The source folder plus the content of any zip files in it, each with the prefix used in reports."""
    def zips(tree: Path, shown: str) -> list[tuple[Path, str]]:
        found = sorted(p for p in tree.rglob("*") if p.suffix.lower() == ".zip" and p.is_file() and not is_junk(p.name))
        return [(p, f"{shown}{p.relative_to(tree).as_posix()}: ") for p in found]

    trees, queue = [("", src)], zips(src, "")
    total = 0
    for n, (z, shown) in enumerate(queue):  # grows while zips within zips are found
        try:
            with zipfile.ZipFile(z) as f:
                total += sum(i.file_size for i in f.infolist())
                if total > MAX_ZIP_BYTES:
                    raise Blocked("zip files unpack to more than 8 GB")
                target = work / f"zip{n}"
                f.extractall(target)
                lower_vendor_names(target)
        except (zipfile.BadZipFile, RuntimeError, NotImplementedError, OSError) as e:
            notes.append(f"a zip file could not be read ({type(e).__name__})")
            continue
        trees.append((shown, target))
        queue += zips(target, shown)
    return trees


def allowed_value(key: str, value: str, rules: dict, notes: list[str]) -> str | None:
    if key in rules["_num"]:
        return value if NUMERIC_VALUE.match(value) else None
    if key not in rules["_text"] or not all(TEXT_VALUE.match(v) for v in value.splitlines()):
        return None
    if key == "SOLVENT":
        return solvent(value.strip("<> "), rules, notes, "<{}>")
    return value


def solvent(value: str, rules: dict, notes: list[str], form: str = "{}") -> str | None:
    if not value:
        return None
    known = rules["_solvents"].get(norm(value))
    if known is None:
        notes.append("solvent not in rules.json, left out")
        return None
    return form.format(known)
