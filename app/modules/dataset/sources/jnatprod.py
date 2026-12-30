"""How the folders of J. Nat. Prod. papers are read, before sifolders.py sorts them into samples.

Natural products come with many 2D spectra. Their folders give names rather than numbers, repeat the figure numbers of
the supporting information, which look like compound numbers, and use names of experiments that are rare elsewhere.
Many papers have one zip for each compound, with nothing but experiments in it.
"""

from __future__ import annotations

import re
from collections.abc import Callable

from app.modules.dataset.common import is_junk
from app.modules.dataset.labels import read_label
from app.modules.dataset.sources.sifolders import Place, bare, group, roots_of

FIGURE = re.compile(r"\(?\bfig(?:ure|\.)?[\s_]*S?-?\d+[a-z]?(?:-\d+)?\)?[.:,]?|\(S\d{1,3}\)|(?<![A-Za-z0-9])S\d{1,3}[.:]?(?=[\s_-]*(?:1H|13C|[HC]-?NMR|COSY|HSQC|HMBC|NOESY|ROESY|DEPT))", re.I)
NUMBER_FIRST = re.compile(r"^\((\d{1,3}[a-z]?)\)[\s_-]*(.*[a-z]{4}.*)$")
LEADING = re.compile(r"^(?:(?:the|raw|original|nmr|data|files?|spectra|spectrum|fids?|for|of|publications?|and)(?:[\s_-]+|$))+", re.I)
# Names of experiments and conditions that say nothing about the compound
EXPERIMENT = re.compile(
    r"(?<![A-Za-z])(?:gdqf?cosy|dqf?[\s_-]*cosy|dqf|1?H-?1?H[\s_-]*COSY|1H-HCOSY|H-?HCOSY|HNHMBC|(?:LR-)?HSQMBC|HECADE|HSQC-?TOCSY|H2BC|DIPSI-?2?|DEPTT|DEPTQ?|"
    r"g?noe(?:sy)?1?d?|gtxy\d*|1?D?-?TOCSY1?D?|(?:t|r)oesy|hf\d|int\.?|MNR|pfg|edited|ed|presat|wet|selective|zoom|expansion|repeat|full)(?![a-z])"
    r"(?:[\s_-]*\d{1,2}(?:\.\d{1,2})?(?:[\s_-]*ppm)?(?![\dA-Za-z]))?"
    r"|(?<!\d)\d{1,2}[._]?\d{0,2}[\s_-]*ppm|\bscan\d+|(?<![A-Za-z0-9])\d{3}\s?K(?![A-Za-z])|(?<![A-Za-z])mix(?:ing)?T?[\s_]*\d+[\s_]*ms(?:ec)?", re.I)
CONDITIONS = re.compile(r"\([^()]*MHz[^()]*\)|(?<![A-Za-z])DEPT[\s_-]*Q?[\s_-]*\d{2,3}|(?<![A-Za-z])spectr(?:um|a)(?:[\s_]+of)?(?![a-z])", re.I)
TRAILING = re.compile(r"(?:[\s_]+(?:raw|files?|data|nmr|in|at))+$", re.I)
COUNTED = re.compile(r"^\d{1,2}-\s*(?=[A-Z][a-z]{4})")  # 'FID for publication 2-Shirazine A'
# Papers whose folders hold numbers and codes that are not the compound's, found by reading them. By the start of the
# zip's name: how a path begins, up to and including the compound; or only the compound, if there is a group.
ONE_COMPOUND = {
    "np1c01014": r"[^/]+(?=/)",
    "np3c00174": r"(ent-clavilactone J)[^/]*(?=/)",
    "np3c00664": r".*?/(Cmpd\d) ",
    "np3c01075": r"Compound \w+(?=/)",
    "np3c01157": r"(\w+)_NMR(?=/)",
    "np3c01161": r"[^/]+(?=/)",
    "np3c01285": r"[^/]+/(Akedanone \w)(?=/)",
    "np3c01289": r"(?:[^/]*/)*?([^/]+\(\d\))_",
    "np4c00158": r"(Neopetromin)\d*(?=/)",
    "np4c00483": r"(Triorsellinaldehyde)[^/]*(?=/)",
    "np4c00733": r"[^/]+(?=/)",
    "np5c00019": r"[^/]+/(\w+?)_[^/]*(?=/)",
    "np5c00322": r"\d+(?=-)",
    "np5c00423": r"(Terreuside \w)/(?!3[35]-13C)",  # the 13C spectra of C and E carry the code of the other compound
    "np5c00770": r"FID for publication \d+-\s*([^/]+?)(?: in [^/]*)?(?=/)",
    "np5c00870": r"(?:[^/]*/)*?([^/]+\(\d\))(?=/)",
    "np5c00926": r"[^/]+(?=/)",
    "np5c01252": r"[^/]+/NMR-(\d+)",
    "np5c01579": r"\d+_[^/]+(?=/)",
    "np6c00068": r"Lyngbyabellin\w+(?=/)",
    "np6c00128": r"[^/]+/([^/]+?)(?:_1H|_600MHz)?(?=/)",
    "np6c00195": r"Raw NMR for (compound [^/]+)(?=/)",
    "np6c00589": r"(?:[^/]*/)*?([^/]+)(?=/[^/]+$)",
    "np9b01111": r"[^/]+/(\d+)_",
}
MOST_IN_ZIP = 14  # experiments in a zip that has only one compound


def clean(part: str) -> str:
    """A folder or file name without figure numbers and rare experiment names."""
    stem, dot, suffix = part.rpartition(".")
    if not dot or len(suffix) > 5 or not suffix.isalpha():
        stem, suffix = part, ""
    text = EXPERIMENT.sub(" ", CONDITIONS.sub(" ", FIGURE.sub(" ", stem))).strip()
    if (rest := LEADING.sub("", text)) != text:
        text = COUNTED.sub("", rest)
    text = TRAILING.sub("", text.strip())
    if m := NUMBER_FIRST.match(text):
        text = f"{m[2]} ({m[1]})"
    return (re.sub(r"\s+", " ", text).strip(" _-.,") or "NMR") + (f".{suffix}" if suffix else "")


def says_nothing(root: str) -> bool:
    """Whether a path names experiments and numbers only."""
    return not re.search(r"[A-Za-z]{2}|\d[a-z]\b", " ".join(LEADING.sub("", bare(clean(p))).replace("NMR", "") for p in root.split("/")))


def of_one_compound(path: str, zip_name: str) -> Place | None:
    """The compound of a path in a paper that is listed in ONE_COMPOUND."""
    pattern = next((p for start, p in ONE_COMPOUND.items() if zip_name.startswith(start)), "")
    if not pattern or not (m := re.match(pattern, path.removeprefix(zip_name.rsplit(".", 1)[0] + "/"), re.I)):
        return None
    text = m[m.lastindex or 0]
    if at_end := re.search(r"[a-z]{4}.*\((\d{1,3}[a-z]?)\)$", text):  # (10Z)-axinyssene (4)
        return Place(at_end[1], at_end[1])
    label = read_label(text)
    if not label.number:
        return Place(label.name or label.code or text)
    form = label.form.strip("-()")
    return Place(f"{label.number} {form}".strip(), label.number, form)


def group_natural(paths: list[str], zip_of: Callable[[str], str]) -> dict[Place, list[str]]:
    """The files of every sample. `zip_of` gives the name of the published zip that a path came in."""
    paths = [p for p in paths if not any(is_junk(x) for x in p.split("/"))]
    by_zip: dict[str, list[str]] = {}
    known: dict[Place, list[str]] = {}
    for path in paths:
        if place := of_one_compound(path, zip_of(path)):
            known.setdefault(place, []).append(path)
            continue
        by_zip.setdefault(zip_of(path), []).append(path)
    found = {place: files for place, files in known.items() if roots_of(files)}
    rest = []
    for name, inside in by_zip.items():
        roots = roots_of(inside)
        stem = name.rsplit(".", 1)[0]
        if len(by_zip) > 1 and 0 < len(roots) <= MOST_IN_ZIP and all(says_nothing(r.removeprefix(f"{stem}/")) for r in roots):
            found[Place(stem)] = inside
        else:
            rest += inside
    cleaned: dict[str, list[str]] = {}
    for path in rest:
        *folders, name = path.split("/")
        whole = name if name.lower() in {"fid", "ser", "acqus"} or "/pdata/" in path else clean(name)
        cleaned.setdefault("/".join([*map(clean, folders), whole]), []).append(path)
    for place, files in group(list(cleaned)).items():
        if place.key == ".":  # experiments without any folder around them
            place = Place(zip_of(cleaned[files[0]][0]).rsplit(".", 1)[0])
        same = next((p for p in found if p.key.lower() == place.key.lower()), place)
        found[same] = found.get(same, []) + [path for f in files for path in cleaned[f]]
    return found
