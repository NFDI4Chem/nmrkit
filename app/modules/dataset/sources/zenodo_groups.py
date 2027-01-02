"""Which folders of a Zenodo record belong to one sample, told from the folder names alone.

Every record is organised differently, but nearly all follow one idea: somewhere above an experiment there is a
folder named after the compound, and the folders below it say what was measured. So the words of technique are
taken off, from the experiment upwards, and the first folder with anything left names the sample.
"""

from __future__ import annotations

import contextlib
import dataclasses
import re
from pathlib import PurePosixPath

from app.modules.dataset.common import JCAMP_EXT, STRUCTURE_EXT, is_junk

EXPERIMENT_FILES = {"acqus", "procpar"}
NUCLEUS = r"(?:1h|2h|7li|11b|13c|14n|15n|17o|19f|27al|29si|31p|77se|119sn|125te|195pt)"
TECHNIQUE = re.compile(
    rf"^(?:{NUCLEUS}|{NUCLEUS}?[-_]?{NUCLEUS}?[-_]?(?:nmrs?|dec|cpd|decoupled|apt|dept|deptq|udeft|zg|zgpg\d*|zgig|"
    r"dq|cosy|cosygp|gcosy|dqfcosy|dqcosy|hsqc|ghsqc|ghsqcad|hsqcad|hsqcedetgpsp\d*|hsqcme|ehsqc|hmqc|hmbc|ghmbc|ghmbcad|noe|noesy|1dnoesy|roesy|"
    r"tocsy|ztocsy|h2bc|inadequate|hetcor|jres|dosy|std)|(?:dept|apt)[-_]?(?:45|90|135|q)|[hcfpbn]nmrs?|nmrs?|"
    r"proton|carbon|fluorine|phosphorus|boron|silicon|1d|2d|3d|raw|data|datas|dataset|fids?|spectr(?:um|a)|file|files|exp|experiments?|"
    r"processed|unprocessed|primary|original|characteri[sz]ations?|analytical|analysis|bruker|varian|jeol|agilent|topspin|mestrenova|"
    r"and|of|for|the|in|with|at|zenodo|new|copy|ft|pure|crude|clean|pfg|edited|coupled|gated|rt|lt|vt|noe[-_]?diff|"
    r"\d{3}k|\d{2,4}\s?mhz|mhz|supplementary|supporting|information|si|submission|upload|repository|compounds?|products?)$", re.I)
SOLVENT = re.compile(r"^(?:cdcl3|cd2cl2|dmso|dmso[-_]?d6|d6|d3|d4|d5|d8|meod|meod4|cd3od|methanol|acetone|acetone[-_]?d6|d2o|h2o|c6d6|cd3cn|mecn|"
                     r"thf|thf[-_]?d8|toluene|tol|pyridine|pyr|c5d5n|dmf)$", re.I)
SINGLE = re.compile(r"^(?:h|c|f|p|b|si)$", re.I)  # '10g-C' is a 13C spectrum; only the last word is read like this
NUMBERED = re.compile(r"^(?:compounds?|cmpd|cpd|complex|product|substrate)?[\s_\-.]*\(?(?:\([\w,+\-±']+\)[\s_-]*)?"
                      r"[a-z]{0,2}[-_]?\d{1,3}[a-z]{0,4}['′´’]*\)?$", re.I)
ISOMER = re.compile(r"major|minor|isomer|diast|enantio|racem|cis|trans|endo|exo|anti|\bsyn", re.I)
CRUDE = re.compile(r"crude|reaction mixture|mixture|kinetic|titration|time[\s_-]*course|yield|screening|control", re.I)
SPLIT = re.compile(r"[\s_,;&+:]+|(?<=\D)\.(?=\D)|\.\s|-(?=(?:1h|13c|19f|31p|11b|29si|15n|h|c|f|p|cosy|hsqc|hmbc|hmqc|noesy|roesy|tocsy|dept\w*|apt|nmr|raw|dosy)\b)", re.I)
LETTERED = re.compile(r"\d[dh]")  # compounds 1d and 1h, unlike the experiments 1D and 1H
RANGE = re.compile(r"\d+[a-z]*'?(?:\s?[-–_]\s?|\s|\s?to\s?)\d*[a-z]{1,2}\d?'?")  # a folder '3a-p' holds several compounds
NAMED = re.compile(r"^(?:compound\s*)?\d{1,3}[a-z]{0,2}'*\s*(?:-\s|–\s|\s[^\d\s(])|\S.*[a-z]{3}.*\(\w{1,5}\)$", re.I)  # '3a - 4-phenyl-1,3-dioxolan-2-one'
LOOKALIKE = str.maketrans("АВСЕНКМОРТХасеорху", "ABCEHKMOPTXaceopxy")  # Cyrillic, typed by accident
RUN = re.compile(r"[-_]\d+-\d+$")  # Delta adds '-1-1' to the name of every export
NOT_NMR = re.compile(r"(?:^|[^a-z])(?:ir|ftir|ms|hrms|msms|lcms|gcms|esi|maldi|mass|uv|uvvis|raman|epr|cd(?!\d)|xrd|hplc|gpc|infrared)(?:[^a-z]|$)", re.I)


@dataclasses.dataclass
class Group:
    label: str  # what the record calls the sample
    folder: str  # the folder that carries the label; empty if the whole archive is one sample
    experiments: list[str] = dataclasses.field(default_factory=list)  # folders, or single files
    files: list[str] = dataclasses.field(default_factory=list)  # structure files that belong to it
    title: str = ""  # the folder's name as written, or the label


def readable(name: str) -> str:
    """File names in archives that were written in UTF-8 without saying so, and in Latin letters what only looks so."""
    with contextlib.suppress(UnicodeError):
        name = name.encode("cp437").decode("utf-8")
    return name.translate(LOOKALIKE)


def without_technique(name: str, last: bool = False) -> str:
    """'10a_Carbon' gives '10a', '13C NMR' gives nothing."""
    if LETTERED.fullmatch(name) and not last:
        return name
    name = re.sub(r"\((?=[^()]*(?:cdcl3|dmso|meod|acetone|d2o|c6d6|cd3od|cd2cl2|cd3cn)[^()]*\))[^()]*\)", " ", name, flags=re.I)
    words = [w for w in SPLIT.split(name) if w and w.strip("-–.()[]{}")]
    kept = [w for w in words if not TECHNIQUE.match(w.strip("-–.()[]{}")) and not SOLVENT.match(w.strip("-–.()[]{}"))]
    while kept and len(kept) > 1 and SINGLE.match(kept[-1].strip("-.()")):
        kept.pop()
    if last and len(kept) == 1 and SINGLE.match(kept[0].strip("-.()")):
        kept = []
    return " ".join(kept).strip(" -_.")


def lettered(names: list[str]) -> set[str]:
    """Folders called 11b, 13c or 19f that stand beside 11a, 13b or 19e, so they are compounds and not isotopes."""
    children: dict[str, set[str]] = {}
    for name in names:
        parts = name.split("/")
        for n in range(1, len(parts)):
            children.setdefault("/".join(parts[:n - 1]), set()).add(parts[n - 1])
    found = set()
    for parent, inside in children.items():
        series: dict[str, set[str]] = {}
        for child in inside:
            if m := re.fullmatch(r"(?:compound|cmpd|cpd)?[\s_-]*(\d+)([a-z])", child, re.I if "omp" in child else 0):
                series.setdefault(m[1], set()).add(child)
        found |= {f"{parent}/{child}".lstrip("/") for same in series.values() if len(same) > 1 for child in same
                  if re.search(rf"(?<!\d){NUCLEUS}$", child) and not re.search(r"(?<!\d)\dh$", child)}
    return found


def label_of(path: str, single_file: bool, compounds: set[str] = frozenset()) -> tuple[str, str]:
    """The sample's label, and the folder that carries it, for an experiment folder or a file with one spectrum.

    `compounds` are folders known to be named after a compound although they read like an isotope.
    """
    for folder in PurePosixPath(path).parents:
        if folder.as_posix() in compounds:
            return re.sub(r"^(?:compound|cmpd|cpd)?[\s_-]*", "", folder.name, flags=re.I), folder.as_posix()
    parts = [p for p in path.split("/") if p not in {"", "."}]
    names = list(parts)
    if single_file:
        names[-1] = RUN.sub("", PurePosixPath(names[-1]).stem)
    elif names[-1].lower().endswith(".fid"):
        names[-1] = names[-1][:-4]
        if re.search(r"_\d\d$", names[-1]):
            names[-1] = names[-1][:-3]  # VnmrJ numbers repeated experiments: PROTON_01.fid
    at = len(names) - 1
    if not single_file and re.fullmatch(r"\d+[a-z]?", names[at]):
        at -= 1  # experiment number
    found = -1
    text = ""
    while at >= 0:
        text = without_technique(names[at], last=at == len(names) - 1)
        if text:
            found = at
            break
        at -= 1
    if found < 0:
        return "", ""
    for above in range(found):
        upper = without_technique(names[above])
        if RANGE.fullmatch(names[above]):
            continue
        numbered = NUMBERED.match(upper) and re.search(r"\d", upper)
        named = upper and NAMED.match(names[above]) and names[above].startswith(upper.split()[0])
        if numbered or named:
            if not ISOMER.search(names[found]):
                return upper, "/".join(parts[:above + 1])
            text = text if text.lower().startswith(upper.lower()) else f"{upper} {text}"
            break
    whole_file = single_file and found == len(names) - 1
    folder = "/".join(parts[:found] if whole_file else parts[:found + 1])
    return text, folder


def experiments_in(names: list[str]) -> tuple[list[str], list[str]]:
    """Experiment folders, and files that hold one spectrum each, or an archive with more."""
    folders, files = [], []
    signals = {PurePosixPath(n).parent.as_posix() for n in names if PurePosixPath(n).name.lower() in {"fid", "ser"}}
    signals |= {PurePosixPath(n).parents[2].as_posix() for n in names if PurePosixPath(n).name in {"1r", "2rr"} and len(PurePosixPath(n).parents) > 2}
    for name in names:
        path = PurePosixPath(name)
        if any(is_junk(p) for p in path.parts):
            continue
        if path.name in EXPERIMENT_FILES:
            if path.parent.as_posix() in signals:
                folders.append(path.parent.as_posix())
        elif path.suffix.lower() == ".jdf" or path.suffix.lower() in JCAMP_EXT and not NOT_NMR.search(name):
            files.append(name)
    inside = tuple(f + "/" for f in folders)
    return sorted(set(folders)), [f for f in files if not f.startswith(inside)]


def group(names: list[str], options: dict, fallback: str) -> dict[str, Group]:
    """Samples of one archive. `options` come from zenodo.json; `fallback` names a sample whose folders do not."""
    exclude = re.compile(options["exclude"], re.I) if options.get("exclude") else None
    include = re.compile(options["include"], re.I) if options.get("include") else None
    pattern = re.compile(options["sample"]) if options.get("sample") else None
    folders, files = experiments_in(names)
    groups: dict[str, Group] = {}
    compounds = lettered(names)
    for path, single in [*((f, False) for f in folders), *((f, True) for f in files)]:
        shown = f"{fallback}/{path}"
        if exclude and exclude.search(shown) or include and not include.search(shown):
            continue
        if not options.get("keep_mixtures") and CRUDE.search(path):
            continue
        if pattern:
            m = pattern.search(shown)
            if not m:
                continue
            at = next(n for n, g in enumerate(m.groups(), 1) if g)
            label = m[at]
            folder = "" if single else shown[:m.end(at)].partition("/")[2]
        else:
            label, folder = label_of(path, single, compounds)
        if options.get("whole") or options.get("per_archive"):
            label, folder = options.get("whole") or fallback, ""
        label = label or fallback
        key = label if options.get("merge", True) else f"{folder}#{label}"
        g = groups.setdefault(key, Group(label, folder, title=folder.rsplit("/", 1)[-1] or label))
        g.experiments.append(path)
    by_label = {g.label.lower(): g for g in groups.values()}
    for name in names:
        path = PurePosixPath(name)
        if path.suffix.lower() not in STRUCTURE_EXT or any(is_junk(p) for p in path.parts):
            continue
        owner = next((g for g in groups.values() if g.folder and name.startswith(g.folder + "/")), None)
        owner = owner or by_label.get(without_technique(path.stem).lower()) or (next(iter(groups.values())) if len(groups) == 1 else None)
        if owner and path.suffix.lower() not in {".xyz", ".cif"}:
            owner.files.append(name)
    return groups
