"""Decide which source folders belong to one sample, by rule, so that it can be repeated.

Rules, applied in this order (exceptions live in the config file, nothing is decided by hand):

1. A folder directly in the collection, or directly in a listed wrapper folder, is one unit,
   together with everything nested in it.
2. Units that share a raw signal (fid/ser) or a MestReNova file, byte for byte, are one sample.
3. A unit whose spectra are only exports titled after a spectrometer run joins the sample
   measured in that run.
4. The main folder names the sample. Preferred: a valid CAS number in the folder name, then one
   that the titles confirm, then no wrapper, then the shortest and alphabetically first path.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import re
import shutil
import tempfile
from pathlib import Path

from app.modules.dataset import registry
from app.modules.dataset.common import CAS_RE, RUN_PATTERN, UsageError, files_of, read_text, sha256, title_lines, valid_cas

COLUMNS = ["sample", "main", "source_folder", "joined_by", "compound_name", "cas", "raw_signals", "files"]
DEFAULTS = {"wrappers": [], "reference": [], "status_words": [], "name_prefixes": [], "run_pattern": RUN_PATTERN}


def load_config(path: Path) -> dict:
    config = json.loads(path.read_text(encoding="utf-8"))
    missing = {"source", "origin"} - set(config)
    unknown = set(config) - set(DEFAULTS) - {"source", "origin"}
    if missing or unknown:
        raise UsageError(f"config: missing {sorted(missing)}, unknown {sorted(unknown)}")
    return {**DEFAULTS, **config}


def cas_numbers(text: str) -> list[str]:
    return ["-".join(m.groups()) for m in CAS_RE.finditer(text) if valid_cas(m)]


def most_common(counter: collections.Counter) -> str:
    return min(counter, key=lambda k: (-counter[k], k)) if counter else ""


class Unit:
    """One source folder and everything that can tie it to a sample."""

    def __init__(self, root: Path, path: Path, config: dict) -> None:
        self.config = config
        self.rel = path.relative_to(root).as_posix()
        self.wrapped = path.parent != root
        self.files = files_of(path)
        self.raw = {sha256(p) for p in self.files if p.name in ("fid", "ser") and p.stat().st_size}
        self.mnova = {sha256(p) for p in self.files if p.suffix.lower() == ".mnova" and p.stat().st_size}
        titles = [read_text(p) for p in self.files if p.name in ("title", "orig")]
        self.title_cas = collections.Counter(c for t in titles for c in cas_numbers(t))
        self.file_cas = collections.Counter(c for p in self.files for c in cas_numbers(p.stem))
        self.title_runs = {m[0] for t in titles for m in re.finditer(config["run_pattern"], t)}
        self.runs = set()
        for p in self.files:
            if p.name == "acqus":
                m = re.search(r"^\$\$ .*[/\\]([^/\\]+)[/\\]\d+[/\\]acqus", read_text(p), re.M)
                if m:
                    self.runs.add(m[1])
        self.codes = collections.Counter(name for t in titles for name in title_lines(t))
        self.stems = collections.Counter(self.clean(p.stem) for p in self.files if cas_numbers(p.stem))
        self.name = self.clean(path.name)
        self.name_cas = cas_numbers(path.name)

    def clean(self, name: str) -> str:
        for prefix in self.config["name_prefixes"]:
            if name.startswith(prefix):
                name = name[len(prefix):]
        name = re.sub(self.config["run_pattern"], "", CAS_RE.sub("", name))
        for word in self.config["status_words"]:
            name = name.replace(word, "")
        return name.strip("_ ")


def group_units(units: list[Unit]) -> list[list[Unit]]:
    parent = list(range(len(units)))

    def find(i: int) -> int:
        while parent[i] != i:
            i = parent[i]
        return i

    def join(i: int, j: int) -> None:
        i, j = find(i), find(j)
        parent[max(i, j)] = min(i, j)

    for attribute in ("raw", "mnova"):
        first: dict[str, int] = {}
        for i, unit in enumerate(units):
            for digest in sorted(getattr(unit, attribute)):
                join(first.setdefault(digest, i), i)
    by_run = {r: i for i, u in reversed(list(enumerate(units))) if u.raw for r in sorted(u.runs)}
    for i, unit in enumerate(units):
        hits = {by_run[r] for r in unit.title_runs if r in by_run}
        if not unit.raw and not unit.mnova and len(hits) == 1:
            join(hits.pop(), i)

    samples = collections.defaultdict(list)
    for i, unit in enumerate(units):
        samples[find(i)].append(unit)
    return list(samples.values())


def sample_rows(units: list[Unit]) -> list[dict]:
    def total(attribute: str) -> collections.Counter:
        return sum((getattr(u, attribute) for u in units), collections.Counter())

    titles = total("title_cas")
    main = min(units, key=lambda u: (not u.name_cas, not set(u.name_cas) & set(titles), not u.raw and not u.mnova,
                                     not u.name, u.wrapped, len(u.rel), u.rel))
    cas = main.name_cas[0] if main.name_cas else most_common(total("file_cas")) or most_common(titles)
    name = main.name or most_common(total("stems")) or most_common(total("codes"))
    rows = []
    for unit in units:
        others = [v for v in units if v is not unit]
        if not others:
            why = ""
        elif any(unit.raw & v.raw for v in others):
            why = "same raw signal"
        elif any(unit.mnova & v.mnova for v in others):
            why = "same MestReNova file"
        else:
            why = "same run"
        rows.append(dict(zip(COLUMNS, [main.rel, "yes" if unit is main else "", unit.rel, why, name, cas,
                                       str(len(unit.raw)), str(len(unit.files))])))
    return rows


def plan(a, rules) -> int:
    root, config = Path(a.data), load_config(a.config)
    skip = set(config["wrappers"]) | set(config["reference"])
    units = []
    for parent in [root] + [root / w for w in config["wrappers"]]:
        if not parent.is_dir():
            raise UsageError(f"not a folder: {parent}")
        units += [Unit(root, d, config) for d in sorted(parent.iterdir())
                  if d.is_dir() and d.relative_to(root).as_posix() not in skip]
    samples = group_units(units)
    rows = [row for sample in samples for row in sample_rows(sample)]
    rows.sort(key=lambda r: (r["sample"].lower(), r["sample"], not r["main"], r["source_folder"]))
    registry.write_csv(a.out, rows, COLUMNS)
    print(f"{len(units)} folders, {len(samples)} samples, {sum(len(s) > 1 for s in samples)} of them from several folders")
    return 0


def link_or_copy(src: str, dst: str) -> None:
    try:
        os.link(src, dst)
    except OSError:  # another disk, or a file system without hard links
        shutil.copyfile(src, dst)


def register(a, rules) -> int:
    data, config, code = Path(a.data), load_config(a.config), 0
    samples: dict[str, list[dict]] = {}
    for row in registry.read_csv(a.plan):
        samples.setdefault(row["sample"], []).append(row)
    if not samples:
        raise UsageError(f"no samples in {a.plan}")
    Path(a.root).mkdir(parents=True, exist_ok=True)
    for main, rows in samples.items():
        with tempfile.TemporaryDirectory(prefix=".stage-", dir=Path(a.root).resolve().parent) as tmp:
            stage = Path(tmp) / Path(main).name
            for row in rows:
                # one folder: its content; several: each under its own source path
                target = stage if len(rows) == 1 else stage / row["source_folder"]
                shutil.copytree(data / row["source_folder"], target, copy_function=link_or_copy, dirs_exist_ok=True)
            code = max(code, registry.add(argparse.Namespace(
                folders=[str(stage)], root=a.root, source=config["source"], source_path=f"{config['origin']}/{main}",
                name=rows[0]["compound_name"], cas=rows[0]["cas"], licence=a.licence, clues=None, no_copy=False), rules))
    return code
