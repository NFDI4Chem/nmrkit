"""Rebuild Bruker experiments from the allow-list."""

from __future__ import annotations

import re
import shutil
from pathlib import Path

from app.modules.dataset.common import NUMERIC_VALUE, allowed_value, read_text


def parse_parameters(text: str) -> list[tuple[str, str]]:
    """('$KEY' or 'KEY', value) pairs; '$$' comment lines are ignored."""
    out: list[list[str]] = []
    for line in text.splitlines():
        if line.startswith("$$"):
            continue
        m = re.match(r"##([^=]*)=(.*)", line)
        if m:
            out.append([m.group(1).strip(), m.group(2).strip()])
        elif out and line.strip():
            out[-1][1] += "\n" + line.rstrip()
    return [(k, v) for k, v in out]


def clean_parameters(text: str, rules: dict, notes: list[str]) -> str:
    version = re.search(r"^##TITLE=.*?(TopSpin|XWIN-NMR)[ \w.]*$", text, re.M)
    program = re.search(r"(TopSpin|XWIN-NMR)\s+[\d.]+(?: *(?:pl|\.) *\d+)?", version.group(0)) if version else None
    lines = [
        "##TITLE= Parameter file" + (f", {program.group(0)}" if program else ""),
        "##JCAMPDX= 5.0", "##DATATYPE= Parameter Values", "##ORIGIN= Bruker BioSpin GmbH", "##OWNER= anonymised",
    ]
    for key, value in parse_parameters(text):
        if key.startswith("$"):
            kept = allowed_value(key[1:], value, rules, notes)
            if kept is not None:
                lines.append(f"##{key}= {kept}")
    return "\n".join(lines + ["##END="]) + "\n"


def parameter(text: str, key: str) -> str:
    return next((v.strip("<> ") for k, v in parse_parameters(text) if k == "$" + key), "")


def is_tuning_curve(proc: Path, rules: dict) -> bool:
    """Whether a pdata folder holds a probe tuning curve instead of a spectrum."""
    procs = proc / "procs"
    return procs.is_file() and parameter(read_text(procs), "SPECTYP") in rules["skip_processed_types"]


def is_text(path: Path) -> bool:
    """Some programs store a spectrum as XML under Bruker's names. It carries the title, so it cannot be copied."""
    with open(path, "rb") as f:
        start = f.read(64)
    return len(start) == 64 and all(b in b"\t\r\n" or 32 <= b < 127 for b in start.removeprefix(b"\xef\xbb\xbf"))


def build_bruker(src: Path, dst: Path, rules: dict, notes: list[str], excluded=lambda path: False) -> bool:
    """Write a clean copy of one experiment; False if it holds no spectrum."""
    data = set(rules["bruker_data_files"])
    params = set(rules["bruker_parameter_files"])
    plan: list[tuple[Path, Path]] = []
    folders = [(src, dst)]
    if (src / "pdata").is_dir():
        for proc in sorted((p for p in (src / "pdata").iterdir() if p.name.isdigit()), key=lambda p: int(p.name)):
            if is_tuning_curve(proc, rules):
                continue
            folders.append((proc, dst / "pdata" / proc.name))
    has_data = False
    for a, b in folders:
        for f in sorted(a.iterdir()):
            if not f.is_file() or excluded(f):
                continue
            if f.name in data:
                if f.stat().st_size and is_text(f):
                    notes.append(f"data file holds text instead of a signal, left out ({f.name})")
                elif f.stat().st_size:
                    has_data = True
                    plan.append((f, b / f.name))
                else:
                    notes.append(f"empty data file left out ({f.name})")
            elif f.name in params or f.name in rules["bruker_number_lists"]:
                plan.append((f, b / f.name))
    if not has_data:
        return False
    for a, b in plan:
        b.parent.mkdir(parents=True, exist_ok=True)
        if a.name in data:
            shutil.copyfile(a, b)
        elif a.name in params:
            b.write_text(clean_parameters(read_text(a), rules, notes), encoding="utf-8")
        else:
            text = read_text(a)
            if NUMERIC_VALUE.match(re.sub(r"(?<=\d)[mun]?s?$", "", text, flags=re.M).strip()):
                b.write_text(text, encoding="utf-8")
            else:
                notes.append(f"{a.name} is not purely numeric, left out")
    return True
