"""Rebuild Varian/Agilent experiments (fid and procpar) from the allow-list."""

from __future__ import annotations

import re
import shutil
from pathlib import Path

from app.modules.dataset.common import NUMBER, TEXT_VALUE, read_text, solvent

NUMBERS = re.compile(rf"^\s*(?:{NUMBER}\s*)+$")
HEADER = re.compile(rf"^\w+(?: {NUMBER}){{8,}}$")
FILES = {"fid", "procpar"}


def parse_procpar(text: str) -> list[tuple[str, str, list[str]]]:
    """(name, header line, values) of every parameter; text values are without their quotes."""
    lines = text.split("\n")
    out, i = [], 0
    while i + 1 < len(lines) and lines[i].strip():
        header = lines[i].strip()
        fields = header.split()
        count, _, rest = lines[i + 1].strip().partition(" ")
        if len(fields) < 3 or not count.isdigit():
            raise ValueError("not a procpar file")
        i += 2
        if fields[2] == "2":
            values = []
            for n in range(int(count)):
                if n:
                    rest, i = lines[i], i + 1
                while rest.count('"') % 2 and i < len(lines):  # a text value that runs over several lines
                    rest, i = rest + "\n" + lines[i], i + 1
                values.append(rest.strip()[1:-1])
        else:
            values = rest.split()
        i += 1  # the line with the permitted values
        out.append((fields[0], header, values))
    return out


def clean_procpar(text: str, rules: dict, notes: list[str]) -> str:
    lines = []
    for name, header, values in parse_procpar(text):
        if not HEADER.match(header):
            continue
        is_text = header.split()[2] == "2"
        if name == "solvent" and is_text:
            values = [solvent(v, rules, notes) or "" for v in values]
        if is_text and (name in rules["_varian"]["text"]) and all(TEXT_VALUE.match(v) and "\n" not in v for v in values):
            lines += [header, f"{len(values)} " + "\n".join(f'"{v}"' for v in values or [""]), "0 "]
        elif not is_text and name in rules["_varian"]["number"] and NUMBERS.match(" ".join(values)):
            lines += [header, f"{len(values)} " + " ".join(values) + " ", "0 "]
    return "\n".join(lines) + "\n"


def values_of(text: str) -> dict[str, str]:
    return {name: values[0] for name, _, values in parse_procpar(text) if values}


def build_varian(src: Path, dst: Path, rules: dict, notes: list[str]) -> bool:
    """Write a clean copy of one experiment; False if it holds no raw signal."""
    if not (src / "fid").is_file() or not (src / "fid").stat().st_size:
        return False
    text = clean_procpar(read_text(src / "procpar"), rules, notes)
    dst.mkdir(parents=True)
    shutil.copyfile(src / "fid", dst / "fid")
    (dst / "procpar").write_text(text, encoding="utf-8")
    return True


def nucleus(value: str) -> str:
    """'C13' as '13C'."""
    m = re.fullmatch(r"([A-Za-z]{1,2})(\d{1,3})", value)
    return m[2] + m[1].capitalize() if m else ""


def facts(text: str) -> dict[str, str]:
    """Nuclei, pulse program, solvent and 1H frequency for the public index."""
    values = values_of(text)
    program = values.get("seqfil", "")
    nuclei = nucleus(values.get("tn", ""))
    if float(values.get("ni") or 0) > 1:
        source = values.get("refsource1", "")
        other = source.startswith("d") if source else re.search("hsqc|hmqc|hmbc|hetcor", program, re.I)
        nuclei += "-" + (nucleus(values.get("dn", "")) if other else nuclei)
    mhz = values.get("h1freq") or (values.get("sfrq", "") if nuclei.startswith("1H") else "")
    return {"nuclei": nuclei, "program": program, "solvent": values.get("solvent", ""), "mhz": str(round(float(mhz))) if mhz else ""}
