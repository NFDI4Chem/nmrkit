"""Rebuild JCAMP-DX files from the allow-list."""

from __future__ import annotations

import re

from app.modules.dataset.common import Blocked, NUMERIC_VALUE, TEXT_VALUE, allowed_value, label, solvent

TABLE_LINE = re.compile(r"^\s*[+-]?[\d.][0-9A-Za-z@%+\-.,;? \t]*$")
TABLE_FORM = re.compile(r"^\([A-Z0-9+.() ]+\)(?:, *(?:XYDATA|PROFILE|PEAKS))?$")


def clean_jcamp(text: str, rules: dict, notes: list[str]) -> list[str]:
    """One clean document for each spectrum in the file; peak tables, assignments and structures go."""
    fields: list[tuple[str, list[str]]] = []
    for line in text.splitlines():
        if line.startswith("##"):
            key, _, value = line[2:].partition("=")
            fields.append((key.strip(), [value]))
        elif fields:
            fields[-1][1].append(line)

    blocks: list[list[tuple[str, list[str]]]] = []
    stack: list[list[tuple[str, list[str]]]] = []
    for key, value in fields:
        if label(key) == "TITLE":
            stack.append([])
            blocks.append(stack[-1])
        elif label(key) == "END":
            if stack:
                stack.pop()
        elif stack:
            stack[-1].append((key, value))

    out = []
    for block in blocks:
        head = {label(k): v[0].split("$$")[0].strip() for k, v in block}
        if label(head.get("DATATYPE", "")) not in rules["_jtypes"]:
            continue
        lines = ["##TITLE= NMR spectrum", "##JCAMP-DX= " + (re.match(r"[\d.]*", head.get("JCAMPDX", "")).group(0) or "6.0"),
                 "##DATA TYPE= " + head["DATATYPE"], "##ORIGIN= anonymised", "##OWNER= anonymised"]
        if label(head.get("DATACLASS", "")) in {"XYDATA", "NTUPLES", "XYPOINTS"}:
            lines.insert(3, "##DATA CLASS= " + head["DATACLASS"])
        has_table = False
        for key, value in block:
            name = label(key)
            value = [v.split("$$")[0].rstrip() for v in value]
            value = [value[0].strip()] + [v for v in value[1:] if v.strip()]
            if name in rules["_jdata"]:
                if not TABLE_FORM.match(value[0]) or not all(TABLE_LINE.match(v) for v in value[1:]):
                    raise Blocked("JCAMP number table holds something other than numbers")
                has_table = True
                lines.append(f"##{key}= " + "\n".join(value))
                continue
            joined = "\n".join(value)
            if key.startswith("$"):
                kept = allowed_value(key[1:], joined, rules, notes)
            elif name in rules["_jnum"]:
                kept = joined if NUMERIC_VALUE.match(joined) else None
            elif name == label(".SOLVENT NAME"):
                kept = solvent(joined.strip("<> "), rules, notes)
            elif name in rules["_jtext"] and all(TEXT_VALUE.match(v) for v in value):
                kept = joined
            else:
                kept = None
            if kept is not None:
                lines.append(f"##{key}= {kept}")
        if has_table:
            out.append("\n".join(lines + ["##END="]) + "\n")
    return out
