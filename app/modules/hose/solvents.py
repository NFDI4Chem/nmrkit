"""One name for each solvent. The sources write CDCl3 in more than ten ways."""

from __future__ import annotations

import re

from app.modules.quickcheck.peaks import SOLVENTS

MORE = {"CDCl3": "chcl3", "DMSO-d6": r"\(cd3\)2so|c2d6so", "CD3OD": r"^meoh$", "D2O": "deuterium oxide", "acetone-d6": r"aceton\b|\(cd3\)2co"}
NOTHING = {"", "none", "unknown", "unreported"}
PATTERNS = {name: re.compile("|".join(filter(None, (pattern, MORE.get(name)))), re.I) for name, pattern, _ in SOLVENTS}


def standard(solvent: str) -> str:
    """The usual name. Mixtures and rare solvents stay as they are written; empty if there is none."""
    solvent = (solvent or "").strip()
    if solvent.lower() in NOTHING or solvent.isdigit():
        return ""
    names = {name for name, pattern in PATTERNS.items() if pattern.search(solvent)}
    mixed = "+" in solvent and names != {"D2O"}
    return names.pop() if len(names) == 1 and not mixed else solvent
