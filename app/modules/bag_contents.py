"""What a bag says about its sample, in short, so that the history can tell how a new bag differs from the old one."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable

FACTS = {"name": "name", "formula": "molecularFormula", "smiles": "smiles", "inchi": "inChI", "inchikey": "inChIKey"}


def _shift(signal: dict) -> str:
    axes = [signal] if "delta" in signal else [signal["x"], signal["y"]]
    return " / ".join(f"{axis['delta']:.3f}" for axis in axes)


def contents_of(names: Iterable[str], read: Callable[[str], bytes]) -> dict:
    """The compounds, and the peaks stored for each spectrum, of a bag with these files."""
    found = {}
    for name in names:
        if name.endswith("/nmrxiv-meta/bio-schema.json"):
            molecules = json.loads(read(name)).get("about", {}).get("hasBioChemEntityPart", [])
            for number, molecule in enumerate(molecules, 1):
                found |= {f"compound {number} {fact}": str(molecule[key]) for fact, key in FACTS.items() if molecule.get(key)}
        elif "/nmrxiv-meta/" in name and name.endswith(".nmrium"):
            for spectrum in json.loads(read(name))["nmriumState"]["data"]["spectra"]:
                stored = (spectrum.get("ranges") or spectrum.get("zones") or {}).get("values") or []
                found[f"peaks of {spectrum['info'].get('name', '')}"] = {
                    "shifts": sorted(_shift(signal) for value in stored for signal in value.get("signals", [])),
                    "integrals": round(sum(value.get("integration") or 0 for value in stored), 2)}
    return found


def differences(old: dict, new: dict) -> dict[str, list]:
    """[old, new] for each thing that differs. Of the peaks, the number, the sum of the integrals and those only one side has."""
    def told(side, other):
        if not isinstance(side, dict):
            return side
        there = set(other["shifts"]) if isinstance(other, dict) else set()
        return {"peaks": len(side["shifts"]), "integrals": side["integrals"], "only_here": [s for s in side["shifts"] if s not in there]}

    return {k: [told(old.get(k, ""), new.get(k, "")), told(new.get(k, ""), old.get(k, ""))]
            for k in dict.fromkeys([*old, *new]) if old.get(k, "") != new.get(k, "")}
