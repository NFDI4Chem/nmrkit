"""Whether the peaks of a 2D spectrum lie where the 1D spectra of the same sample say."""

from __future__ import annotations

import numpy as np

SLACK = {"1H": 0.03, "13C": 0.4}
MOVES = {"1H": np.arange(-1.5, 1.5001, 0.01), "13C": np.arange(-12, 12.01, 0.1)}
WORTH_TELLING = {"1H": 0.05, "13C": 0.8}
MIN_PEAKS = 5
Range = tuple[float, float]


def displacement(peaks, ranges: list[Range], nucleus: str) -> float | None:
    """How far an axis must be moved for its peaks to meet the 1D spectrum. None if it fits, or if nothing fits well."""
    peaks = np.unique(np.round(np.asarray(peaks, float), 3 if nucleus == "1H" else 1))
    if len(peaks) < MIN_PEAKS or len(ranges) < 3:
        return None
    moves = MOVES[nucleus]
    low = np.array([r[0] for r in ranges]) - SLACK[nucleus]
    high = np.array([r[1] for r in ranges]) + SLACK[nucleus]
    moved = (peaks[None, :] + moves[:, None])[:, :, None]
    hits = ((moved >= low) & (moved <= high)).any(axis=2).mean(axis=1)
    still = hits[np.abs(moves) <= WORTH_TELLING[nucleus] / 2].max()
    best = np.nonzero(hits >= hits.max() - 1e-9)[0]
    move = float(moves[best[np.abs(moves[best]).argmin()]])
    clear = hits.max() > 0.7 and hits.max() - still > 0.3 and hits.max() - np.median(hits) > 0.3
    return round(move, 2) if clear and abs(move) > WORTH_TELLING[nucleus] else None


def diagonal(zones: list[tuple[float, float]]) -> float | None:
    """Where the diagonal of a 1H,1H spectrum lies if it is not in the middle, in ppm."""
    apart = np.array([y - x for x, y in zones])
    count, edges = np.histogram(apart, np.arange(-6.025, 6.05, 0.05))
    top = int(count.argmax())
    where = float(edges[top] + edges[top + 1]) / 2
    if count[top] >= 4 and count[top] > 2 * (np.abs(apart) < 0.05).sum() and abs(where) > 0.1:
        return round(where, 2)
    return None


def spectra_of(nmrium: dict) -> list[dict]:
    return ((nmrium.get("nmriumState") or nmrium).get("data") or {}).get("spectra") or []


def one_d_ranges(spectra: list[dict]) -> dict[str, list[Range]]:
    ranges: dict[str, list[Range]] = {"1H": [], "13C": []}
    for s in spectra:
        nucleus = (s.get("info") or {}).get("nucleus")
        if (s.get("info") or {}).get("dimension") != 1 or nucleus not in ranges:
            continue
        for r in (s.get("ranges") or {}).get("values") or []:
            if nucleus == "1H":
                ranges["1H"].append((r["from"], r["to"]))
            else:
                ranges["13C"] += [(g["delta"], g["delta"]) for g in r.get("signals") or [] if g.get("delta") is not None]
    return ranges


def first(value) -> str:
    return str((value[0] if isinstance(value, list) and value else value) or "")


def picked_facts(nmrium: dict) -> list[dict]:
    """What the stored peaks of a bag say about each spectrum."""
    spectra = spectra_of(nmrium)
    ranges = one_d_ranges(spectra)
    out = []
    for s in spectra:
        info = s.get("info") or {}
        found = [r for r in (s.get("ranges") or {}).get("values") or []]
        zones = [(g["x"]["delta"], g["y"]["delta"]) for z in (s.get("zones") or {}).get("values") or []
                 for g in z.get("signals") or [] if (g.get("x") or {}).get("delta") is not None and (g.get("y") or {}).get("delta") is not None]
        fact = {"name": str(info.get("name") or "").rstrip("/").split("/")[-1], "nucleus": info.get("nucleus"),
                "type": info.get("experiment") or "",
                "program": first(info.get("pulseSequence")), "zones": len(zones),
                "signals": sum(len(r.get("signals") or []) for r in found)}
        if info.get("dimension") == 1 and info.get("nucleus") == "1H" and found:
            fact["integral"] = round(sum(r.get("integration") or 0 for r in found), 1)
        nuclei = info.get("nucleus")
        if info.get("dimension") == 2 and isinstance(nuclei, list) and len(zones) >= 4:
            for axis, nucleus, coordinates in (("F2", nuclei[0], [z[0] for z in zones]), ("F1", nuclei[1], [z[1] for z in zones])):
                move = displacement(coordinates, ranges[nucleus], nucleus) if nucleus in ranges else None
                if move is not None:
                    fact[axis] = move
            if nuclei == ["1H", "1H"] and (off := diagonal(zones)) is not None:
                fact["diagonal"] = off
        out.append(fact)
    return out
