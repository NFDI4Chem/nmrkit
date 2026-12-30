"""The numbers of one build as a page that opens in any browser."""

from __future__ import annotations

from html import escape

from app.modules.quickcheck.report import STYLE

WIDTH, HEIGHT, LEFT, BOTTOM, TOP = 760, 230, 64, 34, 14
OWN = """
.bar{fill:var(--measured)}.bar:hover{opacity:.8}.grid{stroke:var(--line)}.curve{stroke:var(--measured);stroke-width:2;fill:none;stroke-linejoin:round}
.dot{fill:var(--measured);stroke:var(--page);stroke-width:2}td.n,th.n{text-align:right}
"""


def nice(top: float) -> int:
    """The smallest round step that needs no more than five lines on the axis."""
    return next(n * 10 ** power for power in range(12) for n in (1, 2, 5) if top <= 5 * n * 10 ** power)


def frame(top: float, x_title: str) -> tuple[str, float]:
    step = nice(top)
    top = step * -(-top // step)
    lines = []
    for n in range(int(round(top / step)) + 1):
        y = HEIGHT - BOTTOM - n * step / top * (HEIGHT - BOTTOM - TOP)
        lines.append(f'<line class="grid" x1="{LEFT}" x2="{WIDTH}" y1="{y:.1f}" y2="{y:.1f}"/>'
                     f'<text x="{LEFT - 8}" y="{y + 4:.1f}" text-anchor="end">{n * step:,.0f}</text>')
    lines.append(f'<text x="{(LEFT + WIDTH) / 2}" y="{HEIGHT - 2}" text-anchor="middle">{escape(x_title)}</text>')
    return "".join(lines), top


def svg(body: str, label: str) -> str:
    return f'<svg viewBox="0 0 {WIDTH} {HEIGHT}" role="img" aria-label="{escape(label)}">{body}</svg>'


def columns(values: list[tuple[str, float]], x_title: str, unit: str, label: str) -> str:
    grid, top = frame(max(v for _, v in values) or 1, x_title)
    room = (WIDTH - LEFT) / len(values)
    parts = []
    for n, (name, value) in enumerate(values):
        tall = value / top * (HEIGHT - BOTTOM - TOP)
        wide, base = min(24, room - 2), HEIGHT - BOTTOM
        middle, round_ = LEFT + room * (n + 0.5), min(4, tall)
        left, right = middle - wide / 2, middle + wide / 2
        parts.append(f'<g><title>{escape(name)}: {value:,.0f} {unit}</title>'
                     f'<rect x="{middle - room / 2:.1f}" y="{TOP}" width="{room:.1f}" height="{base - TOP}" fill="transparent"/>'
                     f'<path class="bar" d="M{left:.1f} {base}V{base - tall + round_:.1f}q0 -{round_:.1f} {round_:.1f} -{round_:.1f}'
                     f'H{right - round_:.1f}q{round_:.1f} 0 {round_:.1f} {round_:.1f}V{base}z"/>'
                     f'<text x="{middle:.1f}" y="{base + 15}" text-anchor="middle">{escape(name)}</text></g>')
    return svg(grid + "".join(parts), label)


def curve(points: list, x_title: str, label: str) -> str:
    grid, top = frame(max(y for _, y in points) or 1, x_title)
    last = points[-1][0] or 1

    def at(x: float, y: float) -> tuple[float, float]:
        return round(LEFT + x / last * (WIDTH - LEFT - 10), 1), round(HEIGHT - BOTTOM - y / top * (HEIGHT - BOTTOM - TOP), 1)

    dots = "".join(f'<g><title>{x:,} compounds: {y:,} different surroundings</title><circle cx="{at(x, y)[0]}" cy="{at(x, y)[1]}" r="12" '
                   f'fill="transparent"/><circle class="dot" cx="{at(x, y)[0]}" cy="{at(x, y)[1]}" r="4"/></g>' for x, y in points)
    ends = f'<text x="{LEFT}" y="{HEIGHT - BOTTOM + 15}">0</text><text x="{WIDTH - 10}" y="{HEIGHT - BOTTOM + 15}" text-anchor="end">{last:,}</text>'
    line = " ".join(f"{a},{b}" for a, b in (at(*p) for p in points))
    return svg(f'{grid}<polyline class="curve" points="{line}"/>{dots}{ends}', label)


def grid(head: list[str], rows: list[list], text_columns: int) -> str:
    def cells(row: list, tag: str) -> str:
        return "".join(f'<{tag}{"" if n < text_columns else " class=n"}>{escape(str(v))}</{tag}>' for n, v in enumerate(row))
    return (f'<div class="wide"><table><thead><tr>{cells(head, "th")}</tr></thead><tbody>'
            + "".join(f"<tr>{cells(r, 'td')}</tr>" for r in rows) + "</tbody></table></div>")


def page(s: dict) -> str:
    alike, percent = s["compound_diversity"], "{:.0%}".format
    parts = [f"""<h1>Compounds, atom surroundings and shift lookup</h1>
<p class="soft">{s['registered']:,} registered compounds. {s['compounds_with_shifts']:,} of them have measured shifts on their atoms.</p>
<h2>Shifts in the lookup table</h2>
<p>One count per signal and spectrum. All are measured. "Automatic" means this program matched the peaks with the atoms, not a person.</p>"""]
    parts.append(grid(["Origin and nucleus", "Signals"], [[name, f"{n:,}"] for name, n in s["signals"].items()], 1))
    if s["matching_against_authors"]:
        parts.append("<h2>Automatic matches against the authors</h2>"
                     "<p>Signals where both the author and the program name a shift for the same atom of the same sample. "
                     "\"On one scale\" leaves out a constant difference between the author's referencing and the spectrum's.</p>")
        parts.append(grid(["Nucleus", "Compared", "Same shift", "On one scale", "Within (ppm)"],
                          [[n, f"{m['compared']:,}", percent(m["agree"]), percent(m["agree_on_one_scale"]), m["within"]] for n, m in s["matching_against_authors"].items()], 1))
    parts.append("<h2>Prediction from the lookup table</h2><p>Error in ppm. No value of the predicted compound, or of its stereoisomers, "
                 "is used.{} The last two columns are for the signals with at least four spheres in common with a known atom.</p>".format(
                     " The tested compounds and their papers are always the same ones, and none of them is in the judged tables." if s["test_group"] else ""))
    parts.append(grid(["Tested on", "Table", "Codes", "Nucleus", "Signals", "Predicted", "Mean error", "Median error", "4+ spheres", "Mean error then"],
                      [[r["tested_on"], r["table"], r["codes"], r["nucleus"], f"{r['signals']:,}", percent(r["predicted"]), r.get("mean_error", ""),
                        r.get("median_error", ""), percent(r["with_4_spheres"]) if "with_4_spheres" in r else "",
                        r.get("mean_error_with_4_spheres") or ""] for r in s["prediction"]], 4))
    parts.append("<p>Each prediction comes with a range. It is made to hold the true shift in 90% of cases:</p>")
    parts.append(grid(["Tested on", "Nucleus", "True shift inside", "Half of the ranges are below ± (ppm)"],
                      [[r["tested_on"], r["nucleus"], percent(r["inside"]), r["median_range"]] for r in s["ranges"]], 2))
    near = alike["nearest_similarity"]
    parts.append(f"""<h2>Diversity of the compounds</h2>
<p>{alike['groups']:,} groups of similar compounds, {alike['alone']:,} of them with one compound. {alike['scaffolds']:,} different ring
scaffolds, and {alike['without_ring']:,} compounds without a ring. Mean similarity of two compounds: {alike['mean_similarity']}.</p>
<h3>Similarity of each compound to its closest neighbour (number of compounds)</h3>""")
    bins = [f"{n / 10:.1f}–{(n + 1) / 10:.1f}" for n in range(10)]
    parts.append(columns(list(zip(bins, near)), "Tanimoto similarity (1.0 = same fingerprint, often a stereoisomer)", "compounds", "Similarity to the closest compound"))
    parts.append("<h2>Diversity of the atom surroundings</h2><p>Each carbon described by its HOSE code. 3D codes tell stereoisomers apart, 2D codes do not.</p>")
    reference = any("not_in_reference" in e for e in s["environments"])
    parts.append(grid(["Codes", "Spheres", "Different", "In one compound only"] + (["Not in nmrshiftdb2"] if reference else []),
                      [[e["kind"], e["spheres"], f"{e['codes']:,}", percent(e["in_one_compound"] / max(e["codes"], 1))]
                       + ([percent(e["not_in_reference"] / max(e["codes"], 1))] if reference else []) for e in s["environments"]], 1))
    parts.append("<h3>Different surroundings (3 spheres, 3D) as compounds are added in random order</h3>")
    parts.append(curve(s["growth"], "Compounds", "Different surroundings by number of compounds"))
    return (f'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
            f"<title>Compounds and shift lookup</title><style>{STYLE}{OWN}</style><body>{''.join(parts)}</body></html>")
