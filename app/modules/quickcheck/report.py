"""Write the result for one compound as a page that opens in any browser."""

from __future__ import annotations

from html import escape

from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D

SYMBOL = {"fits": "✓", "look at it": "!", "does not fit": "✕", "cannot tell": "?"}
TONE = {"fits": "good", "look at it": "warn", "does not fit": "bad", "cannot tell": "none",
        "good": "good", "far": "warn", "not found": "bad", "under solvent": "none"}
AXIS = {"13C": (220.0, -10.0, 20), "1H": (13.0, -1.0, 1)}
WIDTH, HEIGHT, MIDDLE = 760, 150, 65

STYLE = """
:root{color-scheme:light dark;--page:#fff;--ink:#191919;--soft:#666;--line:#ddd;--measured:#257de0;--predicted:#f47230;
--good:#007a14;--warn:#8a5a00;--bad:#c62828}
@media(prefers-color-scheme:dark){:root{--page:#191919;--ink:#efefef;--soft:#9c9c9c;--line:#3a3a3a;--measured:#338ced;
--predicted:#e76624;--good:#3fc254;--warn:#e0a526;--bad:#f07b7b}}
body{background:var(--page);color:var(--ink);font:15px/1.5 system-ui,sans-serif;max-width:800px;margin:2rem auto;padding:0 1rem}
h1{font-size:1.5rem;margin:0;overflow-wrap:anywhere}h2{font-size:1.15rem;margin:2.2rem 0 .3rem}h3{font-size:1rem;margin:1.4rem 0 .2rem}
p{margin:.4rem 0}.soft{color:var(--soft)}.verdict{font-weight:600;white-space:nowrap}
.good{color:var(--good)}.warn{color:var(--warn)}.bad{color:var(--bad)}.none{color:var(--soft)}
.structure{background:#fff;border-radius:8px;display:inline-block;margin:1rem 0;max-width:100%}
svg{max-width:100%;height:auto}.wide{overflow-x:auto}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:.25rem .8rem .25rem 0;border-bottom:1px solid var(--line)}th{font-weight:600;color:var(--soft)}
summary{cursor:pointer;margin:.5rem 0}text{fill:var(--soft);font:12px system-ui,sans-serif}
"""


def verdict_text(verdict: str) -> str:
    return f'<span class="verdict {TONE[verdict]}">{SYMBOL[verdict]} {escape(verdict)}</span>'


def structure_svg(mol) -> str:
    rdDepictor.Compute2DCoords(mol)
    drawer = rdMolDraw2D.MolDraw2DSVG(480, 320)
    drawer.drawOptions().addAtomIndices = False
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 6:
            atom.SetProp("atomNote", str(atom.GetIdx() + 1))
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    text = drawer.GetDrawingText()
    return text[text.index("<svg"):]


def sticks(result: dict, nucleus: str) -> str:
    """Measured peaks upwards, predicted shifts downwards, on one ppm axis."""
    left, right, step = AXIS[nucleus]
    shifts = result["peaks"] + [s["predicted"] for s in result["signals"]]
    left, right = max([left, *(s + step / 2 for s in shifts)]), min([right, *(s - step / 2 for s in shifts)])

    def x(ppm: float) -> float:
        return round((left - ppm) / (left - right) * (WIDTH - 20) + 10, 1)

    def line(ppm: float, end: int, colour: str, title: str, dash: str = "") -> str:
        where = f'x1="{x(ppm)}" x2="{x(ppm)}" y1="{MIDDLE}" y2="{end}"'
        return (f'<g><title>{escape(title)}</title><line {where} stroke="transparent" stroke-width="10"/>'
                f'<line {where} stroke="{colour}" stroke-width="2"{dash}/></g>')

    parts = [f'<svg viewBox="0 0 {WIDTH} {HEIGHT}" role="img" aria-label="Measured and predicted {nucleus} shifts">',
             f'<line x1="10" x2="{WIDTH - 10}" y1="{MIDDLE}" y2="{MIDDLE}" stroke="var(--line)"/>']
    tick = step * int(right // step + 1)
    while tick <= left:
        parts.append(f'<text x="{x(tick)}" y="{HEIGHT - 4}" text-anchor="middle">{tick}{" ppm" if tick == 0 else ""}</text>')
        tick += step
    parts += [line(p, 15, "var(--measured)", f"measured {p:.2f} ppm") for p in result["peaks"]]
    for s in result["signals"]:
        missing = ' stroke-dasharray="3 3"' if s["observed"] is None else ""
        parts.append(line(s["predicted"], 115, "var(--predicted)", f"predicted {s['predicted']:.2f} ppm, atom {atoms_text(s)}: {s['status']}", missing))
    return "".join(parts) + "</svg>"


def atoms_text(signal: dict) -> str:
    return ", ".join(map(str, signal["atoms"]))


def numbers(values: list[float], nucleus: str) -> str:
    return ", ".join(f"{v:.{1 if nucleus == '13C' else 2}f}" for v in values)


def difference(signal: dict, digits: int) -> str:
    return f"{round(signal['observed'] - signal['predicted'], digits) + 0.0:+.{digits}f}"


def nucleus_html(result: dict, nucleus: str) -> str:
    digits = 1 if nucleus == "13C" else 2
    rows = "".join(
        f"<tr><td>{atoms_text(s)}</td><td>{s['predicted']:.{digits}f}</td>"
        f"<td>{'' if s['observed'] is None else format(s['observed'], f'.{digits}f')}</td>"
        f"<td>{'' if s['observed'] is None else difference(s, digits)}</td>"
        f"<td>{s['spheres']}</td><td class=\"{TONE[s['status']]}\">{s['status']}</td></tr>" for s in result["signals"])
    notes = []
    if result["moved"]:
        notes.append(f"{result['moved']:+.2f} ppm added to the measured shifts ({result['moved_because']}). The data is unchanged.")
    if result["unexplained"]:
        notes.append(f"Peaks the structure does not explain: {numbers(result['unexplained'], nucleus)} ppm.")
    if result["impurities"]:
        notes.append(f"Probably water or impurities: {numbers(result['impurities'], nucleus)} ppm.")
    return (f"<h3>{nucleus} in {escape(result['solvent'] or 'an unnamed solvent')}: {verdict_text(result['verdict'])}"
            f"{'' if result.get('score') is None else ', score ' + str(result['score']) + ' of 10'}</h3>"
            f"<p>{escape(result['reason'][:1].upper() + result['reason'][1:])}.</p>"
            '<p class="soft"><span style="color:var(--measured)">▌</span>up: measured &nbsp; '
            '<span style="color:var(--predicted)">▌</span>down: predicted (dashed: not found)</p>'
            f'<div class="wide">{sticks(result, nucleus)}</div>' + "".join(f"<p>{escape(n)}</p>" for n in notes)
            + '<details open><summary>All signals</summary><div class="wide"><table><tr><th>Atoms</th><th>Predicted (ppm)</th>'
              f"<th>Measured (ppm)</th><th>Difference</th><th>Spheres</th><th>Result</th></tr>{rows}</table></div></details>")


def page(report: dict, mol) -> str:
    samples = "".join(
        f"<h2>Sample {escape(s['sample_id'])} ({escape(s['source'])}): {verdict_text(s['verdict'])}</h2>"
        + "".join(f"<p>{escape(n)}</p>" for n in s["notes"])
        + "".join(nucleus_html(s[n], n) for n in ("13C", "1H") if s.get(n)) for s in report["samples"])
    name = report["name"] or report["compound_id"]
    review = f"<p class=\"warn\">Structure in doubt: {escape(report['structure_review'])}</p>" if report["structure_review"] else ""
    stereo = f" · stereoisomer: {escape(report['stereo'])}" if report["stereo"] else ""
    return (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
            f"<title>Quick check {escape(report['compound_id'])}</title><style>{STYLE}</style></head><body>"
            f"<h1>{escape(name)}: {verdict_text(report['verdict'])}</h1>"
            f'<p class="soft">{escape(report["compound_id"])} · {escape(report["formula"])} · {escape(report["inchikey"])}{stereo}</p>{review}'
            + (f'<div class="structure">{structure_svg(mol)}</div>' if mol is not None else "")
            + f"<p>Predicted shifts come from our HOSE code table and the neural network CSP5, without this compound's own shifts in the table. They serve only as a reference. They are not measured data. More spheres "
              f"mean a more reliable prediction. A quick check finds problems to look at; it does not prove a structure.</p>{samples}"
              f'<p class="soft">Peaks picked automatically with nmr-cli. {escape("Prediction: {name}, {table}, {csp5}".format(**report["method"]))}. '
              f"Quick check version {escape(report['version'])}.</p></body></html>")
