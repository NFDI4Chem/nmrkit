"""The review as a page: which rules are broken, where, and what to do about it. Shows ids only, no compound names."""

from __future__ import annotations

import html
from datetime import datetime, timezone

from app.modules.review.rules import RULES, Finding

EXAMPLES = 6
LEVELS = {"error": "Wrong", "warning": "Look at it", "note": "Good to know"}
STYLE = """
body{font:15px/1.5 system-ui,sans-serif;max-width:60rem;margin:2rem auto;padding:0 1rem;color:#1b1f24;background:#fff}
h1{font-size:1.5rem}h2{margin-top:2.2rem;font-size:1.2rem}table{border-collapse:collapse;width:100%;font-size:.88rem}
td,th{text-align:right;padding:.3rem .5rem;border-bottom:1px solid #d8dde3}td:first-child,th:first-child{text-align:left}
article{border-left:4px solid #8a949e;padding:.1rem 1rem;margin:1.2rem 0}article.error{border-color:#b3261e}article.warning{border-color:#b26a00}
article h3{margin:.3rem 0;font-size:1rem}article p{margin:.3rem 0}code{font-size:.85rem}.wide{overflow-x:auto}a{color:#0b57a4}
@media(prefers-color-scheme:dark){body{background:#14171a;color:#e4e7ea}td,th{border-color:#363c42}a{color:#8ab8f0}}
"""


def summary(facts: dict[str, dict], found: list[Finding], source: dict[str, str]) -> dict:
    samples: dict[str, int] = {}
    for sid in facts:
        samples[source[sid]] = samples.get(source[sid], 0) + 1
    rules = []
    for name, rule in RULES.items():
        hits = [x for x in found if x.rule == name]
        if not hits:
            continue
        by_source: dict[str, set[str]] = {}
        for x in hits:
            by_source.setdefault(source[x.id], set()).add(x.id)
        examples = list({x.id: x for x in hits}.values())
        rules.append({"rule": name, "level": rule.level, "title": rule.title, "why": rule.why, "fix": rule.fix,
                      "ids": len({x.id for x in hits}), "findings": len(hits), "by_source": {s: len(v) for s, v in sorted(by_source.items())},
                      "examples": [{"id": x.id, "experiment": x.experiment.split(";")[0], "detail": x.detail[:160]}
                                   for x in examples[:: max(len(examples) // EXAMPLES, 1)][:EXAMPLES]]})
    rules.sort(key=lambda r: (list(LEVELS).index(r["level"]), -r["ids"]))
    return {"made": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), "samples": len(facts), "by_source": dict(sorted(samples.items())),
            "experiments": sum(len(f["experiments"]) for f in facts.values()),
            "signals": sum("height" in (e.get("signal") or {}) for f in facts.values() for e in f["experiments"].values()),
            "with_peaks": sum(bool(f.get("picked")) for f in facts.values()),
            "unreadable": sum(bool(f["problems"]) for f in facts.values()), "rules": rules}


def page(totals: dict) -> str:
    e = html.escape
    sources = [*totals["by_source"], "compound table"]
    head = "".join(f"<th>{e(s)}</th>" for s in sources)
    reviewed = "".join(f"<td>{totals['by_source'].get(s, '')}</td>" for s in sources)
    lines = "".join(f"<tr><td><a href='#{r['rule']}'>{e(r['title'])}</a></td><td>{r['ids']}</td>"
                    + "".join(f"<td>{r['by_source'].get(s, '')}</td>" for s in sources) + "</tr>" for r in totals["rules"])
    parts = []
    for level, title in LEVELS.items():
        rules = [r for r in totals["rules"] if r["level"] == level]
        if rules:
            parts.append(f"<h2>{title}</h2>")
        for r in rules:
            examples = "".join(f"<li><code>{e(x['id'])}{'/' + e(x['experiment']) if x['experiment'] else ''}</code> {e(x['detail'])}</li>" for x in r["examples"])
            parts.append(f"<article class='{level}' id='{r['rule']}'><h3>{e(r['title'])}: {r['ids']}</h3><p>{e(r['why'])}</p>"
                         f"<p><b>Fix:</b> {e(r['fix'])}</p><ul>{examples}</ul></article>")
    return (f"<!DOCTYPE html><html lang='en'><meta charset='utf-8'><meta name='viewport' content='width=device-width'><title>Spectroscopist's review</title>"
            f"<style>{STYLE}</style><h1>Spectroscopist's review of the dataset</h1>"
            f"<p>{totals['made']}. {totals['samples']} samples with {totals['experiments']} experiments; the raw signal of {totals['signals']} 1D Bruker spectra was "
            f"read, and the stored peaks of {totals['with_peaks']} samples. Every finding is in <code>review/findings.csv</code>. The rules point at likely "
            f"faults; nothing was changed.</p>"
            f"<div class='wide'><table><tr><th>Samples (or compounds) with the finding</th><th>all</th>{head}</tr>"
            f"<tr><td>Reviewed</td><td>{totals['samples']}</td>{reviewed}</tr>{lines}</table></div>{''.join(parts)}</html>")
