"""Make the read-only statistics page of the dataset browser from the page of the statistics dashboard.

The dashboard (a Claude artifact of the type "Data") and the browser show one and the same page: this puts
the dashboard's page file, the figures of `dataset stats` and d3 into one HTML file that needs nothing else.
The dashboard's functions the page calls (`dash.*`) and its colors come from stats_page.html, beside this file.

Written to --root:

  page.html       the page for the browser
  dashboard.json  the figures as the dashboard reads them: the same rows, with where they come from

With --bucket, page.html and stats.json also go to statistics/ in the bucket, where the browser finds them.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from app.modules.dataset.common import UsageError
from app.modules.dataset.storage import connect

TEMPLATE = Path(__file__).with_name("stats_page.html")
KNOWN = {"calc", "colors", "data", "draw", "params", "setParams"}  # what stats_page.html offers


def meta(stats: dict) -> list[dict]:
    return [{"label": "Counted", "value": stats["made"]},
            {"label": "Input", "value": "The index and compound tables, and the parameter files of every spectrum in the anonymised folder of the bucket"},
            {"label": "Command", "value": stats.get("command", "python -m app.cli dataset stats"), "type": "code", "lang": "bash"},
            {"label": "stats.py", "value": Path(__file__).with_name("stats.py").read_text(encoding="utf-8"), "type": "code", "lang": "python"}]


def build(page: str, stats: dict, d3: str) -> str:
    unknown = sorted(set(re.findall(r"\bdash\.([A-Za-z]\w*)", page)) - KNOWN)
    if unknown:
        raise UsageError(f"the page uses dash.{', dash.'.join(unknown)}, which stats_page.html does not offer yet")
    figures = json.dumps({"made": stats["made"], "rows": stats["rows"]}, ensure_ascii=False).replace("<", "\\u003c")
    parts = {"D3": d3.replace("</script", "<\\/script"), "FIGURES": figures, "PAGE": page}
    return re.sub(r"%%(D3|FIGURES|PAGE)%%", lambda m: parts[m[1]], TEMPLATE.read_text(encoding="utf-8"))


def missing_sources(page: str, stats: dict) -> list[str]:
    return sorted(s for s in {r["source"] for r in stats["rows"]} if not re.search(rf"""["']{re.escape(s)}["']""", page))


def run(a, rules, s3=None) -> int:
    root = Path(a.root)
    if not (root / "stats.json").exists():
        raise UsageError(f"{root} has no stats.json; run stats first")
    stats = json.loads((root / "stats.json").read_text(encoding="utf-8"))
    page = Path(a.page).read_text(encoding="utf-8")
    whole = build(page, stats, Path(a.d3).read_text(encoding="utf-8"))
    (root / "page.html").write_text(whole, encoding="utf-8")
    (root / "dashboard.json").write_text(json.dumps({"rows": stats["rows"], "meta": meta(stats)}, ensure_ascii=False), encoding="utf-8")
    for source in missing_sources(page, stats):
        print(f"the page does not name the source {source}; add it to its list")
    if a.bucket:
        s3 = s3 or connect()
        for name in ("stats.json", "page.html"):
            s3.put_object(Bucket=a.bucket, Key=f"statistics/{name}", Body=(root / name).read_bytes())
    print(f"page of the figures counted {stats['made']}: {len(whole.encode()) // 1024} KB" + (f", in {a.bucket}/statistics/" if a.bucket else ""))
    return 0
