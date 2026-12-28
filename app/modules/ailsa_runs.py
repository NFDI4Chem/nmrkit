"""Finished blind runs of AILSA, which finds structures from NMR spectra, made ready for the dataset browser.

AILSA's own programs do the work: tests/case-benchmark/grade_blind.py compares the reports with the true structures, and
tools/run-viewer/build_record.py makes a page of each run. This adds which compound of the dataset each run was about, and
writes ailsa/runs.json, with the list, and ailsa/runs/<case>.html.gz. They name the compounds, so a test that is still
going must not be able to read them. Runs that have not ended are left out.
"""

from __future__ import annotations

import csv
import datetime as dt
import gzip
import html
import json
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from app.modules.dataset.common import UsageError

RUNS = "ailsa/runs.json"
GRADER = "tests/case-benchmark/grade_blind.py"
VIEWER = "tools/run-viewer/build_record.py"
RESULTS = {"SOLVED_TOP1": "first", "WRONG": "wrong", "NO_RESULT": "none"}
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)*\.[a-z]{2,}\b", re.I)
HOME = re.compile(r"/(?:Users(?!/Shared)|home)/[^/\s\"'<>\\]+")


def page_key(case: str) -> str:
    return f"ailsa/runs/{case}.html.gz"


def rows(path: Path, delimiter: str = ",") -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter=delimiter))


def finished(results: Path) -> list[Path]:
    """meta.json is written when a run has ended, postcheck.json after AILSA has checked its record."""
    return [d for d in sorted(results.glob("CASE*")) if (d / "meta.json").exists() and (d / "postcheck.json").exists()]


def truths(a, cases: dict[str, str]) -> dict[str, dict]:
    """For each of these cases the compound of its sample."""
    known = {row["compound_id"]: row for row in rows(a.compounds)}
    compound = {row["sample_id"]: known[row["compound_id"]] for row in rows(a.samples) if row["compound_id"] in known}
    found = {}
    for case, sample in cases.items():
        if sample not in compound:
            raise UsageError(f"The compound of {case} is not known")
        found[case] = {"sample": sample, **{c: compound[sample][c] for c in ("compound_id", "inchikey", "smiles", "formula")}}
    return found


def run_ailsa(a, script: str, *args, **env) -> subprocess.CompletedProcess:
    python = a.ailsa / ".venv/bin/python"
    return subprocess.run([str(python), str(a.ailsa / script), *map(str, args)], capture_output=True, text=True, env={**os.environ, **env})


def grades(a, truth: dict[str, dict]) -> dict[str, tuple[str, int | None]]:
    """For each case where the true structure stands in the report, as AILSA's benchmark counts it."""
    with tempfile.TemporaryDirectory() as work:
        table, card = Path(work, "truth.tsv"), Path(work, "scorecard.tsv")
        table.write_text("\n".join(["case\tinchikey\tsmiles", *(f"{case}\t{t['inchikey']}\t{t['smiles']}" for case, t in truth.items())]) + "\n")
        done = run_ailsa(a, GRADER, "--results", a.results, "--out", card, CASE_GROUNDTRUTH=str(table))
        if done.returncode or not card.exists():
            raise UsageError(f"AILSA's grader failed: {done.stderr[-500:]}")
        return {row["case"]: (RESULTS.get(row["verdict"], "lower"), int(row["matched_rank"] or 0) or None) for row in rows(card, "\t")}


def summary(folder: Path, truth: dict, grade: tuple[str, int | None]) -> dict:
    meta = json.loads((folder / "meta.json").read_text())
    result, rank = grade
    return {"case": folder.name, "sample": truth["sample"], "compound": truth["compound_id"], "smiles": truth["smiles"], "formula": truth["formula"],
            "atoms": heavy_atoms(truth["smiles"]), "proposed": meta.get("top_smiles") or "", "result": result, "rank": rank,
            "outcome": meta.get("outcome") or "", "minutes": round((meta.get("runtime_s") or 0) / 60, 1), "model": meta.get("model") or ""}


def heavy_atoms(smiles: str) -> int:
    from rdkit import Chem
    return Chem.MolFromSmiles(smiles).GetNumHeavyAtoms()


def without_person(text: str, run: Path) -> str:
    """A run's record names the computer and the account it ran on. Neither belongs on a page."""
    text = EMAIL.sub("[email]", text)
    text = HOME.sub("~", text)
    with open(run / "events.jsonl", encoding="utf-8") as f:
        host = json.loads(f.readline()).get("host")
    return re.sub(rf"(?<![\w.-]){re.escape(host)}(?![\w-])", "computer", text) if host else text


def page(a, folder: Path, out: Path) -> str:
    """Write AILSA's page of the run, or else its report. Returns why the page is missing."""
    runs = [d for d in sorted((folder / "ailsa-runs").glob("*")) if (d / "events.jsonl").exists()]
    if not runs:
        return "no run record"
    with tempfile.TemporaryDirectory() as work:
        made = Path(work, "index.html")
        done = run_ailsa(a, VIEWER, runs[-1], a.data / folder.name, "-o", made, "--label", folder.name, "--data-note", a.title)
        problem = "" if not done.returncode and made.exists() else (done.stderr.strip() or "no page").splitlines()[-1]
        text = made.read_text("utf-8") if not problem else report(folder)
    if text:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(gzip.compress(without_person(text, runs[-1]).encode(), 9, mtime=0))
    return problem


def report(folder: Path) -> str:
    """The run's final report as a plain page: the viewer needs signals assigned to atoms, which some runs do not have."""
    path = folder / "analysis/final_results.md"
    if not path.exists():
        return ""
    return ('<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
            "<style>body{font:15px/1.5 system-ui;margin:1.5rem}pre{white-space:pre-wrap;font:14px/1.5 ui-monospace,monospace}</style>"
            f"<p><b>AILSA’s viewer cannot show this run. This is its report.</b></p><pre>{html.escape(path.read_text('utf-8', 'replace'))}</pre>")


def publish(a, rules, s3=None) -> int:
    if a.upload and not a.bucket:
        raise UsageError("--upload needs --bucket")
    for path in (a.ailsa / GRADER, a.ailsa / VIEWER, a.ailsa / ".venv/bin/python"):
        if not path.exists():
            raise UsageError(f"{path} is missing")
    cases = {row["case"]: row["id"] for row in rows(a.cases)}
    folders = finished(a.results)
    if unknown := [d.name for d in folders if d.name not in cases]:
        raise UsageError(f"Not in the list of cases: {', '.join(unknown)}")
    truth = truths(a, {d.name: cases[d.name] for d in folders})  # those still to run need not be known here
    graded = grades(a, truth)
    runs = [summary(d, truth[d.name], graded[d.name]) for d in folders]
    with ThreadPoolExecutor(a.jobs) as pool:
        problems = dict(zip((d.name for d in folders), pool.map(lambda d: page(a, d, a.out / page_key(d.name)), folders)))
    for run in runs:
        run["page"] = (a.out / page_key(run["case"])).exists()
        if problems[run["case"]]:
            print(f"{run['case']}: AILSA made no page, {problems[run['case']]}", file=sys.stderr)
    listing = a.out / RUNS
    listing.parent.mkdir(parents=True, exist_ok=True)
    listing.write_text(json.dumps({"title": a.title, "about": a.about, "planned": len(cases), "runs": runs,
                                   "updated": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}, ensure_ascii=False, indent=1), encoding="utf-8")
    counts = {name: sum(run["result"] == name for run in runs) for name in ("first", "lower", "wrong", "none")}
    print(f"{len(runs)} of {len(cases)} runs: {counts['first']} right first, {counts['lower']} right but lower, {counts['wrong']} wrong, "
          f"{counts['none']} without a structure; {sum(not p for p in problems.values())} pages by AILSA's viewer")
    if a.upload:
        if s3 is None:
            from app.modules.dataset import storage
            s3 = storage.connect()
        for run in runs:  # the list last, so that it names no page that is not there yet
            if run["page"]:
                key = page_key(run["case"])
                s3.put_object(Bucket=a.bucket, Key=key, Body=(a.out / key).read_bytes(), ContentType="application/gzip")
        s3.put_object(Bucket=a.bucket, Key=RUNS, Body=listing.read_bytes(), ContentType="application/json")
    return 0
