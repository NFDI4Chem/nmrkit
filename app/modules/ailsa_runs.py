"""Finished blind runs of AILSA, which finds structures from NMR spectra, made ready for the dataset browser.

AILSA's own programs do the work: tests/case-benchmark/grade_blind.py compares the reports with the true structures, and
tools/run-viewer/build_record.py reads the record of each run and makes a page of it. This adds which compound of the
dataset each run was about, and its time and cost. It writes ailsa/runs.json, with the list, and for each run
ailsa/runs/<case>.json.gz, which the browser shows, and ailsa/runs/<case>.html.gz, AILSA's page. They name the compounds,
so a test that is still going must not be able to read them. Runs that have not ended are left out.
"""

from __future__ import annotations

import csv
import datetime as dt
import gzip
import json
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from app.modules import ailsa_record
from app.modules.dataset.common import UsageError

RUNS = "ailsa/runs.json"
GRADER = "tests/case-benchmark/grade_blind.py"
VIEWER = "tools/run-viewer/build_record.py"
RESULTS = {"SOLVED_TOP1": "first", "WRONG": "wrong", "NO_RESULT": "none"}
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)*\.[a-z]{2,}\b", re.I)
HOME = re.compile(r"/(?:Users(?!/Shared)|home)/[^/\s\"'<>\\]+")


def page_key(case: str) -> str:
    return f"ailsa/runs/{case}.html.gz"


def details_key(case: str) -> str:
    return f"ailsa/runs/{case}.json.gz"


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


def write_run(a, folder: Path) -> tuple[dict, str]:
    """Write the details of a run, and AILSA's page of it. Returns the details, and why there is no page."""
    runs = [d for d in sorted((folder / "ailsa-runs").glob("*")) if (d / "events.jsonl").exists()]
    if not runs:
        raise UsageError(f"{folder.name} has no run record")
    run = runs[-1]
    view = {}
    with tempfile.TemporaryDirectory() as work:
        made = Path(work, "index.html")
        done = run_ailsa(a, VIEWER, run, a.data / folder.name, "-o", made, "--label", folder.name, "--data-note", a.title)
        problem = "" if not done.returncode and made.exists() else (done.stderr.strip() or "no reason given").splitlines()[-1]
        if not problem:
            write(a.out / page_key(folder.name), without_person(made.read_text("utf-8"), run))
            view = json.loads((made.parent / "data.json").read_text("utf-8"))
    total = json.loads((folder / "meta.json").read_text()).get("runtime_s") or 0
    text = without_person(json.dumps(ailsa_record.details(folder, run, total, view), ensure_ascii=False), run)
    write(a.out / details_key(folder.name), text)
    return json.loads(text), problem


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(text.encode(), 9, mtime=0))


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
    runs = []
    with ThreadPoolExecutor(a.jobs) as pool:
        for folder, (details, problem) in zip(folders, pool.map(lambda d: write_run(a, d), folders)):
            spent = dict.fromkeys(ailsa_record.STAGES, 0.0)
            for stage in details["stages"]:
                spent[stage["stage"]] += stage["seconds"]
            runs.append({**summary(folder, truth[folder.name], graded[folder.name]), "cost": details["cost"], "stages": spent, "page": not problem})
            if problem:
                print(f"{folder.name}: AILSA made no page, {problem}", file=sys.stderr)
    listing = a.out / RUNS
    listing.parent.mkdir(parents=True, exist_ok=True)
    listing.write_text(json.dumps({"title": a.title, "about": a.about, "planned": len(cases), "runs": runs,
                                   "updated": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}, ensure_ascii=False, indent=1), encoding="utf-8")
    counts = {name: sum(run["result"] == name for run in runs) for name in ("first", "lower", "wrong", "none")}
    print(f"{len(runs)} of {len(cases)} runs: {counts['first']} right first, {counts['lower']} right but lower, {counts['wrong']} wrong, "
          f"{counts['none']} without a structure; {sum(run['page'] for run in runs)} pages by AILSA's viewer")
    if a.upload:
        if s3 is None:
            from app.modules.dataset import storage
            s3 = storage.connect()
        for run in runs:  # the list last, so that it names no page that is not there yet
            for key in [details_key(run["case"]), *([page_key(run["case"])] if run["page"] else [])]:
                s3.put_object(Bucket=a.bucket, Key=key, Body=(a.out / key).read_bytes(), ContentType="application/gzip")
        s3.put_object(Bucket=a.bucket, Key=RUNS, Body=listing.read_bytes(), ContentType="application/json")
    return 0
