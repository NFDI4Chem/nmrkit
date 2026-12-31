"""Finished blind runs of AILSA, which finds structures from NMR spectra, made ready for the dataset browser.

AILSA's own programs do the work: tests/case-benchmark/grade_blind.py compares the reports with the true structures, and
tools/run-viewer/build_record.py reads the record of each run and makes a page of it. This adds which compound of the
dataset each run was about, and its time and cost. It writes ailsa/runs.json, with the list, and for each run
ailsa/runs/<case>.json.gz, which the browser shows, and ailsa/runs/<case>.html.gz, AILSA's page. They name the compounds,
so a test that is still going must not be able to read them. Runs that have not ended are left out.

With --proposals the samples have no known compound. Nothing is compared then: the list goes to ailsa/proposals.json, and
people say in the browser whether a proposed structure is right.
"""

from __future__ import annotations

import csv
import datetime as dt
import gzip
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from app.modules import ailsa_record, ailsa_solutions
from app.modules.challenge import heavy_atoms as atoms_in
from app.modules.dataset.common import UsageError

RUNS = "ailsa/runs.json"
PROPOSALS = "ailsa/proposals.json"  # runs on samples whose compound nobody knows
GRADER = "tests/case-benchmark/grade_blind.py"
VIEWER = "tools/run-viewer/build_record.py"
RESULTS = {"SOLVED_TOP1": "first", "WRONG": "wrong", "NO_RESULT": "none"}
CREDITS = re.compile(r'<div class="block"><h3>Credits</h3>\s*<ul.*?</ul></div>', re.S)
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


def proposal(folder: Path, sample: str) -> dict:
    """The same for a sample without a known compound."""
    from rdkit import Chem

    meta = json.loads((folder / "meta.json").read_text())
    smiles = meta.get("top_smiles") or ""
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    return {"case": folder.name, "sample": sample, "formula": meta.get("mf") or "", "atoms": atoms_in(meta.get("mf") or ""), "proposed": smiles,
            "inchikey": Chem.MolToInchiKey(mol) if mol else "", "outcome": meta.get("outcome") or "", "minutes": round((meta.get("runtime_s") or 0) / 60, 1),
            "model": meta.get("model") or ""}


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


def without_credits(page: str, ailsa: Path) -> str:
    """The page without its list of credits, which the docs give instead. AILSA's licence stays in the source of the page, as it asks."""
    page = CREDITS.sub("", page, count=1)
    licence = ailsa / "LICENSE"
    return page + (f"\n<!-- This page was made with AILSA's run viewer.\n\n{licence.read_text('utf-8')}-->\n" if licence.exists() else "")


def timed(events: Path) -> None:
    """The viewer stops at a solver run that was brought in from outside and has no time."""
    events.write_text(re.sub(r'"elapsed_s":\s*null', '"elapsed_s":0', events.read_text("utf-8")), "utf-8")


def with_atom_map(run: Path, work: Path) -> tuple[Path, dict | None]:
    """A copy of the run whose ranking says which atom is which. AILSA's viewer needs that to read the rest of the record.

    Second, what the solutions of LSD say about the peaks: the atoms whose peak they tell, and the shifts. None if no solution has it; then the atoms are numbered by element only.
    """
    from rdkit import Chem

    copy = work / "run"
    shutil.copytree(run, copy, ignore=shutil.ignore_patterns("transcript", "compound.sol"))
    declared = ailsa_record.newest(run / "final", "declaration.*.json")
    ranking = copy / "rankings" / f"{declared.get('ranking_id')}.json"
    content = json.loads(ranking.read_text("utf-8"))
    chosen = content["candidates"][(declared.get("candidate") or 1) - 1]
    named = ailsa_record.solution_of(declared, chosen)
    source = run / "iterations" / named[0]
    text = (source / "compound.lsd").read_text("utf-8", "replace")
    atoms = [a.GetSymbol() for a in Chem.MolFromSmiles(chosen["smiles"]).GetAtoms()]
    found, alike = [], []
    if (source / "compound.sol").exists():
        # only a ranking atom by atom, which lists them, has chosen between solutions with the same structure
        found, alike = ailsa_solutions.placements(source / "compound.sol", chosen["smiles"], named[1] if chosen.get("atoms") else None)
    if found:
        places = list(enumerate(found[0], 1))
    else:
        free = [(int(n), element) for n, element in re.findall(r"^MULT\s+(\d+)\s+([A-Z][a-z]?)", text, re.M)]
        places = []
        for index, element in enumerate(atoms):
            match = next(f for f in free if f[1] == element)
            free.remove(match)
            places.append((match[0], index))
    chosen["atom_map"] = [{"lsd_atom": n, "depiction_index": index, "element": atoms[index]} for n, index in places]
    ranking.write_text(json.dumps(content))
    timed(copy / "events.jsonl")
    return copy, {"atoms": ailsa_solutions.settled(found, alike), "shifts": ailsa_solutions.carbon_shifts(text)} if found else None


def with_stand_in(run: Path, work: Path) -> Path | None:
    """A copy of a run without a structure that names a single carbon as its answer. AILSA's viewer reads no record without an answer.
    What rests on it must be left out afterwards. None if the structure generator got no input."""
    events = ailsa_record.lines(run / "events.jsonl")
    inputs = [e["payload"]["iteration"] for e in events if e["type"] == "lsd.input.registered"]
    if not inputs:
        return None
    copy = work / "run"
    shutil.copytree(run, copy, ignore=shutil.ignore_patterns("transcript", "compound.sol"))
    ranking = {"candidates": [{"smiles": "C", "mae": 0, "atom_map": [{"lsd_atom": 1, "depiction_index": 0, "element": "C"}]}]}
    for name, content in (("rankings/stand-in.json", ranking), ("final/declaration.9.json", {"ranking_id": "stand-in", "candidate": 1, "iterations": inputs[-1:]})):
        (copy / name).parent.mkdir(exist_ok=True)
        (copy / name).write_text(json.dumps(content))
    timed(copy / "events.jsonl")
    if not any(e["type"] == "final.declared" for e in events):
        with (copy / "events.jsonl").open("a", encoding="utf-8") as record:
            record.write(json.dumps({**events[-1], "type": "final.declared", "payload": {}}) + "\n")
    return copy


def without_atoms(view: dict) -> dict:
    """What the viewer says about such a copy, except everything that rests on the atoms."""
    kept = {key: view[key] for key in ("story", "iterations", "assumptions") if key in view}
    return {**kept, "ledger": [{**c, "njA": None, "njB": None} for c in view.get("ledger", [])]}


def with_solutions(view: dict, known: dict) -> dict:
    """What the viewer says, with the shifts from the input of LSD, and without the atoms whose peak the solutions leave open."""
    atoms = [{**a, "obs": known["shifts"].get(a["atom"])} for a in view.get("atoms", []) if a["atom"] in known["atoms"]]
    ledger = [c if known["atoms"].issuperset([*c["ga"], *c["gb"]]) else {**c, "njA": None, "open": True} for c in view.get("ledger", [])]
    unsettled = sorted(set(known["shifts"]) - known["atoms"])
    return {**view, "atoms": atoms, "ledger": [{**c, "njB": None} for c in ledger], "unsettled": unsettled}


def write_run(a, folder: Path) -> tuple[dict, str]:
    """Write the details of a run, and AILSA's page of it. Returns the details, and why there is no page."""
    runs = [d for d in sorted((folder / "ailsa-runs").glob("*")) if (d / "events.jsonl").exists()]
    if not runs:
        raise UsageError(f"{folder.name} has no run record")
    run = runs[-1]
    view = {}
    declared = ailsa_record.newest(run / "final", "declaration.*.json")
    with tempfile.TemporaryDirectory() as work:
        made = Path(work, "index.html")
        said = ("-o", made, "--label", folder.name, "--data-note", f"{a.title} (label added when this page was made, after the run; AILSA did not see it)")
        if ailsa_record.chosen_of(run, declared):
            done = run_ailsa(a, VIEWER, run, a.data / folder.name, *said)
            problem = "" if not done.returncode and made.exists() else (done.stderr.strip() or "no reason given").splitlines()[-1]
            if not problem:
                write(a.out / page_key(folder.name), without_credits(without_person(made.read_text("utf-8"), run), a.ailsa))
                view = json.loads((made.parent / "data.json").read_text("utf-8"))
            elif "atom map" in problem:
                copy, known = with_atom_map(run, Path(work))
                again = run_ailsa(a, VIEWER, copy, a.data / folder.name, *said)
                if not again.returncode:
                    view = json.loads((made.parent / "data.json").read_text("utf-8"))
                    view = with_solutions(view, known) if known else without_atoms(view)
        else:  # its page would present the best ranked candidate as the answer
            problem = "it proposed no structure"
            copy = with_stand_in(run, Path(work))
            done = copy and run_ailsa(a, VIEWER, copy, a.data / folder.name, *said)
            if done and not done.returncode:
                view = without_atoms(json.loads((made.parent / "data.json").read_text("utf-8")))
                if not declared:
                    view["story"] = [s for s in view["story"] if s.get("kind") != "declare"]
            elif done:
                problem += f", and its record could not be read: {(done.stderr.strip() or 'no reason given').splitlines()[-1]}"
    total = json.loads((folder / "meta.json").read_text()).get("runtime_s") or 0
    text = without_person(json.dumps(ailsa_record.details(folder, run, total, view), ensure_ascii=False), run)
    write(a.out / details_key(folder.name), text)
    return json.loads(text), problem


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(text.encode(), 9, mtime=0))


def connected():
    from app.modules.dataset import storage
    return storage.connect()


def in_other_list(a, s3) -> set[str]:
    """The cases that the runs of the other kind have in the bucket."""
    from botocore.exceptions import ClientError
    try:
        stored = s3.get_object(Bucket=a.bucket, Key=RUNS if a.proposals else PROPOSALS)["Body"].read()
    except ClientError as e:
        if e.response["Error"]["Code"] in ("NoSuchKey", "404"):
            return set()
        raise
    return {run["case"] for run in json.loads(stored)["runs"]}


def publish(a, rules, s3=None) -> int:
    if a.upload and not a.bucket:
        raise UsageError("--upload needs --bucket")
    if not a.proposals and not (a.compounds and a.samples):
        raise UsageError("Name the tables --compounds and --samples, or use --proposals for samples without a known compound")
    for path in (a.ailsa / GRADER, a.ailsa / VIEWER, a.ailsa / ".venv/bin/python"):
        if not path.exists():
            raise UsageError(f"{path} is missing")
    cases = {row["case"]: row["id"] for row in rows(a.cases)}
    folders = finished(a.results)
    if unknown := [d.name for d in folders if d.name not in cases]:
        raise UsageError(f"Not in the list of cases: {', '.join(unknown)}")
    if a.upload:
        s3 = s3 or connected()
        listed = in_other_list(a, s3)
        if twice := [d.name for d in folders if d.name in listed]:  # a case has one file, whichever list names it
            raise UsageError(f"The other list of runs has these cases already: {', '.join(twice)}")
    truth = {} if a.proposals else truths(a, {d.name: cases[d.name] for d in folders})  # those still to run need not be known here
    graded = {} if a.proposals else grades(a, truth)
    runs = []
    with ThreadPoolExecutor(a.jobs) as pool:
        for folder, (details, problem) in zip(folders, pool.map(lambda d: write_run(a, d), folders)):
            spent = dict.fromkeys(ailsa_record.STAGES, 0.0)
            for stage in details["stages"]:
                spent[stage["stage"]] += stage["seconds"]
            about = {**proposal(folder, cases[folder.name]), "confidence": details["confidence"]} if a.proposals else summary(folder, truth[folder.name], graded[folder.name])
            runs.append({**about, "cost": details["cost"], "stages": spent, "page": not problem})
            if problem:
                print(f"{folder.name}: AILSA made no page, {problem}", file=sys.stderr)
    key = PROPOSALS if a.proposals else RUNS
    listing = a.out / key
    listing.parent.mkdir(parents=True, exist_ok=True)
    listing.write_text(json.dumps({"title": a.title, "about": a.about, "planned": len(cases), "runs": runs,
                                   "updated": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}, ensure_ascii=False, indent=1), encoding="utf-8")
    if a.proposals:
        said = f"{sum(bool(run['proposed']) for run in runs)} with a proposed structure"
    else:
        counts = {name: sum(run["result"] == name for run in runs) for name in ("first", "lower", "wrong", "none")}
        said = f"{counts['first']} right first, {counts['lower']} right but lower, {counts['wrong']} wrong, {counts['none']} without a structure"
    print(f"{len(runs)} of {len(cases)} runs: {said}; {sum(run['page'] for run in runs)} pages by AILSA's viewer")
    if a.upload:
        for run in runs:  # the list last, so that it names no page that is not there yet
            for file in [details_key(run["case"]), *([page_key(run["case"])] if run["page"] else [])]:
                s3.put_object(Bucket=a.bucket, Key=file, Body=(a.out / file).read_bytes(), ContentType="application/gzip")
        s3.put_object(Bucket=a.bucket, Key=key, Body=listing.read_bytes(), ContentType="application/json")
    return 0
