"""Check for each compound in a dataset bucket whether its measured 1D spectra fit its structure.

Compares the 13C and 1H peaks of every sample with the shifts that our HOSE table and CSP5 predict for the structure.
The table leaves out what the compound and its papers taught it. Each nucleus gets a score from 1 to 10, as in nmrXiv.
Everything runs on this computer. The results go to the bucket:

  quickcheck/index.csv              one row per compound: verdict and the main numbers
  quickcheck/samples.csv            one row per sample of each compound, with its own verdict
  quickcheck/reports/<id>.html      the report to read
  quickcheck/reports/<id>.json      the same as data
  quickcheck/exchanged.csv          pairs of samples of one paper whose spectra were probably exchanged (only with --all)
  quickcheck/peaks/<sample>.json    the peaks that were picked, used again by the next run

The reports name the compounds and hold predicted shifts, so nothing of this belongs in anonymised/.
"""

from __future__ import annotations

import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

from rdkit import Chem

from app.modules.dataset.common import UsageError
from app.modules.dataset.compounds import COMPOUNDS, INDEX, LINKS
from app.modules.dataset.reader import reader_command
from app.modules.dataset.storage import WORKERS, connect
from app.modules.dataset.tables import read_table, table_bytes
from app.modules.quickcheck.bucket_peaks import PEAKS, all_peaks
from app.modules.hose.testgroup import paper
from app.modules.quickcheck import exchanged
from app.modules.quickcheck.compare import (LOOK, MISMATCH, NMRSHIFTDB2, OWN, UNCLEAR, Comparison, Limits, compare, judge_compound, judge_sample,
                                            merge_peaks, predicted_signals)
from app.modules.quickcheck.own_prediction import CORPUS, OwnPrediction, prepare
from app.modules.quickcheck.peaks import NUCLEI
from app.modules.quickcheck.review import Review, experiment_of
from app.modules.quickcheck.report import page
from app.modules.quickcheck.score import WORDS, Assigned, check_assignments, score
from app.modules.quickcheck.structure import MAX_HEAVY_ATOMS, Structure, read_structure

VERSION = "5"  # raise it when the comparison changes
BAGS = "standardised/index.csv"
RESULTS = "quickcheck/index.csv"
SAMPLES = "quickcheck/samples.csv"
REPORTS = "quickcheck/reports/"
COLUMNS = ["compound_id", "name", "formula", "verdict", "based_on", "samples", "samples_checked", "sources",
           *(f"{n}_{c}" for n in NUCLEI for c in ("verdict", "score", "expected", "found", "unexplained", "mean_deviation", "scale_error")),
           "stereo", "structure_review", "note", "version", "report"]
SAMPLE_COLUMNS = ["sample_id", "compound_id", "source", "verdict", "based_on", *(f"{n}_{c}" for n in NUCLEI for c in ("verdict", "score", "reason")), "assignment_check",
                  "compound_verdict", "note", "version"]


def drop_doubtful(peaks: dict, experiments: str, sid: str = "") -> dict:
    """Leave out 1H spectra whose phase the bags list as doubtful, written like 9_1h;10_1h for experiments 9 and 10.

    Bags keep the numbers of the source, which anonymised copies sometimes change. Where a listed number is not
    there, the spectrum is only known if the sample has a single 1H experiment. JCAMP-DX copies come processed and stay.
    """
    if any("bag_folder" in s for s in peaks["spectra"]):  # read from the bag, which marks them itself
        kept = [s for s in peaks["spectra"] if not s.get("doubtful_phase") or s["nucleus"] != "1H"]
        return {**peaks, "spectra": kept, "left_out": len(peaks["spectra"]) - len(kept)}
    folders = any(s["name"].startswith(f"{sid}/") for s in peaks["spectra"])

    def number(spectrum: dict) -> str:
        return experiment_of(spectrum["name"], sid, folders)

    listed = {e.strip().rsplit("_", 1)[0] for e in experiments.split(";") if e.strip()}
    protons = {n for s in peaks["spectra"] if s["nucleus"] == "1H" and not (n := number(s)).startswith("jcamp/")}
    bad = protons if listed and len(protons) == 1 else listed & protons
    kept = [s for s in peaks["spectra"] if s["nucleus"] != "1H" or number(s) not in bad]
    return {**peaks, "spectra": kept, "left_out": len(bad)}


def as_dict(c: Comparison, solvent: str) -> dict:
    values = asdict(c)
    values["found"], values["explained"] = round(c.found, 2), round(c.explained, 2)
    return {"solvent": solvent, **values}


def check_sample(row: dict, peaks: dict, own: tuple, others: list[tuple], state: str, limits: Limits = NMRSHIFTDB2) -> dict:
    """Compare one sample with the compound; `others` are further compounds the sample holds."""
    result = {"sample_id": row["sample_id"], "source": row["source"], "notes": []}
    if state != "clean":
        result["notes"].append(f"Not checked: the sample has no anonymised copy ({state or 'not built'}).")
    elif not peaks["spectra"] and not peaks.get("left_out") and not peaks.get("disputed"):
        result["notes"].append("No 1D 13C or 1H spectrum that can be read.")
    if peaks.get("left_out"):
        result["notes"].append(f"1H spectra left out because their automatic phase correction is doubtful: {peaks['left_out']}.")
    for experiment, also_in in (peaks.get("disputed") or {}).items():
        result["notes"].append(f"Spectrum {experiment} left out: the same measurement is also given for another compound (sample {also_in}).")
    if int(row["compounds_in_sample"] or 1) > 1:
        result["notes"].append("The sample holds several compounds. Peaks of the others are allowed for where their structure is known.")
    structure, predictions = own
    found = {}
    for nucleus in NUCLEI:
        measured = merge_peaks(peaks["spectra"], nucleus)
        if not measured.peaks or structure is None:
            continue
        extra = [s for st, p in others for s in predicted_signals(st, p[nucleus], nucleus)]
        movable = sum(st.exchangeable() for st in [structure, *(st for st, _ in others)]) if nucleus == "1H" else 0
        found[nucleus] = compare(predicted_signals(structure, predictions[nucleus], nucleus), extra, measured, nucleus, movable,
                                 missed=nucleus == "13C" and peaks.get("missed", False), limits=limits)
        result[nucleus] = {**as_dict(found[nucleus], measured.solvent), **score(found[nucleus], structure, nucleus)}
        for signal in result[nucleus]["signals"]:
            signal["match"] = WORDS[signal["status"]]
    result["verdict"] = judge_sample(found.get("13C"), found.get("1H"))
    return result


def report_of(c: dict, structure: Structure | None, samples: list[dict], method: dict) -> dict:
    """The report of a compound from its checked samples. `method` says how the shifts were predicted."""
    return {**{k: c[k] for k in ("compound_id", "name", "formula", "inchikey", "smiles")},
            "verdict": judge_compound([s["verdict"] for s in samples]), "structure_review": c.get("review") or "",
            "stereo": c.get("stereo") or "", "version": VERSION, "method": method,
            "predictors": {n: f"{n} shifts: {method['name']}" for n in NUCLEI},
            "molfile": Chem.MolToMolBlock(structure.mol) if structure else "",  # the atom numbers refer to it
            "samples": samples}


def based_on(samples: list[dict]) -> str:
    used = [n for n in NUCLEI if any(s.get(n, {}).get("verdict", UNCLEAR) != UNCLEAR for s in samples)]
    return " and ".join(used)


def index_row(report: dict) -> dict:
    row = {k: report[k] for k in ("compound_id", "name", "formula", "verdict", "stereo", "structure_review", "version")}
    row.update(based_on=based_on(report["samples"]), samples=len(report["samples"]),
               samples_checked=sum(s["verdict"] != UNCLEAR for s in report["samples"]),
               sources="; ".join(sorted({s["source"] for s in report["samples"]})), report=f"{REPORTS}{report['compound_id']}.html")
    for nucleus in NUCLEI:
        results = [s[nucleus] for s in report["samples"] if s.get(nucleus)]
        if results:  # the sample that shows the most
            best = max(results, key=lambda r: (r["verdict"] != UNCLEAR, r["found"], r["explained"]))
            row.update({f"{nucleus}_verdict": best["verdict"], f"{nucleus}_score": best["score"], f"{nucleus}_expected": len(best["signals"]),
                        f"{nucleus}_found": sum(s["observed"] is not None for s in best["signals"]),
                        f"{nucleus}_unexplained": len(best["unexplained"]), f"{nucleus}_mean_deviation": best["mean_deviation"],
                        f"{nucleus}_scale_error": -best["moved"] or ""})
    if len(report["samples"]) > 1:
        doubtful = {v: [s["sample_id"] for s in report["samples"] if s["verdict"] == v] for v in (MISMATCH, LOOK)}
        row["note"] = "; ".join(f"{verdict}: {' '.join(ids)}" for verdict, ids in doubtful.items() if ids)
    return row


def sample_rows(report: dict) -> list[dict]:
    """The verdict of each sample, because a compound can fit through one sample while another shows something else."""
    return [{"sample_id": s["sample_id"], "compound_id": report["compound_id"], "source": s["source"], "verdict": s["verdict"],
             "based_on": based_on([s]), "compound_verdict": report["verdict"], "note": " ".join(s["notes"]), "version": report["version"],
             "assignment_check": s.get("assignment_check", {}).get("result", ""),
             **{f"{n}_{k}": s[n][k] for n in NUCLEI if s.get(n) for k in ("verdict", "score", "reason")}} for s in report["samples"]]


def choose(a, compounds: list[dict], links: list[dict]) -> list[dict]:
    if unknown := set(a.ids) - {c["compound_id"] for c in compounds}:
        raise UsageError(f"no such compound: {', '.join(sorted(unknown))}")
    wanted = set(a.ids)
    if a.source:
        wanted |= {x["compound_id"] for x in links if x["source"] in a.source}
    if not (a.ids or a.source or a.all):
        raise UsageError("give compound ids, --source or --all")
    return [c for c in compounds if a.all or c["compound_id"] in wanted][:a.limit]


def quickcheck(a, rules, s3=None, predict=None, assigned=None) -> int:
    s3 = s3 or connect()
    compounds, links = (read_table(s3, a.bucket, key)[0] for key in (COMPOUNDS, LINKS))
    if not compounds:
        raise UsageError(f"{COMPOUNDS} is missing: run dataset compounds first")
    index = {r["id"]: r for r in read_table(s3, a.bucket, INDEX)[0]}
    chosen = choose(a, compounds, links)
    samples_of: dict[str, list[dict]] = {}
    compounds_in: dict[str, list[str]] = {}
    for row in links:
        if row["compound_id"]:
            samples_of.setdefault(row["compound_id"], []).append(row)
            compounds_in.setdefault(row["sample_id"], []).append(row["compound_id"])

    needed = {row["sample_id"] for c in chosen for row in samples_of.get(c["compound_id"], [])}
    readable = {sid: index[sid]["anonymised_sha256"] for sid in needed if index.get(sid, {}).get("anonymised") == "clean"}
    print(f"{len(chosen)} compounds, {len(needed)} samples, {len(readable)} of them with an anonymised copy", flush=True)
    bags = {r["id"]: r for r in read_table(s3, a.bucket, BAGS)[0]}
    review = Review.read(s3, a.bucket)
    if not review.scales:
        print("No review/scales.csv: run dataset review first to correct ppm scales and leave out disputed spectra", flush=True)
    peaks = {}
    for sid, found in all_peaks(s3, a.bucket, readable, reader_command(), Path(a.root), a.jobs, a.force, bags):
        peaks[sid] = review.apply(sid, drop_doubtful(found, bags.get(sid, {}).get("doubtful_phase") or "", sid))
        if len(peaks) % 500 == 0:
            print(f"peaks of {len(peaks)} samples", flush=True)

    if getattr(a, "peaks_only", False):
        ready = [p for p in peaks.values() if p["spectra"]]
        from_bags = sum(any("bag_folder" in s for s in p["spectra"]) for p in ready)
        print(f"peaks of {len(ready)} samples are in {PEAKS}, {from_bags} of them from standardised bags")
        return 0

    if predict is None:
        if not a.tables:
            raise UsageError("--tables is needed: the folder with the files of the HOSE table")
        prepare(Path(a.tables), list(index.values()), links)
        predict, assigned = OwnPrediction(Path(a.tables)), Assigned(Path(a.tables) / CORPUS)
    by_id = {c["compound_id"]: c for c in compounds}

    @lru_cache(maxsize=2000)
    def structure_of(cid: str) -> Structure | None:
        return read_structure(*(by_id[cid][k] for k in ("smiles", "inchi", "inchikey")))

    @lru_cache(maxsize=2000)
    def facts(cid: str, solvent: str) -> tuple[Structure | None, dict]:
        structure = structure_of(cid)
        return structure, {n: predict(cid, structure, solvent, n) if structure else {} for n in NUCLEI}

    def solvent_of(peaks: dict) -> str:
        return next((m.solvent for n in NUCLEI if (m := merge_peaks(peaks["spectra"], n)).peaks), "")

    def check(row: dict) -> dict:
        cid, sid = row["compound_id"], row["sample_id"]
        found = peaks.get(sid, {"spectra": []})
        solvent = solvent_of(found)
        own = facts(cid, solvent)
        others = [facts(x, solvent) for x in compounds_in[sid] if x != cid]
        result = check_sample(row, found, own, [x for x in others if x[0]], index.get(sid, {}).get("anonymised", ""), OWN)
        if own[0] and not any(own[1].values()):
            result["notes"].append("No shifts are expected yet: the lookup table does not know this compound.")
        if own[0] and assigned and (by_authors := assigned.get(cid, sid, own[0])):
            carried = {n: {own[0].parents[h] if n == "1H" else h: p for h, p in own[1][n].items()} for n in NUCLEI}
            result["assignment_check"] = check_assignments(by_authors, own[0], carried)
        return result

    def put(key: str, body: str, kind: str) -> None:
        s3.put_object(Bucket=a.bucket, Key=key, Body=body.encode(), ContentType=kind)

    rows, checked, uploads, records = [], [], [], []
    with ThreadPoolExecutor(WORKERS) as pool:
        for c in chosen:
            cid = c["compound_id"]
            structure = structure_of(cid)
            samples = [check(row) for row in samples_of.get(cid, [])]
            report = report_of(c, structure, samples, predict.about)
            if structure is None:
                report["samples"][0]["notes"].append(f"The structure cannot be read, or has more than {MAX_HEAVY_ATOMS} atoms besides hydrogen.")
            rows.append(index_row(report))
            checked += sample_rows(report)
            records += [r for s in samples if len(compounds_in[s["sample_id"]]) == 1 and (r := exchanged.record(report, s))]
            base = f"{REPORTS}{cid}"
            uploads.append(pool.submit(put, base + ".json", json.dumps(report, ensure_ascii=False, indent=1), "application/json"))
            uploads.append(pool.submit(put, base + ".html", page(report, structure.mol if structure else None), "text/html; charset=utf-8"))
            if len(rows) % 1000 == 0:
                print(f"{len(rows)} compounds checked", flush=True)
        for upload in uploads:
            upload.result()

    done = {r["compound_id"] for r in rows}
    for key, new, columns in ((SAMPLES, checked, SAMPLE_COLUMNS), (RESULTS, rows, COLUMNS)):
        before = [r for r in read_table(s3, a.bucket, key)[0] if r["compound_id"] not in done and r["compound_id"] in by_id]
        table = sorted(before + new, key=lambda r: (r["compound_id"], r.get("sample_id", "")))
        s3.put_object(Bucket=a.bucket, Key=key, Body=table_bytes(table, columns), ContentType="text/csv; charset=utf-8")
    if a.all and not a.limit:  # a part of a paper would hide pairs that are known
        pairs = exchanged.find(records, {sid: paper(r) for sid, r in index.items()})
        s3.put_object(Bucket=a.bucket, Key=exchanged.FILE, Body=table_bytes(pairs, exchanged.COLUMNS), ContentType="text/csv; charset=utf-8")
        print(f"{len(pairs)} pairs of samples were probably exchanged. Table: {exchanged.FILE}", flush=True)
    counts = Counter(r["verdict"] for r in rows)
    print(", ".join(f"{n} {v}" for v, n in counts.most_common()) + f". Table: {RESULTS}")
    return 0
