"""Check for each compound in a dataset bucket whether its measured 1D spectra fit its structure.

Compares the 13C and 1H peaks of every sample with the shifts nmrshiftdb2 predicts for the structure.
Everything runs on this computer. The results go to the bucket:

  quickcheck/index.csv              one row per compound: verdict and the main numbers
  quickcheck/samples.csv            one row per sample of each compound, with its own verdict
  quickcheck/reports/<id>.html      the report to read
  quickcheck/reports/<id>.json      the same as data
  quickcheck/peaks/<sample>.json    the peaks that were picked, used again by the next run

The reports name the compounds and hold predicted shifts, so nothing of this belongs in anonymised/.
"""

from __future__ import annotations

import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

from rdkit import Chem

from app.modules.dataset.common import UsageError
from app.modules.dataset.compounds import COMPOUNDS, INDEX, LINKS
from app.modules.dataset.reader import reader_command
from app.modules.dataset.storage import WORKERS, connect
from app.modules.dataset.tables import read_table, table_bytes
from app.modules.quickcheck.bucket_peaks import PEAKS, all_peaks
from app.modules.quickcheck.compare import (LOOK, MISMATCH, UNCLEAR, Comparison, compare, judge_compound, judge_sample,
                                            merge_peaks, predicted_signals)
from app.modules.quickcheck.peaks import NUCLEI
from app.modules.quickcheck.predictor import Predictor
from app.modules.quickcheck.review import Review, experiment_of
from app.modules.quickcheck.report import page
from app.modules.quickcheck.structure import MAX_HEAVY_ATOMS, Structure, read_structure

VERSION = "3"  # raise it when the comparison changes
BAGS = "standardised/index.csv"
RESULTS = "quickcheck/index.csv"
SAMPLES = "quickcheck/samples.csv"
REPORTS = "quickcheck/reports/"
COLUMNS = ["compound_id", "name", "formula", "verdict", "based_on", "samples", "samples_checked", "sources",
           *(f"{n}_{c}" for n in NUCLEI for c in ("verdict", "expected", "found", "unexplained", "mean_deviation", "scale_error")),
           "stereo", "structure_review", "note", "version", "report"]
SAMPLE_COLUMNS = ["sample_id", "compound_id", "source", "verdict", "based_on", *(f"{n}_{c}" for n in NUCLEI for c in ("verdict", "reason")),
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


def check_sample(row: dict, peaks: dict, own: tuple, others: list[tuple], state: str) -> dict:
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
                                 missed=nucleus == "13C" and peaks.get("missed", False))
        result[nucleus] = as_dict(found[nucleus], measured.solvent)
    result["verdict"] = judge_sample(found.get("13C"), found.get("1H"))
    return result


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
            row.update({f"{nucleus}_verdict": best["verdict"], f"{nucleus}_expected": len(best["signals"]),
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
             **{f"{n}_{k}": s[n][k] for n in NUCLEI if s.get(n) for k in ("verdict", "reason")}} for s in report["samples"]]


def choose(a, compounds: list[dict], links: list[dict]) -> list[dict]:
    if unknown := set(a.ids) - {c["compound_id"] for c in compounds}:
        raise UsageError(f"no such compound: {', '.join(sorted(unknown))}")
    wanted = set(a.ids)
    if a.source:
        wanted |= {x["compound_id"] for x in links if x["source"] in a.source}
    if not (a.ids or a.source or a.all):
        raise UsageError("give compound ids, --source or --all")
    return [c for c in compounds if a.all or c["compound_id"] in wanted][:a.limit]


def quickcheck(a, rules, s3=None, predictors=None) -> int:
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

    own_predictors = predictors is None
    predictors = predictors or {n: Predictor(n, max(1, a.jobs // 2)) for n in NUCLEI}
    by_id = {c["compound_id"]: c for c in compounds}
    known: dict[str, tuple[Structure | None, dict]] = {}

    def facts(cid: str) -> tuple[Structure | None, dict]:
        if cid not in known:
            c = by_id[cid]
            structure = read_structure(c["smiles"], c["inchi"], c["inchikey"])
            if len(known) % 500 == 499:
                print(f"shifts of {len(known) + 1} compounds predicted", flush=True)
            known[cid] = (structure, {n: predictors[n](structure.molblock) if structure else {} for n in NUCLEI})
        return known[cid]

    def put(key: str, body: str, kind: str) -> None:
        s3.put_object(Bucket=a.bucket, Key=key, Body=body.encode(), ContentType=kind)

    rows, checked, uploads = [], [], []
    try:
        with ThreadPoolExecutor(WORKERS) as pool:
            list(pool.map(facts, {x for sid in needed for x in compounds_in[sid]}))  # predict several at a time
            for c in chosen:
                cid = c["compound_id"]
                own = facts(cid)
                samples = []
                for row in samples_of.get(cid, []):
                    others = [facts(x) for x in compounds_in[row["sample_id"]] if x != cid]
                    samples.append(check_sample(row, peaks.get(row["sample_id"], {"spectra": []}), own,
                                                [x for x in others if x[0]], index.get(row["sample_id"], {}).get("anonymised", "")))
                report = {**{k: c[k] for k in ("compound_id", "name", "formula", "inchikey", "smiles")},
                          "verdict": judge_compound([s["verdict"] for s in samples]), "structure_review": c.get("review") or "",
                          "stereo": c.get("stereo") or "",
                          "version": VERSION, "predictors": {n: f"{n} shifts: nmrshiftdb2 {p.version}" for n, p in predictors.items()},
                          "molfile": Chem.MolToMolBlock(own[0].mol) if own[0] else "",  # the atom numbers refer to it
                          "samples": samples}
                if own[0] is None:
                    report["samples"][0]["notes"].append(f"The structure cannot be read, or has more than {MAX_HEAVY_ATOMS} atoms besides hydrogen.")
                rows.append(index_row(report))
                checked += sample_rows(report)
                base = f"{REPORTS}{cid}"
                uploads.append(pool.submit(put, base + ".json", json.dumps(report, ensure_ascii=False, indent=1), "application/json"))
                uploads.append(pool.submit(put, base + ".html", page(report, own[0].mol if own[0] else None), "text/html; charset=utf-8"))
            for upload in uploads:
                upload.result()
    finally:
        if own_predictors:
            for p in predictors.values():
                p.close()

    done = {r["compound_id"] for r in rows}
    for key, new, columns in ((SAMPLES, checked, SAMPLE_COLUMNS), (RESULTS, rows, COLUMNS)):
        before = [r for r in read_table(s3, a.bucket, key)[0] if r["compound_id"] not in done and r["compound_id"] in by_id]
        table = sorted(before + new, key=lambda r: (r["compound_id"], r.get("sample_id", "")))
        s3.put_object(Bucket=a.bucket, Key=key, Body=table_bytes(table, columns), ContentType="text/csv; charset=utf-8")
    counts = Counter(r["verdict"] for r in rows)
    print(", ".join(f"{n} {v}" for v, n in counts.most_common()) + f". Table: {RESULTS}")
    return 0
