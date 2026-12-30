"""Review samples of a bucket. Facts are kept in review/facts.jsonl.gz, so only new and changed samples are read again."""

from __future__ import annotations

import gzip
import json
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed

from app.modules import history
from app.modules.dataset.common import UsageError
from app.modules.dataset.compounds import COMPOUNDS, INDEX, LINKS
from app.modules.dataset.scales import SCALES
from app.modules.dataset.storage import connect
from app.modules.dataset.tables import read_table, table_bytes
from app.modules.review.facts import VERSION, sample_facts
from app.modules.review.report import page, summary
from app.modules.review.rules import RULES, Finding, check_sample, placeholders, shared_signals
from app.modules.review.scales import COLUMNS as SCALE_COLUMNS, corrections, with_measured
from app.modules.review.structures import Structure, structure_problems

BAGS = "standardised/index.csv"
FACTS = "review/facts.jsonl.gz"
FINDINGS = "review/findings.csv"
MEASURED = "review/measured.csv"
COLUMNS = ["level", "rule", "id", "source", "experiment", "value", "detail", "title", "fix"]
CHUNK = 100
THREADS = 48  # nearly all of the time goes into waiting for the bucket
ATTEMPTS = 3


def collect(bucket: str, chunk: list[tuple[str, bool, str]]) -> list[dict]:
    """Facts of some samples; runs in a process of its own."""
    s3 = connect(connect_timeout=8, read_timeout=12)  # a request that hangs is quicker sent again

    def one(job: tuple[str, bool, str]) -> dict:
        sid, bag, state = job
        for attempt in range(ATTEMPTS):
            try:
                return {**sample_facts(s3, bucket, sid, bag), "state": state}
            except Exception as e:  # one unreadable sample must not stop the review
                problem = f"{type(e).__name__}: {e}"[:200]
                time.sleep(attempt)
        return {"id": sid, "version": "", "state": "", "experiments": {}, "problems": [problem]}

    with ThreadPoolExecutor(THREADS) as pool:
        return list(pool.map(one, chunk))


COMPOUND_NUMBER = re.compile(r"[A-Z]{0,2}\d{1,2}[a-z]{0,2}'?")  # 4d, S5, 12a'; not a folder of the spectrometer such as 380


def load_facts(s3, bucket: str) -> dict[str, dict]:
    try:
        raw = s3.get_object(Bucket=bucket, Key=FACTS)["Body"].read()
    except s3.exceptions.NoSuchKey:
        return {}
    return {f["id"]: f for f in map(json.loads, gzip.decompress(raw).decode().splitlines())}


def save_facts(s3, bucket: str, facts: dict[str, dict]) -> None:
    text = "\n".join(json.dumps(facts[sid], ensure_ascii=False, separators=(",", ":")) for sid in sorted(facts))
    s3.put_object(Bucket=bucket, Key=FACTS, Body=gzip.compress(text.encode(), 6), ContentType="application/gzip")


def judge(facts: dict[str, dict], index: dict[str, dict], compounds: list[dict], links: list[dict]) -> list[Finding]:
    by_id = {c["compound_id"]: c for c in compounds}
    compounds_of: dict[str, set[str]] = {}
    sole = {}
    for x in links:
        if x["compound_id"]:
            compounds_of.setdefault(x["sample_id"], set()).add(by_id[x["compound_id"]].get("skeleton") or x["compound_id"])
            if x["compounds_in_sample"] == "1":
                sole[x["sample_id"]] = x["compound_id"]
    for sid in facts:  # numbers of one paper are different compounds, also before their structures are known
        paper, mark, number = index[sid].get("source_path", "").partition("#")
        if sid not in compounds_of and mark and paper.startswith("10.") and COMPOUND_NUMBER.fullmatch(number):
            compounds_of[sid] = {f"{paper}#{number}"}
    structures: dict[str, Structure] = {}
    found = []
    for sid, f in facts.items():
        cid = sole.get(sid)
        if cid in by_id and cid not in structures:
            structures[cid] = Structure(by_id[cid]["smiles"])
        found += check_sample(f, structures.get(cid))
    papers = {sid: {c.split("#")[0] for c in cs} for sid, cs in compounds_of.items()}
    for x in shared_signals(list(facts.values()), compounds_of):
        if x.rule == "same-signal-two-compounds":
            others = x.detail.rsplit(" in ", 1)[1].split()
            unnamed = [o for o in [x.id, *others] if any(c.startswith("10.") for c in compounds_of[o])]
            if unnamed and not any(papers[x.id] & papers[o] for o in others):
                x.rule = "same-signal-two-samples"  # numbers of two papers say nothing about the compound
        found.append(x)
    for c in compounds:
        found += [Finding(c["compound_id"], rule, detail) for rule, detail in structure_problems(c["smiles"], c["formula"])]
    for cid, ids in placeholders(links).items():
        found.append(Finding(cid, "placeholder", f"listed in {len(ids)} samples, never alone: {' '.join(ids)}", value=len(ids)))
    return found


def review(a, rules, s3=None) -> int:
    s3 = s3 or connect()
    index = {r["id"]: r for r in read_table(s3, a.bucket, INDEX)[0]}
    compounds, links = (read_table(s3, a.bucket, key)[0] for key in (COMPOUNDS, LINKS))
    bags = {r["id"]: r for r in read_table(s3, a.bucket, BAGS)[0]}
    if not index:
        raise UsageError(f"{INDEX} is missing or empty")
    clean = {sid: r for sid, r in index.items() if r["anonymised"] == "clean"}
    if unknown := set(a.ids) - set(clean):
        raise UsageError(f"no anonymised copy: {', '.join(sorted(unknown))}")
    if not (a.ids or a.source or a.all):
        raise UsageError("give sample ids, --source or --all")
    wanted = [sid for sid, r in clean.items() if a.all or sid in a.ids or r["source"] in (a.source or [])]
    state = {sid: f"{clean[sid]['anonymised_sha256']} {bags.get(sid, {}).get('manifest_sha256', '')}" for sid in clean}
    facts = {sid: f for sid, f in load_facts(s3, a.bucket).items() if sid in clean}
    todo = [sid for sid in wanted if a.force or facts.get(sid, {}).get("state") != state[sid] or facts[sid].get("version") != VERSION]
    print(f"{len(wanted)} samples, {len(todo)} to read", flush=True)
    chunks = [[(sid, sid in bags, state[sid]) for sid in todo[i:i + CHUNK]] for i in range(0, len(todo), CHUNK)]
    if chunks:
        with ProcessPoolExecutor(a.jobs or os.cpu_count()) as pool:
            for n, job in enumerate(as_completed([pool.submit(collect, a.bucket, c) for c in chunks]), 1):
                facts.update({f["id"]: f for f in job.result()})
                if n % 10 == 0:
                    print(f"{min(n * CHUNK, len(todo))} read", flush=True)
                if n % 80 == 0:
                    save_facts(s3, a.bucket, facts)
        save_facts(s3, a.bucket, facts)
    found = judge(facts, index, compounds, links)
    source = {**{sid: r["source"] for sid, r in index.items()}, **{c["compound_id"]: "compound table" for c in compounds}}
    order = {name: n for n, name in enumerate(RULES)}
    rank = {"error": 0, "warning": 1, "note": 2}
    found.sort(key=lambda x: (rank[RULES[x.rule].level], order[x.rule], source[x.id], x.id, x.experiment))
    rows = [{"level": RULES[x.rule].level, "rule": x.rule, "id": x.id, "source": source[x.id], "experiment": x.experiment,
             "value": "" if x.value is None else x.value, "detail": x.detail, "title": RULES[x.rule].title, "fix": RULES[x.rule].fix} for x in found]
    totals = summary(facts, found, source)
    scales = [row for sid in sorted(facts) for row in corrections(facts[sid], index[sid].get("note", ""))]
    scales = with_measured(scales, read_table(s3, a.bucket, MEASURED)[0], facts)
    disputed = [{"id": x.id, "experiment": name, "also_in": x.detail.rsplit(" in ", 1)[1]}
                for x in found if x.rule == "same-signal-two-compounds" for name in x.experiment.split(";")]
    corrected = read_table(s3, a.bucket, SCALES)[0]
    for key, body, kind in ((SCALES, table_bytes(scales, SCALE_COLUMNS), "text/csv; charset=utf-8"),
                            ("review/disputed.csv", table_bytes(disputed, ["id", "experiment", "also_in"]), "text/csv; charset=utf-8"),
                            (FINDINGS, table_bytes(rows, COLUMNS), "text/csv; charset=utf-8"),
                            ("review/summary.json", json.dumps(totals, indent=1).encode(), "application/json"),
                            ("review/report.html", page(totals).encode(), "text/html; charset=utf-8")):
        s3.put_object(Bucket=a.bucket, Key=key, Body=body, ContentType=kind)
    history.record_rows(s3, a.bucket, SCALES, corrected, read_table(s3, a.bucket, SCALES)[0])
    for rule in totals["rules"]:
        print(f"{rule['level']:8}{rule['ids']:6}  {rule['rule']}")
    print(f"{totals['samples']} samples reviewed, {totals['unreadable']} not readable. Results: review/ in the bucket")
    return 0
