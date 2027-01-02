"""Look for new data at the sources once a day, and bring it into the dataset bucket with all that follows.

Made to be started by cron, see ops/daily-import/. One run does this:

1. Stops if another run is still going, or if the storage or the disk is nearly full.
2. Imports what is new at the sources in AUTOMATIC: samples that are not in the index yet. Only small molecules, see
   small.py; the others go to the list of step 3.
3. Lists what is new at the sources in LOOK_FIRST and on Zenodo, without importing it: somebody has to see first whether
   it is raw data of small molecules, and how the authors sorted it. The list is imports/waiting.csv in the bucket.
4. Finds the structures of the new journal samples, updates the compound table and builds the new bags.
5. Checks that every new sample has arrived, and writes a report.

Each step is a command of its own, in a process of its own, so a failure does not stop the others. What a run leaves
undone, the next one does. Nothing that is in the dataset already is replaced or deleted.

  imports/latest.json         the report of the last run; `status` is ok, attention or failed
  imports/reports/<day>.json  the reports of all runs
  imports/state.json          up to which day each source was looked at, and which ones are paused
  imports/waiting.csv         new data that wait for a look

A source that suddenly has very many new samples is paused, because most likely it changed its addresses and the
samples are there already. Look at the report, then run with --resume.
"""

from __future__ import annotations

import datetime as dt
import fcntl
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import urllib.parse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from app.modules.dataset.bags import WITHOUT_BAG
from app.modules.dataset.common import JCAMP_EXT, UsageError
from app.modules.dataset.compounds import LINKS
from app.modules.dataset.importer import NOT_SMALL, ORIGINAL
from app.modules.dataset.small import LARGEST, heaviest
from app.modules.dataset.sources import SOURCES, load_source
from app.modules.dataset.sources import acs, zenodo
from app.modules.dataset.sources.sifolders import roots_of
from app.modules.dataset.storage import connect, remote_files
from app.modules.dataset.tables import read_table, table_bytes

CODE = Path(__file__).resolve().parents[3]  # where `python -m app.cli` works
JOURNALS = ("acs-joc", "acs-orglett")
AUTOMATIC = ("nmrxiv", "chemotion", *JOURNALS)
LOOK_FIRST = tuple(sorted(s for s in SOURCES if s.startswith("acs-") and s not in JOURNALS))
BAGS = "standardised/index.csv"
STATE, LATEST, WAITING = "imports/state.json", "imports/latest.json", "imports/waiting.csv"
WAITING_COLUMNS = ["source", "address", "title", "published", "experiments", "found"]
MOST = 1000  # new samples of one source in one run
STORAGE_FREE = 300e9  # bytes that the storage must have left, for it is shared with others
DISK_FREE = 30e9
OVERLAP = 3  # days looked at twice, because a source can list something late
MATCH_DAYS, BAG_DAYS = 3, 14  # how long a sample without a structure or a bag is tried again
STOPPING = 900  # seconds that a step has for finishing its samples when it is told to stop
LOGS = 90  # kept
ZENODO = 'NMR AND (raw OR FID OR Bruker OR JEOL OR Varian OR JCAMP) AND resource_type.type:dataset AND created:[{} TO *]'


def today() -> dt.date:
    return dt.datetime.now(dt.timezone.utc).date()


def read_json(s3, bucket: str, key: str) -> dict:
    try:
        return json.loads(s3.get_object(Bucket=bucket, Key=key)["Body"].read())
    except s3.exceptions.NoSuchKey:
        return {}


def write_json(s3, bucket: str, key: str, content: dict) -> None:
    s3.put_object(Bucket=bucket, Key=key, Body=json.dumps(content, indent=1, ensure_ascii=False).encode(), ContentType="application/json")


def storage_free(s3) -> float | None:
    """Bytes left in the storage account, whose limit holds for all its buckets together. None if the storage does not say."""
    used, limit = 0, 0
    try:
        for bucket in s3.list_buckets()["Buckets"]:
            said = s3.head_bucket(Bucket=bucket["Name"])["ResponseMetadata"]["HTTPHeaders"]
            used += int(said["x-rgw-bytes-used"])
            limit = int(said["x-rgw-quota-user-size"])
    except Exception:  # a key for one bucket only, or another kind of storage
        return None
    return limit - used if limit > 0 else None


class Steps:
    """Runs commands one after the other, each with its output in the log, and remembers how they ended."""

    def __init__(self, a, log: Path) -> None:
        self.a, self.log, self.results = a, log, []
        self.until = time.monotonic() + a.hours * 3600
        self.child: subprocess.Popen | None = None
        self.stopped = False

    def stop(self, *_) -> None:
        """When the machine shuts down. An import that is killed leaves folders without a row in the index, so it may finish its samples."""
        self.stopped = True
        if self.child:
            self.child.send_signal(signal.SIGINT)

    def run(self, name: str, *command: str) -> bool:
        """Whether the command did all it should."""
        left = self.until - time.monotonic()
        if self.stopped or left <= 0:
            self.results.append({"step": name, "result": "not started, no time left"})
            return False
        began = time.monotonic()
        with open(self.log, "ab") as out:
            out.write(f"\n== {name}: {' '.join(command)}\n".encode())
            out.flush()
            start = out.tell()
            self.child = subprocess.Popen([sys.executable, "-m", "app.cli", "dataset", *command, "--by", "daily import", "--why", "new data at the source"],
                                          stdout=out, stderr=subprocess.STDOUT, start_new_session=True, cwd=CODE,
                                          env={**os.environ, "TMPDIR": str(self.a.root / "tmp")})
            late = False
            try:
                code = self.child.wait(left)
            except subprocess.TimeoutExpired:
                late = True
                self.child.send_signal(signal.SIGINT)
                try:
                    code = self.child.wait(STOPPING)
                except subprocess.TimeoutExpired:
                    os.killpg(self.child.pid, signal.SIGKILL)
                    code = self.child.wait()
            self.child = None
        with open(self.log, "rb") as f:
            f.seek(start)
            lines = f.read().decode("utf-8", "replace").splitlines()
        good = code == 0 and not late and not self.stopped
        result = {"step": name, "result": "ok" if good else "stopped early" if late or self.stopped else "failed",
                  "minutes": round((time.monotonic() - began) / 60, 1), "last_line": next((x for x in reversed(lines) if x.strip()), "")[:300]}
        if failed := [x[:300] for x in lines if "FAILED" in x]:
            result |= {"failed": len(failed), "examples": failed[:10]}
        if large := [x.removeprefix(NOT_SMALL) for x in lines if x.startswith(NOT_SMALL)]:
            result["not_small"] = large
        self.results.append(result)
        print(f"{name}: {result['result']}, {result['last_line']}", flush=True)
        return good


def clear(root: Path) -> None:
    """Remove the temporary folders of a run that was killed. Rows of finished samples, in pending/, stay and are merged by the next import."""
    shutil.rmtree(root / "tmp", ignore_errors=True)
    (root / "tmp").mkdir()
    for folder in [*(root / "work").glob("*/import-*"), *(root / "work" / "bags").glob("bag-*"), *(root / "cache").glob("acs-*-*")]:
        shutil.rmtree(folder, ignore_errors=True)


def since(state: dict, source: str, rows: list[dict]) -> str:
    """The day from which a source is looked at: some days before the last complete look, or before its last import."""
    last = state.get("looked", {}).get(source) or max((r["added"][:10] for r in rows if r["source"] == source), default=today().isoformat())
    return (dt.date.fromisoformat(last) - dt.timedelta(days=OVERLAP)).isoformat()


def new_papers(name: str, start: str, known: set[str], cache: Path) -> list[dict]:
    """Papers of a journal with raw NMR data that are not in the dataset."""
    source = load_source(name, cache)
    source.since = start
    found = []
    for doi, items in source.papers():
        if doi in known:
            continue
        about = [source.item(i) for i in items]
        zips = [f for i in about for f in i["files"] if acs.is_zip(f)]
        names = [n for f in zips for n in source.noted("contents", f"{f['id']}-{f['computed_md5']}", lambda f=f: acs.names_in(f))]
        spectra = len(roots_of(names)) or ("not known, packed twice" if any(n.lower().endswith(acs.ARCHIVES) for n in names) else 0)
        if spectra:
            found.append({"source": name, "address": doi, "title": acs.plain(about[0]["title"]), "published": items[0]["published_date"][:10],
                          "experiments": spectra})
    return found


def new_records(start: str, known: set[str]) -> list[dict]:
    """Records on Zenodo that speak of raw NMR data and have files that could hold some."""
    refused = json.loads(zenodo.RECORDS.read_text(encoding="utf-8"))["left_out"]
    found, page = [], 1
    while True:
        query = urllib.parse.urlencode({"q": ZENODO.format(start), "size": 25, "page": page, "sort": "mostrecent"})
        hits = zenodo.get_json(f"{zenodo.API.rstrip('/')}?{query}")["hits"]
        for hit in hits["hits"]:
            names = [f["key"].lower() for f in hit.get("files") or []]
            if str(hit["id"]) not in known and str(hit["id"]) not in refused and any(n.endswith((".zip", ".jdf", *JCAMP_EXT)) for n in names):
                found.append({"source": "zenodo", "address": f"https://zenodo.org/records/{hit['id']}", "title": acs.plain(hit["metadata"]["title"]),
                              "published": hit["metadata"].get("publication_date", ""), "experiments": ""})
        if page * 25 >= hits["total"] or not hits["hits"]:
            return found
        page += 1


def known_addresses(rows: list[dict], source: str) -> set[str]:
    """Papers by DOI, and Zenodo's records by number, that the dataset has samples of. Some came in under another journal's source."""
    if source == "zenodo":
        return {r["source_path"].split("/")[0] for r in rows if r["source"] == "zenodo"} | {
            m[1] for r in rows if (m := re.search(r"zenodo\.(\d+)", r["source_path"] + " " + r["doi"]))}
    return {r[k] for r in rows if r["source"] == source for k in ("doi", "source_path")}


def look(rows: list[dict], state: dict, cache: Path) -> tuple[list[dict], list[str], list[str]]:
    """What is new at the sources that are not imported by themselves; the sources that were read, and those that could not be."""
    def one(name: str) -> list[dict]:
        start, known = since(state, name, rows), known_addresses(rows, name)
        return new_records(start, known) if name == "zenodo" else new_papers(name, start, known, cache)

    found, done, failed = [], [], []
    with ThreadPoolExecutor(4) as pool:
        jobs = {name: pool.submit(one, name) for name in (*LOOK_FIRST, "zenodo")}
        for name, job in jobs.items():
            if e := job.exception():  # one source must not stop the others
                failed.append(f"{name}: {type(e).__name__}: {e}"[:300])
            else:
                found += job.result()
                done.append(name)
    return found, done, failed


def still_waiting(old: list[dict], found: list[dict], rows: list[dict]) -> list[dict]:
    """The list without what was imported in the meantime, and with what is new."""
    day, table = today().isoformat(), {r["address"]: r for r in old}
    for row in found:
        table[row["address"]] = {**row, "found": table.get(row["address"], {}).get("found") or day}
    there = {s: known_addresses(rows, s) for s in {r["source"] for r in table.values()}}
    refused = json.loads(zenodo.RECORDS.read_text(encoding="utf-8"))["left_out"]
    short = {address: address.removeprefix("https://zenodo.org/records/") for address in table}
    return [r for address, r in table.items() if short[address] not in there[r["source"]] and short[address] not in refused]


def recent(rows: list[dict], started: str, days: int) -> list[dict]:
    """Samples of the last days, but none that were there before the first daily run: those were dealt with by hand."""
    first = max(started, (today() - dt.timedelta(days=days)).isoformat())
    return [r for r in rows if r["added"][:10] >= first]


def missing_files(s3, bucket: str, rows: list[dict]) -> list[str]:
    """New samples whose folders are not in the bucket as the index says."""
    wrong = []
    for r in rows:
        folders = ["original", *(["anonymised"] if r["anonymised"] == "clean" else [])]
        if not all(remote_files(s3, bucket, f"{folder}/{r['id']}/") for folder in folders):
            wrong.append(r["id"])
    return wrong


def check(a, s3) -> int:
    """Show what a run would find."""
    rows, state = read_table(s3, a.bucket, ORIGINAL)[0], read_json(s3, a.bucket, STATE)
    cache = a.root / "cache"
    for name in a.sources:
        source = load_source(name, cache)
        if name in JOURNALS:
            new = [f"{p['address']}  {p['experiments']} experiments  {p['title']}"
                   for p in new_papers(name, since(state, name, rows), known_addresses(rows, name), cache)]
        else:
            known = {r["source_path"] for r in rows if r["source"] == name}
            new = [s.path for s in source.samples(known) if s.path not in known]
        print(f"{name}: {len(new)} new", *new[:20], sep="\n  ", flush=True)
    found, _, failed = look(rows, state, cache)
    print(f"to look at first: {len(found)}", *(f"{r['source']}  {r['address']}  {r['experiments']}  {r['title']}" for r in found), *failed, sep="\n  ")
    return 1 if failed else 0


def run(a, rules, s3=None, steps=None) -> int:
    s3 = s3 or connect()
    a.root = a.root.resolve()
    a.root.mkdir(parents=True, exist_ok=True)
    if a.check:
        return check(a, s3)
    lock = open(a.root / "lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise UsageError("another daily run is still going") from None
    began = dt.datetime.now(dt.timezone.utc)
    (a.root / "logs").mkdir(exist_ok=True)
    log = a.root / "logs" / f"{began:%Y-%m-%dT%H%M%S}.log"
    for old in sorted((a.root / "logs").glob("*.log"))[:-LOGS]:
        old.unlink()
    clear(a.root)
    steps = steps or Steps(a, log)
    signal.signal(signal.SIGTERM, steps.stop)
    signal.signal(signal.SIGINT, steps.stop)
    report = {"started": began.isoformat(timespec="seconds"), "status": "failed", "problems": ["the run broke off"]}
    try:
        work(a, s3, steps, report)
    except Exception as e:
        report["problems"] = [f"{type(e).__name__}: {e}"[:500]]
        raise
    finally:
        report |= {"finished": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "steps": steps.results, "log": log.name}
        write_json(s3, a.bucket, f"imports/reports/{began:%Y-%m-%dT%H%M%S}.json", report)
        write_json(s3, a.bucket, LATEST, report)
        print(json.dumps({k: v for k, v in report.items() if k != "steps"}, indent=1, ensure_ascii=False), flush=True)
    return 0 if report["status"] == "ok" else 1


def work(a, s3, steps, report: dict) -> None:
    problems: list[str] = []
    state = read_json(s3, a.bucket, STATE)
    state.setdefault("started", today().isoformat())
    looked, paused = state.setdefault("looked", {}), state.setdefault("paused", {})
    for name in a.resume:
        paused.pop(name, None)

    free, disk = storage_free(s3), shutil.disk_usage(a.root).free
    report["storage_free_gb"], report["disk_free_gb"] = free and round(free / 1e9), round(disk / 1e9)
    if free is not None and free < STORAGE_FREE or disk < DISK_FREE:
        report["problems"] = [f"nothing imported: {report['storage_free_gb']} GB left in the storage, {report['disk_free_gb']} GB on the disk"]
        return
    if free is None:
        problems.append("the storage does not say how much room is left")

    before = read_table(s3, a.bucket, ORIGINAL)[0]
    had = {r["id"] for r in before}
    if not before:
        raise UsageError(f"{a.bucket} has no {ORIGINAL}")
    day, cache = today().isoformat(), a.root / "cache"
    for name in a.sources:
        if name in paused:
            problems.append(f"{name} is paused since {paused[name]}: look whether its new samples are really new, then run with --resume {name}")
            continue
        command = ["import", name, "--bucket", a.bucket, "--root", str(a.root / "work" / name), "--cache", str(cache), "--workers", str(a.jobs),
                   "--limit", str(a.most + 1), "--small"]
        if name in JOURNALS:
            command += ["--since", since(state, name, before)]
        good = steps.run(f"import {name}", *command)
        count = sum(r["source"] == name and r["id"] not in had for r in read_table(s3, a.bucket, ORIGINAL)[0])
        if count > a.most:
            paused[name] = day
            problems.append(f"{name} had more than {a.most} new samples and is paused")
        elif good:
            looked[name] = day
        write_json(s3, a.bucket, STATE, state)

    rows = read_table(s3, a.bucket, ORIGINAL)[0]
    found, done, failed = look(rows, state, cache)
    problems += failed
    large = [{"source": s["step"].removeprefix("import "), "address": path, "title": f"not a small molecule: {why}", "published": "", "experiments": ""}
             for s in steps.results for path, _, why in (x.rpartition(": ") for x in s.get("not_small", []))]
    found += large
    waiting = still_waiting(read_table(s3, a.bucket, WAITING)[0], found, rows)
    s3.put_object(Bucket=a.bucket, Key=WAITING, Body=table_bytes(waiting, WAITING_COLUMNS), ContentType="text/csv; charset=utf-8")
    looked |= dict.fromkeys(done, day)
    write_json(s3, a.bucket, STATE, state)

    matched = False
    for name in JOURNALS:
        papers = sorted({r["doi"] for r in recent(rows, state["started"], MATCH_DAYS) if r["source"] == name and acs.label_of(r)})
        if papers:
            matched = True
            steps.run(f"match {name}", "match", name, "--bucket", a.bucket, "--cache", str(cache), "--workers", str(a.jobs), "--papers", *papers)
    linked = {r["sample_id"] for r in read_table(s3, a.bucket, LINKS)[0]}
    if matched or any(r["id"] not in linked for r in rows if r["anonymised"] != "withheld"):
        steps.run("compounds", "compounds", "--bucket", a.bucket)

    rows = read_table(s3, a.bucket, ORIGINAL)[0]
    new = [r for r in rows if r["id"] not in had]
    bagged = {r["id"] for r in read_table(s3, a.bucket, BAGS)[0]}
    without = [r["id"] for r in recent(rows, state["started"], BAG_DAYS) if r["anonymised"] not in WITHOUT_BAG and r["id"] not in bagged]
    if without:
        steps.run("bags", "bag-bucket", a.bucket, *without, "--root", str(a.root / "work" / "bags"), "--jobs", str(a.jobs))
        bagged = {r["id"] for r in read_table(s3, a.bucket, BAGS)[0]}

    if large_ones := [r["id"] for r in new if heaviest(r["smiles"]) > LARGEST]:  # the structure was found only after the import
        problems.append(f"over {LARGEST} g/mol, look whether they may stay: {', '.join(large_ones)}")
    if wrong := missing_files(s3, a.bucket, new):
        problems.append(f"files missing in the bucket: {', '.join(wrong)}")
    problems += [f"{s['step']}: {s['result']}, {s.get('last_line', '')}" for s in steps.results if s["result"] != "ok"]
    report.update(
        status="attention" if problems else "ok", problems=problems,
        new={"samples": len(new), "by_source": Counter(r["source"] for r in new), "anonymised": Counter(r["anonymised"] or "not built" for r in new),
             "with_structure": sum(bool(r["inchikey"]) for r in new), "with_bag": sum(r["id"] in bagged for r in new), "ids": [r["id"] for r in new]},
        not_small=len(large),
        waiting={"all": len(waiting), "new": sum(r["found"] == day for r in waiting)})
