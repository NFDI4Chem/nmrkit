"""Bring the samples of a repository into the dataset bucket, one at a time.

Each sample gets an id, its original and anonymised folders are uploaded, and its rows are merged into the
shared tables. Samples that the bucket's index already lists are skipped, so an import can be stopped and
started again, and it needs disk space only for the samples it is working on. Only measured spectra are
taken; a source has to mark samples with predicted or simulated ones.
"""

from __future__ import annotations

import argparse
import concurrent.futures as futures
import contextlib
import io
import json
import multiprocessing
import re
import shutil
import signal
import tempfile
from pathlib import Path

from app.modules import history
from app.modules.dataset import anonymise, registry
from app.modules.dataset.common import Blocked, UsageError, load_rules
from app.modules.dataset.small import not_small
from app.modules.dataset.sources import Sample, Source, load_source
from app.modules.dataset.storage import connect, local_files, md5, remote_files
from app.modules.dataset.tables import merge_corrections, merge_table, read_table

ORIGINAL, EVIDENCE, PUBLIC = "original/index.csv", "original/evidence.csv", "anonymised/index.csv"
MERGE_EVERY = 100  # samples between two updates of the shared tables, if --merge-every does not say otherwise
UPLOADS = 48  # files sent at the same time, of all samples together; each takes the storage about 0.2 s
REDO = ("blocked", "held")
NOT_SMALL = "NOT SMALL  "


def facts_of(sample: Sample) -> dict[str, str]:
    return {"original_name": sample.title, "compound_name": sample.name or sample.title, "cas": sample.cas,
            "smiles": sample.smiles, "inchi": sample.inchi, "inchikey": sample.inchikey, "formula": sample.formula,
            "licence": sample.licence, "credit": sample.credit, "doi": sample.doi, "version": sample.version,
            "extra_clues": sample.clues, "review": sample.review, "sharing": sample.sharing, "note": sample.note}


def prepare(home: Path, source: str, sample: Sample, sid: str, rules_path: str) -> str:
    """Give a fetched sample its id and build the anonymised copy, in a small dataset of its own. Runs in a process."""
    left_out = json.loads((home / "left_out.json").read_text(encoding="utf-8"))
    registry.register(home, home / "received", source, sample.path, facts_of(sample), stated=True, sid=sid, left_out=left_out)
    shutil.rmtree(home / "received")
    if sample.hold:
        registry.update_row(home, sid, anonymised="held", note=sample.hold)
        return f"{sid}  held: {sample.hold}"
    said = build(home, sid, rules_path)
    if solvent_differs(home, sample.solvent):
        write_corrections(home, source, {sid: {"solvent": sample.solvent}})
        said = build(home, sid, rules_path)
    return said


def solvent_differs(home: Path, stated: str) -> bool:
    """Whether the finished copy names another solvent than the source, as when a parameter set was reused."""
    rows = registry.read_csv(home / PUBLIC)
    return bool(stated and rows) and rows[0]["solvent"] != stated


def corrections_key(source: str) -> str:
    return f"original/_sources/{source}/corrections.json"


def write_corrections(home: Path, source: str, samples: dict[str, dict]) -> None:
    path = home / corrections_key(source)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"samples": samples}, indent=1, ensure_ascii=False), encoding="utf-8")


def build(home: Path, sid: str, rules_path: str) -> str:
    said = io.StringIO()
    with contextlib.redirect_stdout(said):
        anonymise.run(argparse.Namespace(root=str(home), ids=[sid], all=False, force=True, with_formula=False), load_rules(Path(rules_path)))
    return "\n".join(said.getvalue().splitlines()[:-1])


def upload(s3, pool, bucket: str, home: Path, sid: str) -> None:
    """Copy the sample's two folders. What an earlier build left in its anonymised folder is removed."""
    folder = f"anonymised/{sid}/"
    local = {k: p for k, p in local_files(home, "").items() if k.startswith((f"original/{sid}/", folder))}

    def listed() -> dict[str, tuple[int, str]]:
        return {**remote_files(s3, bucket, f"original/{sid}/"), **remote_files(s3, bucket, folder)}

    def put(key: str) -> None:
        with open(local[key], "rb") as f:
            s3.put_object(Bucket=bucket, Key=key, Body=f)

    before = listed()
    list(pool.map(put, local))
    there = listed()
    for key in [k for k in there if k.startswith(folder) and k not in local]:
        s3.delete_object(Bucket=bucket, Key=key)
    wrong = [k for k, p in local.items() if there.get(k) != (p.stat().st_size, md5(p))]
    if wrong:
        raise OSError(f"{len(wrong)} files did not arrive intact")
    after = {k: v for k, v in there.items() if not k.startswith(folder) or k in local}
    for changed in (f"original/{sid}/", folder):
        history.record_files(s3, bucket, sid, changed, before, after)


class Import:
    def __init__(self, a, s3) -> None:
        self.root, self.bucket, self.rules, self.s3 = Path(a.root), a.bucket, str(a.rules), s3
        self.merge_every = getattr(a, "merge_every", None) or MERGE_EVERY
        self.pending = self.root / "pending"  # rows of uploaded samples that are not in the shared tables yet
        self.pending.mkdir(parents=True, exist_ok=True)
        self.counts: dict[str, int] = {}
        self.uploads = futures.ThreadPoolExecutor(UPLOADS)
        self.stopped = False

    def stop(self, *_) -> None:
        """Ctrl-C: start nothing new, so that no sample is left half uploaded."""
        self.stopped = True
        print("stopping after the samples in progress", flush=True)

    def merge(self) -> None:
        """Bring the rows of uploaded samples into the shared tables."""
        files = sorted(self.pending.glob("N*.json"))
        if not files:
            return
        tables = [json.loads(f.read_text(encoding="utf-8")) for f in files]
        ids = {f.stem for f in files}
        for source in {row["source"] for t in tables for row in t[ORIGINAL]}:
            merge_corrections(self.s3, self.bucket, source, {k: v for t in tables for k, v in t.get("corrections", {}).items()
                                                             if t[ORIGINAL][0]["source"] == source})
        for key, columns in ((PUBLIC, anonymise.PUBLIC_COLUMNS), (EVIDENCE, registry.EVIDENCE_COLUMNS), (ORIGINAL, registry.INDEX_COLUMNS)):
            merge_table(self.s3, self.bucket, key, [row for t in tables for row in t[key]], ids, columns)
        for f in files:
            f.unlink()
        print(f"{len(ids)} samples written to the tables of {self.bucket}", flush=True)

    def finish(self, home: Path, sid: str, said: str) -> None:
        upload(self.s3, self.uploads, self.bucket, home, sid)
        rows = {key: registry.read_csv(home / key) for key in (ORIGINAL, EVIDENCE, PUBLIC)}
        fixes = home / corrections_key(rows[ORIGINAL][0]["source"])
        if fixes.is_file():
            rows["corrections"] = json.loads(fixes.read_text(encoding="utf-8"))["samples"]
        waiting = self.pending / f"{sid}.tmp"
        waiting.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
        waiting.rename(self.pending / f"{sid}.json")
        state = rows[ORIGINAL][0]["anonymised"]
        self.counts[state] = self.counts.get(state, 0) + 1
        print(said, flush=True)

    def all(self, tasks, start, workers: int) -> int:
        """Run `start(processes, task)` for every task, a few at a time; a failed sample does not stop the others."""
        failed = 0
        signal.signal(signal.SIGINT, self.stop)
        context = multiprocessing.get_context("spawn")
        with futures.ProcessPoolExecutor(
                workers, context, signal.signal, (signal.SIGINT, signal.SIG_IGN)) as processes, futures.ThreadPoolExecutor(workers * 2) as threads:
            running: dict = {}
            done = 0
            tasks = iter(tasks)
            more = True
            while more or running:
                while more and len(running) < workers * 2:
                    task = None if self.stopped else next(tasks, None)
                    if task is None:
                        more = False
                    else:
                        running[threads.submit(start, processes, task)] = task
                ready, _ = futures.wait(running, return_when=futures.FIRST_COMPLETED)
                for job in ready:
                    task = running.pop(job)
                    if error := job.exception():
                        failed += 1
                        print(f"FAILED  {getattr(task, 'path', None) or task['id']}: {type(error).__name__}: {error}", flush=True)
                    done += 1
                    if done % self.merge_every == 0:
                        self.merge()
        self.merge()
        print(", ".join(f"{n} {state}" for state, n in sorted(self.counts.items())) + f"{', ' if self.counts else ''}{failed} failed")
        return 1 if failed else 0


def run_import(a, rules, s3=None, source: Source | None = None) -> int:
    """Import what the bucket does not have yet."""
    work = Import(a, s3 or connect())
    source = source or load_source(a.source, a.cache)
    if part := getattr(a, "part", None):
        if not (m := re.fullmatch(r"([1-9]\d*)/([1-9]\d*)", part)) or int(m[1]) > int(m[2]) or not hasattr(source, "papers"):
            raise UsageError("--part takes K/N, such as 1/4, and works for journals only")
        source.part = int(m[1]), int(m[2])
    if since := getattr(a, "since", None):
        if not hasattr(source, "papers") or not re.fullmatch(r"\d{4}-\d\d-\d\d", since):
            raise UsageError("--since takes a date such as 2027-01-31, and works for journals only")
        source.since = since
    work.merge()  # left from an interrupted run
    rows, _, _ = read_table(work.s3, work.bucket, ORIGINAL)
    source.versions = frozenset(r.get("version") or "" for r in rows if r["source"] == source.name) - {""}
    known = {r["source_path"]: r for r in rows if r["source"] == source.name}
    taken = {r["id"] for r in rows}

    skipped: list[str] = []
    small = getattr(a, "small", False)

    def too_large(sample: Sample) -> bool:
        reason = not_small(sample, source.names_compounds) if small else ""
        if reason:
            print(f"{NOT_SMALL}{sample.path}: {reason}", flush=True)
        return bool(reason)

    def wanted():
        count = 0
        for sample in source.samples(set(known)):
            if a.only and sample.path not in a.only:
                continue
            if sample.kind != "measured":
                skipped.append(sample.path)
                continue
            old = known.get(sample.path)
            if old:
                if (old.get("version") or "") != sample.version:
                    print(f"{old['id']}  CHANGED at the source since it was imported: {sample.path}")
                continue
            if too_large(sample):
                continue
            if a.limit and count >= a.limit:
                return
            count += 1
            yield sample

    def one(processes, sample: Sample) -> None:
        sid = registry.new_id(taken)
        with tempfile.TemporaryDirectory(prefix="import-", dir=work.root) as folder:
            home = Path(folder)
            (home / "received").mkdir()
            try:
                left_out = source.fetch(sample, home / "received")
            except Blocked as e:
                work.counts["without usable files"] = work.counts.get("without usable files", 0) + 1
                print(f"SKIPPED  {sample.path}: {e}", flush=True)
                return
            if too_large(sample):  # some sources describe a sample only now
                return
            (home / "left_out.json").write_text(json.dumps(left_out or []), encoding="utf-8")
            said = processes.submit(prepare, home, source.name, sample, sid, work.rules).result()
            work.finish(home, sid, said)

    code = work.all(wanted(), one, a.workers)
    if skipped:
        print(f"{len(skipped)} left out because their spectra are not measured")
    return code


def rebuild(a, rules, s3=None) -> int:
    """Build anonymised copies again from the originals in the bucket."""
    work = Import(a, s3 or connect())
    work.merge()
    rows, _, _ = read_table(work.s3, work.bucket, ORIGINAL)
    evidence, _, _ = read_table(work.s3, work.bucket, EVIDENCE)
    unknown = set(a.ids) - {r["id"] for r in rows}
    if unknown:
        raise UsageError(f"unknown id: {', '.join(sorted(unknown))}")
    if a.ids:
        chosen = [r for r in rows if r["id"] in a.ids]
    elif a.source:
        chosen = [r for r in rows if r["source"] == a.source and (
            r["anonymised"] in REDO if a.blocked else r["anonymised"] != "held" and r["rules_version"] != rules["version"])]
    else:
        raise UsageError("give ids, or --source")
    corrections: dict[str, dict] = {}
    for key in remote_files(work.s3, work.bucket, "original/_sources/"):
        if key.endswith("/corrections.json"):
            corrections |= json.loads(work.s3.get_object(Bucket=work.bucket, Key=key)["Body"].read())["samples"]

    def one(processes, row: dict) -> None:
        sid = row["id"]
        with tempfile.TemporaryDirectory(prefix="rebuild-", dir=work.root) as folder:
            home = Path(folder)
            for key in remote_files(work.s3, work.bucket, f"original/{sid}/"):
                (home / key).parent.mkdir(parents=True, exist_ok=True)
                work.s3.download_file(work.bucket, key, str(home / key))
            registry.write_csv(home / ORIGINAL, [row], registry.INDEX_COLUMNS)
            registry.write_csv(home / EVIDENCE, [r for r in evidence if r["id"] == sid], registry.EVIDENCE_COLUMNS)
            if sid in corrections:
                write_corrections(home, row["source"], {sid: corrections[sid]})
            work.finish(home, sid, processes.submit(build, home, sid, work.rules).result())

    return work.all(chosen, one, a.workers)
