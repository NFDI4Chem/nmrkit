"""The history of each sample: who changed what, when, why, and with which code.

Each sample has a file of its own, history/<sample id>.jsonl, with one line per change. Lines are only ever
added. What people say about a compound is in history/<compound id>.jsonl. The files name compounds, so
they must never be copied to anonymised/.

The commands and the browser record what they change. `dataset history --catch-up` finds the rest: it
compares the tables with those of its last run and writes down each change that no line explains.
"""

from __future__ import annotations

import csv
import datetime as dt
import getpass
import gzip
import io
import json
import os
import random
import re
import secrets
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PREFIX = "history/"
SNAPSHOTS = PREFIX + "_tables/"
DATASET = "_dataset"  # changes that belong to no single sample
ID = re.compile(r"^[NC][0-9A-Z]{8}$")
ATTEMPTS = 40
WORKERS = 32
# The tables with facts about samples, and the column with the sample's id. Their checksums also stand for the files.
TABLES = {"original/index.csv": "id", "original/evidence.csv": "id", "original/compound-samples.csv": "sample_id",
          "anonymised/index.csv": "id", "standardised/index.csv": "id", "review/scales.csv": "id"}
MANY_ROWS = {"original/evidence.csv", "original/compound-samples.csv", "review/scales.csv"}  # several rows per sample

_context: dict[str, str] = {}


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds")


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", "-C", str(Path(__file__).parent), *args], capture_output=True, text=True, timeout=10, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def code_version() -> str:
    """The commit, with a mark if files were changed since. A server without git says it in NMRKIT_COMMIT."""
    commit = _git("rev-parse", "--short=12", "HEAD")
    if not commit:
        return os.environ.get("NMRKIT_COMMIT", "unknown")
    return commit + ("+changes" if _git("status", "--porcelain", "--untracked-files=no") else "")


def begin(command: str = "", by: str = "", why: str = "") -> None:
    """Say once what the following changes have in common."""
    _context.clear()
    _context.update({"by": by or os.environ.get("DATASET_AUTHOR") or _git("config", "user.name") or getpass.getuser(), "why": why,
                     "command": command, "code": code_version(), "run": secrets.token_hex(4)})


def event(what: str, where: str, **details) -> dict:
    if not _context:
        begin()
    return {k: v for k, v in {"at": now(), "what": what, "where": where, **_context, **details}.items() if v or k == "where"}


def lines_of(data: bytes) -> list[dict]:
    return [json.loads(line) for line in data.decode().splitlines() if line.strip()]


def as_lines(events: list[dict]) -> bytes:
    return "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in events).encode()


def key_of(name: str) -> str:
    return f"{PREFIX}{name if ID.match(name) else DATASET}.jsonl"


def _load(s3, bucket: str, name: str) -> tuple[bytes, str]:
    try:
        answer = s3.get_object(Bucket=bucket, Key=key_of(name))
    except s3.exceptions.NoSuchKey:
        return b"", ""
    return answer["Body"].read(), answer["ETag"].strip('"')


def read(s3, bucket: str, name: str) -> list[dict]:
    return sorted(lines_of(_load(s3, bucket, name)[0]), key=lambda e: e["at"])


def append(s3, bucket: str, name: str, events: list[dict], unless=None) -> bool:
    """Add lines to one history. The bucket accepts them only if nobody else wrote in between.

    `unless` is given the lines that are there and says which of the new ones are not needed.
    """
    from botocore.exceptions import ClientError

    for attempt in range(ATTEMPTS):
        old, etag = _load(s3, bucket, name)
        new = [e for e in events if not unless(e, lines_of(old))] if unless and old else events
        if not new:
            return False
        condition = {"IfMatch": etag} if etag else {"IfNoneMatch": "*"}  # Ceph wants the ETag without quotes
        try:
            s3.put_object(Bucket=bucket, Key=key_of(name), Body=old + as_lines(new), ContentType="application/x-ndjson", **condition)
            return True
        except ClientError as e:
            if e.response["ResponseMetadata"]["HTTPStatusCode"] not in {409, 412}:
                raise
        time.sleep(random.uniform(0.1, 0.5) * min(attempt + 1, 10))
    raise OSError(f"{key_of(name)} is being changed by others all the time")


def record(s3, bucket: str, events: dict[str, list[dict]], unless=None) -> int:
    """Add lines to the histories of several samples. Returns how many got one."""
    if len(events) < 2:
        return sum(append(s3, bucket, name, lines, unless) for name, lines in events.items())
    with ThreadPoolExecutor(WORKERS) as pool:
        return sum(pool.map(lambda item: append(s3, bucket, item[0], item[1], unless), events.items()))


# ---- What changed in tables ----

def _full(row: dict) -> dict:
    """A row as it is in the file, without its empty columns: an empty column and none are the same."""
    return {k: str(v) for k, v in row.items() if k and v is not None and v != ""}


def by_id(rows: list[dict], id_column: str, ids: set[str] | None = None) -> dict[str, list[dict]]:
    found: dict[str, list[dict]] = {}
    for row in rows:
        if ids is None or row[id_column] in ids:
            found.setdefault(row[id_column], []).append(_full(row))
    return found


def difference(old: list[dict], new: list[dict], many: bool) -> dict:
    """What changed in the rows of one sample: [old, new] for each column, or the rows that went and came."""
    if not many and len(old) < 2 and len(new) < 2:
        a, b = (old or [{}])[0], (new or [{}])[0]
        values = {k: [a.get(k, ""), b.get(k, "")] for k in dict.fromkeys([*a, *b]) if a.get(k, "") != b.get(k, "")}
        return {"values": values} if values else {}
    gone, came = [r for r in old if r not in new], [r for r in new if r not in old]
    return {**({"rows_removed": gone} if gone else {}), **({"rows_added": came} if came else {})}


def replay(rows: list[dict], line: dict) -> list[dict]:
    """The rows of a sample after the change that a line describes."""
    if "values" in line:
        row = _full({**(rows or [{}])[0], **{k: pair[1] for k, pair in line["values"].items()}})
        return [row] if row else []
    rows = [r for r in rows if r not in line.get("rows_removed", [])]
    return rows + [r for r in line.get("rows_added", []) if r not in rows]


def record_rows(s3, bucket: str, key: str, before: list[dict], after: list[dict], ids: set[str] | None = None, **details) -> int:
    """Record how the rows of a table changed, for each sample. Call it when the table is written."""
    if key not in TABLES:
        return 0
    old, new = by_id(before, TABLES[key], ids), by_id(after, TABLES[key], ids)
    events = {}
    for sid in {*old, *new}:
        was, now_is = old.get(sid, []), new.get(sid, [])
        if change := difference(was, now_is, key in MANY_ROWS):
            what = "entry added" if not was else "entry removed" if not now_is else "entry changed"
            events[sid] = [event(what, key, **change, **details)]
    return record(s3, bucket, events)


# ---- What changed in files ----

def file_changes(before: dict[str, tuple[int, str]], after: dict[str, tuple[int, str]], folder: str) -> dict:
    """Both as remote_files gives them: size and MD5 of each key. Only the number is kept of a folder that is new."""
    def names(keys) -> list[str]:
        return sorted(k.removeprefix(folder) for k in keys)

    if not before:
        return {"files_added": len(after)} if after else {}
    changed = sorted(k for k in before.keys() & after.keys() if before[k] != after[k])
    found = {"files_added": names(after.keys() - before.keys()), "files_removed": names(before.keys() - after.keys()),
             "files_changed": {k.removeprefix(folder): [before[k][1], after[k][1]] for k in changed}}
    return {k: v for k, v in found.items() if v}


def record_files(s3, bucket: str, name: str, folder: str, before: dict, after: dict, **details) -> None:
    """Record how the files in a folder of a sample changed, such as standardised/N12345678/."""
    before, after = ({k: v for k, v in files.items() if k.startswith(folder)} for files in (before, after))
    if change := file_changes(before, after, folder):
        append(s3, bucket, name, [event("files changed" if before else "files added", folder, **change, **details)])


# ---- Changes that nobody recorded ----

def read_rows(data: bytes) -> list[dict]:
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline="")))


def _object(s3, bucket: str, key: str) -> bytes:
    try:
        return s3.get_object(Bucket=bucket, Key=key)["Body"].read()
    except s3.exceptions.NoSuchKey:
        return b""


def _same(a: list[dict], b: list[dict]) -> bool:
    return all(r in b for r in a) and all(r in a for r in b)


def catch_up(s3, bucket: str) -> tuple[int, int]:
    """Start the history of samples that have none, and write down the changes that no line explains.

    Returns the number of histories started, and of samples with such a change.
    """
    then = json.loads(_object(s3, bucket, SNAPSHOTS + "taken.json") or "{}")
    taken: dict[str, str] = {}
    new: dict[str, dict[str, list[dict]]] = {}
    started: dict[str, dict[str, list[dict]]] = {}
    changed: dict[str, list[tuple[str, list[dict]]]] = {}
    contents = {}
    for key, id_column in TABLES.items():
        taken[key] = now()
        contents[key] = _object(s3, bucket, key)
        new[key] = by_id(read_rows(contents[key]), id_column)
        if key not in then:
            for sid, rows in new[key].items():
                started.setdefault(sid, {})[key] = rows
            continue
        old = by_id(read_rows(gzip.decompress(_object(s3, bucket, f"{SNAPSHOTS}{key}.gz"))), id_column)
        for sid in {*old, *new[key]}:
            if not _same(old.get(sid, []), new[key].get(sid, [])):
                changed.setdefault(sid, []).append((key, old.get(sid, [])))

    first = record(s3, bucket, {sid: [event("history started", "", state=state)] for sid, state in started.items()},
                   unless=lambda e, there: any(t["what"] == e["what"] and t.get("state") == e["state"] for t in there))

    def explain(item) -> bool:
        sid, tables = item
        lines, found = read(s3, bucket, sid), []
        for key, rows in tables:
            for line in lines:
                if line["where"] == key and line["at"] >= then[key]:
                    rows = replay(rows, line)
            is_now = new[key].get(sid, [])
            if not _same(rows, is_now):
                found.append(event("change found that was not recorded", key, unrecorded=True, between=[then[key], taken[key]],
                                   **difference(rows, is_now, key in MANY_ROWS)))
        return bool(found) and append(s3, bucket, sid, found)

    with ThreadPoolExecutor(WORKERS) as pool:
        unexplained = sum(pool.map(explain, changed.items()))
    for key, data in contents.items():  # last, so that a run that broke off is repeated
        s3.put_object(Bucket=bucket, Key=f"{SNAPSHOTS}{key}.gz", Body=gzip.compress(data, 5))
    s3.put_object(Bucket=bucket, Key=SNAPSHOTS + "taken.json", Body=json.dumps(taken).encode())
    return first, unexplained


def add_known(s3, bucket: str, path: Path) -> int:
    """Add earlier changes from a file with lines as they are stored, each with the id of its sample or compound in `id`."""
    from app.modules.dataset.common import UsageError

    events: dict[str, list[dict]] = {}
    for line in lines_of(path.read_bytes()):
        try:
            ok = ID.match(line["id"]) and line["what"] and dt.datetime.fromisoformat(line["at"])
        except (KeyError, TypeError, ValueError):
            ok = False
        if not ok:
            raise UsageError(f"each line needs an id, a date in `at`, and `what`: {line}")
        events.setdefault(line["id"], []).append({"where": "", **{k: v for k, v in line.items() if k != "id"}, "recovered": True})
    return record(s3, bucket, events, unless=lambda e, there: e in there)


# ---- Reading ----

def describe(line: dict, longest: int = 90) -> list[str]:
    """What a line says, for people."""
    def short(value) -> str:
        text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
        return (text if len(text) <= longest else text[:longest - 3] + "...") or "(empty)"

    out = [f"{column}: {short(old)} -> {short(new)}" for column, (old, new) in line.get("values", {}).items()]
    if state := line.get("state"):
        out.append(f"as it was then in {', '.join(state)}")
    out += [f"{sign} {short(row)}" for sign, rows in (("-", "rows_removed"), ("+", "rows_added")) for row in line.get(rows, [])]
    for name in ("files_added", "files_changed", "files_removed"):
        if found := line.get(name):
            count = found if isinstance(found, int) else len(found)
            some = "" if isinstance(found, int) else ": " + ", ".join(list(found)[:5]) + (", ..." if count > 5 else "")
            out.append(f"{count} {name.replace('_', ' ')}{some}")
    return out


def show(events: list[dict]) -> None:
    for line in events:
        notes = [n for n, on in (("not recorded at the time", line.get("unrecorded")), ("recovered later", line.get("recovered"))) if on]
        print(f"{line['at'][:19]}  {line['what']}  {line.get('where', '')}  by {line.get('by', 'unknown')}" + (f"  ({'; '.join(notes)})" if notes else ""))
        for name in ("why", "evidence", "command", "code"):
            if line.get(name):
                print(f"    {name}: {line[name]}")
        for text in describe(line):
            print(f"    {text}")


def run(a, rules, s3=None) -> int:
    from app.modules.dataset.common import UsageError
    from app.modules.dataset.storage import connect

    if sum(map(bool, (a.ids, a.catch_up, a.add))) != 1:
        raise UsageError("give ids, or --catch-up, or --add FILE")
    if wrong := [i for i in a.ids if not ID.match(i)]:
        raise UsageError(f"not an id: {', '.join(wrong)}")
    s3 = s3 or connect()
    if a.catch_up:
        first, unexplained = catch_up(s3, a.bucket)
        print(f"{first} histories started, {unexplained} samples with a change that was not recorded")
    elif a.add:
        print(f"earlier changes added to {add_known(s3, a.bucket, a.add)} histories")
    for name in a.ids:
        events = read(s3, a.bucket, name)
        if a.json:
            sys.stdout.write(as_lines(events).decode())
        else:
            print(f"== {name}: {len(events)} entries")
            show(events)
    return 0
