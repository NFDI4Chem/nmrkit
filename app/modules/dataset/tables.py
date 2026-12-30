"""Change rows of the tables in the bucket that several sources share.

Nobody uploads such a table whole: another source may have added rows since it was read. Rows are merged
into the current copy, and the bucket accepts the result only if nobody else wrote in between.
"""

from __future__ import annotations

import csv
import io
import json
import random
import time

from app.modules import history
from app.modules.dataset.common import UsageError

ATTEMPTS = 40
SORTED_TABLES = {"anonymised/index.csv", "standardised/index.csv"}


def read_table(s3, bucket: str, key: str) -> tuple[list[dict], list[str], str]:
    """The rows, the columns and the ETag of a table; empty if it does not exist."""
    try:
        answer = s3.get_object(Bucket=bucket, Key=key)
    except s3.exceptions.NoSuchKey:
        return [], [], ""
    reader = csv.DictReader(io.StringIO(answer["Body"].read().decode("utf-8-sig"), newline=""))
    return list(reader), list(reader.fieldnames or []), answer["ETag"].strip('"')


def table_bytes(rows: list[dict], columns: list[str]) -> bytes:
    text = io.StringIO(newline="")
    writer = csv.DictWriter(text, columns, extrasaction="ignore", restval="")
    writer.writeheader()
    writer.writerows(rows)
    return text.getvalue().encode("utf-8-sig")  # the mark lets Excel read umlauts


def merge_rows(old: list[dict], new: list[dict], ids: set[str], by_id: bool) -> list[dict]:
    """The old rows with those of `ids` replaced by the new ones, in place where there is one row per id."""
    fresh: dict[str, list[dict]] = {}
    for row in new:
        fresh.setdefault(row["id"], []).append(row)
    out: list[dict] = []
    for row in old:
        if row["id"] not in ids:
            out.append(row)
        else:
            out += fresh.pop(row["id"], [])
    out += [row for rows in fresh.values() for row in rows]
    return sorted(out, key=lambda r: r["id"]) if by_id else out


def put_if_unchanged(s3, bucket: str, key: str, body: bytes, etag: str) -> bool:
    """Write the object, unless somebody else has written it since `etag` was read."""
    from botocore.exceptions import ClientError

    # this Ceph compares the ETag literally, so it must be sent without quotes
    condition = {"IfMatch": etag} if etag else {"IfNoneMatch": "*"}
    try:
        s3.put_object(Bucket=bucket, Key=key, Body=body, **condition)
    except ClientError as e:
        if e.response["ResponseMetadata"]["HTTPStatusCode"] not in {409, 412}:
            raise
        return False
    return True


def wait(attempt: int) -> None:
    time.sleep(random.uniform(0.1, 0.5) * min(attempt + 1, 10))


def merge_corrections(s3, bucket: str, source: str, samples: dict[str, dict]) -> None:
    """Add entries to a source's corrections.json. What the file says already about a sample wins."""
    key = f"original/_sources/{source}/corrections.json"
    for attempt in range(ATTEMPTS):
        try:
            answer = s3.get_object(Bucket=bucket, Key=key)
            content, etag = json.loads(answer["Body"].read()), answer["ETag"].strip('"')
        except s3.exceptions.NoSuchKey:
            content, etag = {"samples": {}}, ""
        merged = {k: {**fix, **content["samples"].get(k, {})} for k, fix in samples.items()}
        if merged.items() <= content["samples"].items():
            return
        content["samples"] |= merged
        if put_if_unchanged(s3, bucket, key, json.dumps(content, indent=1, ensure_ascii=False).encode(), etag):
            return
        wait(attempt)
    raise UsageError(f"{key} is being changed by others all the time; try again later")


def merge_table(s3, bucket: str, key: str, rows: list[dict], ids: set[str], columns: list[str]) -> int:
    """Replace the rows of `ids` in a table of the bucket by `rows`, and leave all others as they are.

    An id without a row in `rows` is taken out. The history of each sample says what changed. Returns the number of rows the table has now.
    """
    if stray := {r["id"] for r in rows} - ids:
        raise ValueError(f"rows of other samples: {', '.join(sorted(stray)[:5])}")
    for attempt in range(ATTEMPTS):
        old, there, etag = read_table(s3, bucket, key)
        merged = merge_rows(old, rows, ids, key in SORTED_TABLES)
        names = list(dict.fromkeys([*there, *columns]))
        if put_if_unchanged(s3, bucket, key, table_bytes(merged, names), etag):
            break
        wait(attempt)
    else:
        raise UsageError(f"{key} is being changed by others all the time; try again later")
    history.record_rows(s3, bucket, key, old, [{k: r.get(k) for k in names} for r in merged if r["id"] in ids], ids)
    return len(merged)
