"""Take samples out of the dataset in an S3 bucket, such as mixtures. What was received, in original/, stays.

Takes a CSV file with the columns id and why. The reason goes to the source's corrections.json, so that no rebuild
brings the sample back. Its anonymised copy and its bag are deleted, and its row in original/index.csv says withheld.
To undo it, delete the entry in corrections.json, then run rebuild and bag-bucket with the id. Run compounds afterwards.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor

from app.modules import history
from app.modules.dataset.anonymise import PUBLIC_COLUMNS
from app.modules.dataset.bags import BAG_COLUMNS
from app.modules.dataset.common import UsageError
from app.modules.dataset.corrections import fingerprint
from app.modules.dataset.importer import ORIGINAL, PUBLIC, corrections_key
from app.modules.dataset.registry import INDEX_COLUMNS, read_csv
from app.modules.dataset.storage import connect, remote_files
from app.modules.dataset.tables import merge_corrections, merge_table, read_table

BAGS = "standardised/index.csv"


def withhold(a, rules, s3=None) -> int:
    s3 = s3 or connect()
    why = {r["id"]: r["why"].strip() for r in read_csv(a.list)}
    rows = {r["id"]: r for r in read_table(s3, a.bucket, ORIGINAL)[0] if r["id"] in why}
    if wrong := [sid for sid in why if sid not in rows or not why[sid]]:
        raise UsageError(f"unknown id, or no reason given: {', '.join(wrong[:10])}")
    if a.dry_run:
        print(f"{len(rows)} samples would be taken out")
        return 0
    fixes = {}
    for source in sorted({r["source"] for r in rows.values()}):
        merge_corrections(s3, a.bucket, source, {sid: {"withhold": why[sid]} for sid, r in rows.items() if r["source"] == source})
        stated = json.loads(s3.get_object(Bucket=a.bucket, Key=corrections_key(source))["Body"].read())["samples"]
        fixes |= {sid: stated[sid] for sid in rows if sid in stated}
    changed = [{**r, "anonymised": "withheld", "anonymised_sha256": "", "findings": "", "rules_version": rules["version"],
                "corrections": fingerprint(fixes[sid])} for sid, r in rows.items()]
    merge_table(s3, a.bucket, ORIGINAL, changed, set(rows), INDEX_COLUMNS)
    merge_table(s3, a.bucket, PUBLIC, [], set(rows), PUBLIC_COLUMNS)
    merge_table(s3, a.bucket, BAGS, [], set(rows), BAG_COLUMNS)

    def clear(sid: str) -> int:
        count = 0
        for folder in (f"anonymised/{sid}/", f"standardised/{sid}/"):
            there = remote_files(s3, a.bucket, folder)
            for key in there:
                s3.delete_object(Bucket=a.bucket, Key=key)
            history.record_files(s3, a.bucket, sid, folder, there, {}, reason=why[sid])
            count += len(there)
        report = {"rules_version": rules["version"], "corrections": fixes[sid], "result": "withheld", "anonymised_sha256": ""}
        s3.put_object(Bucket=a.bucket, Key=f"original/{sid}/anonymise-report.json", Body=json.dumps(report, indent=1, ensure_ascii=False).encode())
        return count

    with ThreadPoolExecutor(a.jobs) as pool:
        print(f"{len(rows)} samples taken out, {sum(pool.map(clear, rows))} files of copies and bags deleted, all originals kept")
    return 0
