"""One list of the newly picked HMBC peaks of all samples, with the probability that each is real.

A sample that the model learned from is scored by a model that has not seen it, nor its paper, nor its constitution. The
list has sample ids, shifts and scores only: nothing in it names a compound.
"""

from __future__ import annotations

import csv
import gzip
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from app.modules.dataset.common import UsageError
from app.modules.dataset.storage import WORKERS, connect
from app.modules.dataset.tables import read_table
from app.modules.hmbc.collect import FORMULAS, repicked, with_peaks
from app.modules.hmbc.learn import FOLD_MODELS, MODEL, lightgbm
from app.modules.hmbc.peaks import NAMES, describe
from app.modules.quickcheck.bucket_peaks import PEAKS, read_json

FILE = "hmbc-list.csv.gz"
KEY = "hmbc/peaks.csv.gz"
COLUMNS = ["sample_id", "delta_1H", "delta_13C", "height", "real", "keep", "keep_strict"]


def scored(a, rules, s3=None) -> int:
    s3, root = s3 or connect(), Path(a.root)
    if missing := [name for name in (MODEL, FOLD_MODELS) if not (root / name).exists()]:
        raise UsageError(f"{', '.join(missing)} not in {root}: run hmbc learn first")
    stored, parts = json.loads((root / MODEL).read_text()), json.loads((root / FOLD_MODELS).read_text())
    if stored["names"] != NAMES:
        raise UsageError("the model was made by another version of nmrkit: run hmbc learn again")
    model, *folds = (lightgbm().Booster(model_str=text) for text in (stored["model"], *parts["models"]))
    formulas = {r["id"]: r["formula"] for r in read_table(s3, a.bucket, FORMULAS)[0] if repicked(root, r["id"]).exists()}
    with ThreadPoolExecutor(WORKERS) as pool:
        picked = zip(formulas, pool.map(lambda sid: read_json(s3, a.bucket, f"{PEAKS}{sid}.json"), formulas))
        text, samples, peaks, kept, strict = io.StringIO(newline=""), 0, 0, 0, 0
        writer = csv.writer(text)
        writer.writerow(COLUMNS)
        for sid, old in picked:
            described = describe(with_peaks(old, json.loads(repicked(root, sid).read_text())), formulas[sid])
            if described is None:
                continue
            fold = parts["fold"].get(sid)
            chance = (model if fold is None else folds[fold]).predict(described[1])
            for (h, c, height), p in sorted(zip(described[0].tolist(), chance.tolist()), key=lambda x: -x[1]):
                writer.writerow([sid, f"{h:.3f}", f"{c:.2f}", f"{height:.4g}", f"{p:.3f}", int(p >= stored["limit"]), int(p >= stored["strict"])])
                kept += p >= stored["limit"]
                strict += p >= stored["strict"]
            samples, peaks = samples + 1, peaks + len(chance)
    content = gzip.compress(text.getvalue().encode(), 6, mtime=0)
    (root / FILE).write_bytes(content)
    if a.upload:
        s3.put_object(Bucket=a.bucket, Key=KEY, Body=content, ContentType="application/gzip")
    print(f"{samples} samples, {peaks} peaks, {kept} kept, {strict} by the strict limit; {a.bucket + '/' + KEY if a.upload else root / FILE}")
    return 0
