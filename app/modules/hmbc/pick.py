"""Pick the HMBC peaks of the samples again, with lower limits than the bags have.

nmr-cli keeps 2D peaks above 15 times the noise and 3% of the strongest one. For peaks that a person looks at that is
right, but it loses many real ones in an HMBC. With a model that sorts them, weaker ones are worth having. The result
stays in the --root folder: bags, viewer and stored peaks keep the usual limits.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from app.modules.dataset.reader import Readers, find_spectra, reader_command
from app.modules.dataset.storage import connect, remote_files
from app.modules.dataset.tables import read_table
from app.modules.hmbc.collect import FORMULAS, repicked
from app.modules.hmbc.peaks import richest, table
from app.modules.hose.multiplicity import ONE_BOND
from app.modules.quickcheck.bag_peaks import height
from app.modules.quickcheck.bucket_peaks import PEAKS, read_json

LIMITS = {"aboveNoise": 5, "ofStrongest": 0.005}
STRONG = 0.03  # of the strongest peak; those are compared with the stored ones
COMPARED = 150, 40  # new and stored peaks, the strongest of each
REACH = 1.0, 6.0  # ppm in 1H and 13C that a bag may have moved a spectrum
SAME = 0.02, 0.5  # ppm; moves this close to each other are the same
FOUND_AGAIN = 0.6  # share of the stored peaks


def files_of(names: list[str], experiment: str, sid: str) -> list[str]:
    """The files of an experiment, named as nmr-cli does. A processed spectrum does not need the raw data."""
    if experiment.startswith(f"{sid}/"):
        folder = experiment[len(sid) + 1:] + "/"
        found = [n for n in names if n.startswith(folder)]
        return [n for n in found if not n.endswith("/ser")] if any(n.endswith("/2rr") for n in found) else found
    return [n for n in names if n in (f"jeol/{experiment}", f"jcamp/{experiment}.jdx") or n.startswith(f"{experiment}/")]


def peaks_of(output: dict) -> np.ndarray:
    """1H shift, 13C shift and height of the peaks of the only HMBC."""
    for spectrum in find_spectra(output) or []:
        nuclei = spectrum["info"].get("nucleus")
        if isinstance(nuclei, list) and sorted(nuclei) == ["13C", "1H"]:
            axes = ("x", "y") if nuclei[0] == "1H" else ("y", "x")
            signals = [s for z in (spectrum.get("zones") or {}).get("values") or [] for s in z.get("signals") or []]
            rows = [[*(s[axis]["delta"] for axis in axes), height(s.get("peaks"), "z")] for s in signals]
            return np.array([r for r in rows if None not in r], float).reshape(-1, 3)
    return np.zeros((0, 3))


def strongest(points: np.ndarray, most: int) -> np.ndarray:
    return points[np.argsort(-np.abs(points[:, 2]), kind="stable")][:most]


def onto(new: np.ndarray, stored: np.ndarray) -> np.ndarray | None:
    """The new peaks on the scale of the stored ones, which the bag may have corrected. None if they are not the same spectrum."""
    if not len(new) or not len(stored):
        return None
    strong = strongest(new[np.abs(new[:, 2]) >= STRONG * np.abs(new[:, 2]).max()], COMPARED[0])
    moves = (strongest(stored, COMPARED[1])[:, None, :2] - strong[None, :, :2]).reshape(-1, 2)
    moves = moves[(np.abs(moves) < REACH).all(axis=1)]
    if not len(moves):
        return None
    alike = (np.abs(moves[:, None] - moves[None]) < SAME).all(axis=2)
    votes = alike.sum(axis=1) - 2 * (np.abs(moves) / (1.0, 20.0)).sum(axis=1)  # among equals, the smaller move
    move = np.median(moves[alike[votes.argmax()]], axis=0)
    moved = np.column_stack([new[:, :2] + move, new[:, 2]])
    again = (np.abs(stored[:, None, :2] - moved[None, :, :2]) < (0.04, 1.2)).all(axis=2).any(axis=1)
    return moved if again.mean() >= FOUND_AGAIN else None


def one(s3, bucket: str, sid: str, root: Path, readers: Readers) -> str:
    """What became of the sample. Its peaks are stored if they were picked."""
    correlations = read_json(s3, bucket, f"{PEAKS}{sid}.json").get("correlations") or []
    stored = richest(correlations, {"hmbc"})
    if not stored or not richest(correlations, ONE_BOND):
        return "no usable HMBC and HSQC"
    prefix = f"anonymised/{sid}/"
    wanted = files_of([key[len(prefix):] for key in remote_files(s3, bucket, prefix)], stored["name"], sid)
    if not wanted:
        return "spectrum not found"
    folder = Path(tempfile.mkdtemp(prefix="hmbc-", dir=root))
    try:
        for name in wanted:
            path = folder / sid / name
            path.parent.mkdir(parents=True, exist_ok=True)
            s3.download_file(bucket, prefix + name, str(path))
        output, problems = readers.parse(folder / sid, {"p": True, "d": True}, {"limits": {"hmbc": LIMITS}})
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    new = peaks_of(output)
    if not len(new):
        return problems[0].split(":")[0] if problems else "no peaks"
    moved = onto(new, table(stored))
    if moved is None:
        return "does not show the stored peaks"
    path = repicked(root, sid)
    part = path.with_suffix(".part")
    part.write_text(json.dumps({"name": stored["name"], "limits": LIMITS, "peaks": [[round(h, 3), round(c, 3), z] for h, c, z in moved.tolist()]}))
    part.rename(path)
    return "picked"


def pick(a, rules, s3=None) -> int:
    s3, root = s3 or connect(), Path(a.root)
    (root / "hmbc-picked").mkdir(parents=True, exist_ok=True)
    samples = [r["id"] for r in read_table(s3, a.bucket, FORMULAS)[0]][:a.limit]
    todo = [sid for sid in samples if not repicked(root, sid).exists()]
    print(f"{len(samples)} samples, {len(samples) - len(todo)} picked before", flush=True)
    states: Counter = Counter()
    with Readers(reader_command()) as readers, ThreadPoolExecutor(a.jobs) as pool:
        tasks = {pool.submit(one, s3, a.bucket, sid, root, readers): sid for sid in todo}
        for n, task in enumerate(as_completed(tasks), 1):
            error = task.exception()
            state = f"{type(error).__name__}: {str(error)[:80]}" if error else task.result()
            states[state] += 1
            if state not in ("picked", "no usable HMBC and HSQC"):
                print(f"{tasks[task]}: {state}", flush=True)
            if n % 200 == 0:
                print(f"  {n}", flush=True)
    print("\n".join(f"{n:6d} samples: {state}" for state, n in states.most_common()), flush=True)
    return 0
