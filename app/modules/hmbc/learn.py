"""Learn from labelled HMBC peaks which of them can be trusted, and measure it on the fixed test group.

The learner is a set of small decision trees (LightGBM), which needs seconds on a normal processor. Everything that is
chosen, such as the limit below which a peak is dropped, is chosen by cross-validation within the training samples, where
samples of one paper or one constitution stay together. The test group is only used for the numbers in the report.
"""

from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import rankdata

from app.modules.dataset.common import UsageError
from app.modules.hmbc.collect import AUTHOR, FILE, TEST, TRAIN
from app.modules.hmbc.labels import FALSE, FOUR, MORE, NOTHING, ONE, REAL, UNKNOWN
from app.modules.hmbc.peaks import NAMES, at_signals, describe

MODEL, REPORT, FOLD_MODELS = "hmbc-model.json", "hmbc-report.json", "hmbc-fold-models.json"
VERSION = "1"
ROUNDS, FOLDS, KEPT = 300, 5, 0.95  # KEPT: share of the real peaks at signals that must stay
CLEAN = 0.02  # the strict limit: share of false peaks among the kept ones that have a label
SETTINGS = {"objective": "binary", "learning_rate": 0.05, "num_leaves": 31, "min_data_in_leaf": 60, "feature_fraction": 0.6,
            "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 5.0, "seed": 1, "deterministic": True, "force_row_wise": True, "verbose": -1}
DRAWS = 1000


def lightgbm():
    try:
        import lightgbm
    except ImportError:
        raise UsageError("this needs LightGBM: pip install lightgbm")
    return lightgbm


class Peaks:
    """The table that collect.py writes, by columns."""

    def __init__(self, rows: list[dict]) -> None:
        self.rows = np.array([[float(r[n]) for n in NAMES] for r in rows]).reshape(-1, len(NAMES))
        self.label = np.array([int(r["label"]) for r in rows], int)
        self.one_pair = np.array([r["one_pair"] == "1" for r in rows], bool)
        self.kind, self.sample, self.group, self.constitution, self.use, self.by = (
            np.array([r[k] for r in rows], object) for k in ("kind", "sample_id", "group", "constitution", "use", "assigned_by"))
        self.at_signals = at_signals(self.rows)

    def __len__(self) -> int:
        return len(self.label)


def read(path: Path) -> Peaks:
    if not path.exists():
        raise UsageError(f"{path} is missing: run hmbc collect first")
    with gzip.open(path, "rt", newline="") as f:
        rows = list(csv.DictReader(f))
    by_author = {r["sample_id"] for r in rows if r["assigned_by"] == AUTHOR}
    # to learn from, the author's assignment counts if there is one; tested is on both
    return Peaks([r for r in rows if r["use"] == TEST or r["assigned_by"] == AUTHOR or r["sample_id"] not in by_author])


def folds(peaks: Peaks, chosen: np.ndarray) -> np.ndarray:
    """A fold for each chosen peak. Samples that share a paper or a constitution, also through others, get the same."""
    names, found = np.unique(np.concatenate([[f"group {g}" for g in peaks.group[chosen]], [f"constitution {c}" for c in peaks.constitution[chosen]]]),
                             return_inverse=True)
    one, other = found[:len(chosen)], found[len(chosen):]
    _, joined = connected_components(coo_matrix((np.ones(len(chosen)), (one, other)), shape=(len(names), len(names))))
    cluster = joined[one]
    sizes = np.bincount(cluster)
    result, filled = np.zeros(len(sizes), int), np.zeros(FOLDS)
    for c in np.argsort(-sizes, kind="stable"):  # the largest first, each into the emptiest fold
        result[c] = filled.argmin()
        filled[result[c]] += sizes[c]
    return result[cluster]


def fit(rows: np.ndarray, label: np.ndarray):
    lgb = lightgbm()
    return lgb.train(SETTINGS, lgb.Dataset(rows, label, feature_name=NAMES), ROUNDS)


def ranking(score: np.ndarray, label: np.ndarray) -> float | None:
    """How often a real peak has the higher score than a false one: 0.5 is chance, 1 is perfect."""
    real, false = (label == REAL).sum(), (label == FALSE).sum()
    return float((rankdata(score)[label == REAL].sum() - real * (real + 1) / 2) / (real * false)) if real and false else None


def limit(score: np.ndarray, label: np.ndarray) -> float:
    """The score that KEPT of the real peaks reach."""
    return float(np.quantile(score[label == REAL], 1 - KEPT))


def strict_limit(score: np.ndarray, label: np.ndarray) -> float:
    """The lowest score above which no more than CLEAN of the peaks are false."""
    order = np.argsort(-score, kind="stable")
    clean = np.flatnonzero(np.cumsum(label[order] == FALSE) <= CLEAN * np.arange(1, len(order) + 1))
    return float(score[order][clean[-1]]) if len(clean) else float("inf")


def between(sample: np.ndarray, *kept_of: tuple[np.ndarray, np.ndarray]) -> list[list[float]]:
    """95% ranges of the shares of `kept` in `among`, by drawing whole samples, because the peaks of one sample are alike."""
    names, which = np.unique(sample, return_inverse=True)
    counts = [(np.bincount(which, kept & among, len(names)), np.bincount(which, among, len(names))) for kept, among in kept_of]
    draws = np.random.default_rng(1).integers(0, len(names), (DRAWS, len(names)))
    return [[round(float(q), 3) for q in np.nanquantile(k[draws].sum(axis=1) / np.maximum(n[draws].sum(axis=1), 1), (0.025, 0.975))] for k, n in counts]


def judge(peaks: Peaks, chosen: np.ndarray, scores: dict[str, tuple[np.ndarray, float]]) -> dict:
    """For each way to choose peaks, how many real and false ones stay at its limit."""
    label, sample, result = peaks.label[chosen], peaks.sample[chosen], {}
    if not (label == REAL).any() or not (label == FALSE).any():
        return {}
    for name, (score, least) in scores.items():
        kept = score[chosen] >= least
        real, false = between(sample, (kept, label == REAL), (kept, label == FALSE))
        result[name] = {"ranking": round(ranking(score[chosen], label), 3),
                        "real_kept": round(float(kept[label == REAL].mean()), 3), "real_kept_95": real,
                        "false_kept": round(float(kept[label == FALSE].mean()), 3), "false_kept_95": false,
                        "false_among_kept": round(float((label[kept] == FALSE).mean()), 3)}
    return {"samples": len(set(sample)), "real": int((label == REAL).sum()), "false": int((label == FALSE).sum()), "ways": result}


def learn(a, rules) -> int:
    root = Path(a.root)
    peaks = read(root / FILE)
    train = np.flatnonzero((peaks.use == TRAIN) & (peaks.label != UNKNOWN))
    fold, crossed = folds(peaks, train), np.zeros(len(train))
    parts_of_model = [fit(peaks.rows[train[fold != k]], peaks.label[train[fold != k]]) for k in range(FOLDS)]
    for k, part in enumerate(parts_of_model):
        crossed[fold == k] = part.predict(peaks.rows[train[fold == k]])
    model = fit(peaks.rows[train], peaks.label[train])
    score = model.predict(peaks.rows)
    score[train] = crossed  # a peak is never judged by a model that has learned from it
    height = peaks.rows[:, NAMES.index("height_of_strongest")]
    there = train[peaks.at_signals[train]]
    limits = {"height": limit(height[there], peaks.label[there]), "learned": limit(score[there], peaks.label[there]),
              "strict": strict_limit(crossed, peaks.label[train])}
    ways = {"height limit": (height, limits["height"]),
            "at signals": (peaks.at_signals.astype(float), 0.5),
            "at signals, height limit": (np.where(peaks.at_signals, height, -np.inf), limits["height"]),
            "learned": (score, limits["learned"]), "learned, strict": (score, limits["strict"])}
    known = peaks.label != UNKNOWN
    far = (peaks.label == REAL) | np.isin(peaks.kind, [FOUR, MORE])
    parts = {"all peaks": known, "at signals": known & peaks.at_signals, "4 or more bonds": known & far,
             "4 or more bonds, one pair of atoms": known & far & peaks.one_pair}
    learned_from, tested, by_author = peaks.use == TRAIN, peaks.use == TEST, peaks.by == AUTHOR
    groups = {"cross-validation": learned_from, "cross-validation, assigned by authors": learned_from & by_author,
              "test, matched by program": tested & ~by_author, "test, assigned by authors": tested & by_author}
    gains = model.feature_importance("gain")
    report = {"version": VERSION, "limits": limits, "trained_on": {
        "samples": len(set(peaks.sample[train])), "real": int((peaks.label[train] == REAL).sum()),
        "false": {kind: int((peaks.kind[train] == kind).sum()) for kind in (NOTHING, ONE, FOUR, MORE)}},
        "without_label": {"train": round(float((~known[learned_from]).mean()), 3), "test": round(float((~known[tested]).mean()), 3)},
        "judged": {g: {p: judge(peaks, np.flatnonzero(m & q), ways) for p, q in parts.items()} for g, m in groups.items()},
        "importance": {NAMES[i]: round(float(gains[i] / gains.sum()), 3) for i in np.argsort(-gains)}}
    (root / MODEL).write_text(json.dumps({"version": VERSION, "names": NAMES, "limit": limits["learned"], "strict": limits["strict"], "model": model.model_to_string()}))
    (root / FOLD_MODELS).write_text(json.dumps({"fold": {str(s): int(k) for s, k in zip(peaks.sample[train], fold)},
                                                "models": [part.model_to_string() for part in parts_of_model]}))
    (root / REPORT).write_text(json.dumps(report, indent=1))
    print(as_text(report))
    return 0


def as_text(report: dict) -> str:
    lines = [f"trained on {report['trained_on']['samples']} samples: {report['trained_on']['real']} real peaks, false: {report['trained_on']['false']}"]
    for group, parts in report["judged"].items():
        for part, found in parts.items():
            if found:
                lines.append(f"\n{group}, {part}: {found['samples']} samples, {found['real']} real, {found['false']} false")
                lines += [f"  {way:26s} real kept {w['real_kept']:6.1%}  false kept {w['false_kept']:6.1%} ({w['false_kept_95'][0]:.0%} to {w['false_kept_95'][1]:.0%})"
                          f"  false among kept {w['false_among_kept']:5.1%}  ranking {w['ranking']:.3f}" for way, w in found["ways"].items()]
    return "\n".join(lines)


def score_file(a, rules) -> int:
    """The peaks of one sample with the probability that each is real. Neither the structure nor an assignment is used."""
    stored = json.loads(Path(a.model).read_text())
    if stored["names"] != NAMES:
        raise UsageError("the model was made by another version of nmrkit: run hmbc learn again")
    described = describe(json.loads(Path(a.peaks).read_text()), a.formula)
    if described is None:
        raise UsageError("the file has no usable HMBC and HSQC")
    points, rows = described
    chance = lightgbm().Booster(model_str=stored["model"]).predict(rows)
    print("1H\t13C\theight\treal\tkeep")
    for (h, c, height), p in sorted(zip(points.tolist(), chance), key=lambda x: -x[1]):
        print(f"{h:.3f}\t{c:.2f}\t{height:.4g}\t{p:.3f}\t{'yes' if p >= stored['limit'] else 'no'}")
    return 0
