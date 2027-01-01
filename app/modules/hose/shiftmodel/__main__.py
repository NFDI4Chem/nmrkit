"""python -m app.modules.hose.shiftmodel {prepare,more,papers,shapes,train,test} --root WORK

prepare  entries.parquet (what is learned from) and test.parquet, from nmr-data and NMRexp. Needs the keys of the bucket.
more     entries-more.parquet: lists of the full NMRexp that CSP5's copy lacks, mostly of structures with several stereocentres.
papers   a test.parquet of its own: compounds of open papers newer than all training data. Needs py2opsin and Java.
shapes   3D structures of all compounds in these files, one or several conformers. Processors only; can be split into cluster jobs.
train    one training on a graphics card. Goes on where it stopped.
test     mean errors of the trainings, the lookup table and CSP5 on the test lists.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def prepare(a) -> None:
    from app.modules.hose.shiftmodel.prepare import prepare as run

    run(Path(a.root), a.bucket, a.corpus, a.nmrshiftdb2, a.nmrexp, a.papers, a.jobs, frozenset(a.free))


def more(a) -> None:
    from app.modules.hose.shiftmodel.prepare import more as run

    run(Path(a.root), a.full, a.known, a.without, a.jobs)


def papers(a) -> None:
    import pandas as pd
    from rdkit import RDLogger

    from app.modules.hose.shiftmodel import papers as new
    from app.modules.hose.shiftmodel.prepare import constitutions

    RDLogger.DisableLog("rdApp.*")
    root = Path(a.root)
    new.fetch(root, a.since, a.until)
    reports = list(new.reports(root))
    rows, counts = new.entries(reports, new.structures_of(reports), frozenset())
    table = pd.DataFrame(rows)
    table = table[~table.skeleton.isin(constitutions(a.known, set(table.skeleton), a.jobs))]
    table.to_parquet(root / "test.parquet", index=False)
    print(json.dumps({**counts, "not in the training data": len(table), "compounds": table.skeleton.nunique(), "papers": table.reference.str.split("#").str[0].nunique()}, indent=1))


def files(root: Path) -> list[Path]:
    return sorted(root.glob("entries*.parquet"))


def shapes(a) -> None:
    import pandas as pd

    from app.modules.hose.csp5 import fast_memory
    from app.modules.hose.shiftmodel.geometry import fill

    root = Path(a.root)
    smiles = {s for file in [*files(root), root / "test.parquet"] for s in pd.read_parquet(file, columns=["smiles"]).smiles}
    with fast_memory():
        done = fill(smiles, root / a.shapes, a.jobs, a.part, a.parts, a.seconds, a.conformers)
    print("complete" if done else "not complete, run it again", flush=True)


def train(a) -> None:
    import pandas as pd
    import torch

    from app.modules.hose.shiftmodel.training import Plan, Shapes, train as run

    root, device = Path(a.root), "cuda" if torch.cuda.is_available() else "cpu"
    entries = pd.concat([pd.read_parquet(f) for f in files(root)])
    if a.origins:
        entries = entries[entries.origin.isin(a.origins)]
    entries = entries.reset_index(drop=True)
    plan = Plan(a.nucleus, a.start, a.seed, a.epochs, a.rate, a.atoms)
    name = f"{a.name}-{a.nucleus}-{a.seed}"
    print(name, torch.cuda.get_device_name() if device == "cuda" else "no graphics card", flush=True)
    done = run(plan, entries, Shapes(root / a.shapes), root / "runs" / name, device, a.hours)
    raise SystemExit(0 if done else 3)


def test(a) -> None:
    from app.modules.hose.shiftmodel.scoring import test as run

    results = run(Path(a.root), a.jobs, folder=a.shapes, names=a.names, nuclei=tuple(a.nuclei))
    (Path(a.root) / a.out).write_text(json.dumps(results, indent=1), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m app.modules.hose.shiftmodel", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(required=True)

    def command(name: str, function) -> argparse.ArgumentParser:
        found = commands.add_parser(name)
        found.add_argument("--root", required=True)
        found.add_argument("--shapes", default="shapes", metavar="FOLDER", help="where the 3D structures are, in WORK")
        found.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
        found.set_defaults(function=function)
        return found

    p = command("prepare", prepare)
    p.add_argument("--bucket", default="nmr-data")
    p.add_argument("--corpus", type=Path, required=True, help="corpus.sqlt, unpacked from hose/ in the bucket")
    p.add_argument("--nmrshiftdb2", type=Path, required=True, help="nmrshiftdb2.json with the structures of its entries, as hose learn writes it")
    p.add_argument("--nmrexp", type=Path, required=True, help="NMRexp_with_ids.parquet, doi 10.5281/zenodo.23668018")
    p.add_argument("--papers", type=int, default=150_000, metavar="N", help="structures of NMRexp to take")
    p.add_argument("--free", nargs="*", default=[], metavar="SOURCE", help="sources that are CC0 though their rows in the index have no licence")
    p = command("more", more)
    p.add_argument("--full", type=Path, required=True, help="NMRexp_10to24_1_1004.parquet, doi 10.5281/zenodo.17296666")
    p.add_argument("--known", type=Path, required=True, help="NMRexp_with_ids.parquet, CSP5's copy")
    p.add_argument("--without", type=Path, required=True, help="hose/test-group.csv")
    p = command("papers", papers)
    p.add_argument("--known", type=Path, nargs="+", required=True, help="parquet files of all training data, with a column skeleton or SMILES")
    p.add_argument("--since", default="2025-07-01")
    p.add_argument("--until", default="2026-12-31")
    p = command("shapes", shapes)
    p.add_argument("--conformers", type=int, default=1, help="how many to make; the 5 lowest in energy are kept")
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--seconds", type=float, default=float("inf"))
    p = command("train", train)
    p.add_argument("--name", required=True)
    p.add_argument("--nucleus", choices=("13C", "1H"), required=True)
    p.add_argument("--start", choices=("csp5", "zero"), required=True)
    p.add_argument("--origins", nargs="+", help="author, nmrshiftdb2, own, nmrexp, nmrexp-more; all if not given")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, required=True)
    p.add_argument("--rate", type=float, required=True)
    p.add_argument("--atoms", type=int, default=6000)
    p.add_argument("--hours", type=float, required=True, help="stop after this time")
    p = command("test", test)
    p.add_argument("--out", default="test.json")
    p.add_argument("--names", nargs="+", help="names of the trainings to test; all if not given")
    p.add_argument("--nuclei", nargs="+", choices=("13C", "1H"), default=("13C", "1H"))
    a = parser.parse_args()
    a.function(a)


if __name__ == "__main__":
    main()
