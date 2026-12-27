"""NMRKit command line.

Usage: python -m app.cli dataset {plan,register,add,run,check,verify,sync,list,browse} --root ROOT ...

To add a group of commands, write a function like add_dataset_commands and call it in main.
Exit codes: 0 clean, 1 at least one sample has a problem, 2 usage error.
"""

import argparse
import os
import sys
from pathlib import Path

from app.modules import dataset
from app.modules.dataset import anonymise, grouping, reader, registry, storage
from app.modules.dataset.common import RULES, UsageError, load_rules


def browse_samples(a, rules) -> int:
    from app.modules import dataset_browser  # the other commands work without FastAPI
    return dataset_browser.browse(a, rules)


def add_dataset_commands(groups) -> None:
    group = groups.add_parser(
        "dataset",
        help="give samples ids and build anonymised copies",
        description=dataset.__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    commands = group.add_subparsers(dest="command", required=True)

    add = commands.add_parser("add", help="give sample folders an id")
    add.add_argument("folders", nargs="+", help="one folder per sample")
    add.add_argument("--source", required=True, help="collection, e.g. nmrxiv")
    add.add_argument("--name", help="compound name, if the folder name is not it")
    add.add_argument("--cas")
    add.add_argument("--licence")
    add.add_argument("--clues", help="more words that reveal the compound, separated by ;")
    add.add_argument("--source-path", help="origin to record, if not the folder's own path")
    add.add_argument("--no-copy", action="store_true", help="leave the files where they are; record path and checksums only")
    add.set_defaults(func=registry.add)

    run = commands.add_parser("run", help="build anonymised copies and publish the clean ones")
    run.add_argument("--force", action="store_true", help="rebuild samples that are already clean")
    run.add_argument("--with-formula", action="store_true", help="add the molecular formula to anonymised/index.csv")
    run.set_defaults(func=anonymise.run)

    check = commands.add_parser("check", help="search published copies for leaks again")
    check.set_defaults(func=anonymise.check)

    verify = commands.add_parser("verify", help="open published copies with nmr-cli")
    verify.set_defaults(func=reader.verify)

    for command in (run, check, verify):
        command.add_argument("ids", nargs="*")
        command.add_argument("--all", action="store_true")

    sync = commands.add_parser("sync", help="compare with an S3 bucket, and upload what differs")
    sync.add_argument("bucket")
    sync.add_argument("--upload", action="store_true", help="upload missing and changed files; nothing is ever deleted")
    sync.add_argument("--only", default="", help="only paths starting with this, e.g. anonymised/")
    sync.set_defaults(func=storage.sync)

    register = commands.add_parser("register", help="register every sample of a grouping.csv")
    register.add_argument("data", help="the collection as received")
    register.add_argument("--plan", required=True, type=Path, help="grouping.csv written by plan")
    register.add_argument("--config", required=True, type=Path)
    register.add_argument("--licence")
    register.set_defaults(func=grouping.register)

    show = commands.add_parser("list", help="show ids and the compounds behind them")
    show.set_defaults(func=registry.show)

    for command in commands.choices.values():
        command.add_argument("--root", required=True, help="folder laid out like the dataset bucket")
        command.add_argument("--rules", default=RULES, type=Path, help="allow-list to use")

    plan = commands.add_parser("plan", help="write grouping.csv: which folders belong to one sample, and why",
                               description=grouping.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    plan.add_argument("data", help="the collection as received")
    plan.add_argument("--config", required=True, type=Path)
    plan.add_argument("--out", required=True, type=Path)
    plan.set_defaults(func=grouping.plan, rules=RULES)

    browse = commands.add_parser("browse", help="open a web app to look at standardised samples and add metadata")
    where = browse.add_mutually_exclusive_group(required=True)
    where.add_argument("--root", help="folder laid out like the dataset bucket")
    where.add_argument("--bucket", help="S3 bucket; needs the AWS_ variables, as sync does")
    browse.add_argument("--port", type=int, default=8765)
    browse.add_argument("--author", default="", help="name to store with the metadata you add")
    browse.add_argument("--statistics-url", default=os.environ.get("DATASET_STATISTICS_URL", ""),
                        help="page with statistics of the dataset, to link at the top (or set DATASET_STATISTICS_URL)")
    browse.set_defaults(func=browse_samples, rules=RULES)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.cli")
    add_dataset_commands(parser.add_subparsers(dest="group", required=True))
    a = parser.parse_args(argv)
    if a.command == "add" and len(a.folders) > 1 and (a.name or a.cas or a.source_path or a.clues):
        parser.error("--name, --cas, --clues and --source-path need exactly one folder")
    try:
        return a.func(a, load_rules(a.rules))
    except UsageError as e:
        print(e, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
