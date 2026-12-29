"""NMRKit command line.

Usage: python -m app.cli dataset {plan,register,add,import,rebuild,run,check,verify,bag,bag-bucket,validate,sync,list,compounds,stats,formulas} --root ROOT ...

To add a group of commands, write a function like add_dataset_commands and call it in main.
Exit codes: 0 clean, 1 at least one sample has a problem, 2 usage error.
"""

import argparse
import os
import sys
from pathlib import Path

from app.modules import dataset
from app.modules.dataset import anonymise, bags, bucket_bags, compounds, formulas, grouping, importer, reader, registry, stats, stats_page, storage
from app.modules.dataset.sources import SOURCES
from app.modules.dataset.common import RULES, UsageError, load_rules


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

    bag = commands.add_parser("bag", help="package the originals as BagIt bags like nmrXiv's",
                              description=bags.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    bag.add_argument("--force", action="store_true", help="rebuild bags that are up to date")
    bag.add_argument("--jobs", type=int, default=os.cpu_count() or 1, help="samples to build at the same time")
    bag.set_defaults(func=bags.bag)

    validate = commands.add_parser("validate", help="check the bags: checksums, completeness, description")
    validate.set_defaults(func=bags.validate)

    for command in (run, check, verify, bag, validate):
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

    fetch = commands.add_parser("import", help="bring the samples of a repository into an S3 bucket",
                                description=importer.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    fetch.add_argument("source", help=f"one of: {', '.join(sorted(SOURCES))}")
    fetch.add_argument("--limit", type=int, help="stop after this many new samples")
    fetch.add_argument("--only", nargs="+", metavar="PATH", help="only these samples, by their address at the source")
    fetch.add_argument("--cache", type=Path, help="folder where the source may keep large downloads")
    fetch.set_defaults(func=importer.run_import)

    again = commands.add_parser("rebuild", help="build anonymised copies again from the originals in an S3 bucket")
    again.add_argument("ids", nargs="*")
    again.add_argument("--source", help="all samples of this source that other rules were used for")
    again.add_argument("--blocked", action="store_true", help="with --source: the blocked and held samples instead")
    again.set_defaults(func=importer.rebuild)

    for command in (fetch, again):
        command.add_argument("--bucket", required=True)
        command.add_argument("--workers", type=int, default=4)

    remote = commands.add_parser("bag-bucket", help="build the bags of an S3 bucket, without a local copy of the dataset",
                                 description=bucket_bags.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    remote.add_argument("bucket")
    remote.add_argument("ids", nargs="*")
    remote.add_argument("--source", nargs="+", metavar="NAME", help="all samples of these collections")
    remote.add_argument("--all", action="store_true")
    remote.add_argument("--force", action="store_true", help="rebuild bags that are up to date")
    remote.add_argument("--jobs", type=int, default=os.cpu_count() or 1, help="samples to build at the same time")
    remote.set_defaults(func=bucket_bags.bag_bucket)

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

    table = commands.add_parser("compounds", help="list the compounds in an S3 bucket, each with its samples",
                                description=compounds.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    table.add_argument("--bucket", required=True)
    table.add_argument("--look-up", action="store_true",
                       help="send CAS numbers without a structure to the Cheminformatics Microservice and PubChem")
    table.set_defaults(func=compounds.run, rules=RULES)

    figures = commands.add_parser("stats", help="count the compounds, samples and spectra of an S3 bucket, and how they were measured",
                                  description=stats.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    figures.add_argument("--bucket", required=True)
    figures.add_argument("--root", required=True, help="folder for spectra.csv and stats.json")
    figures.add_argument("--licence", nargs="+", default=[], metavar="SOURCE=LICENCE",
                         help="the licence of a source whose samples state none, for example my-collection=CC0-1.0")
    figures.add_argument("--group", nargs="+", default=[], metavar="NAME=SOURCE,SOURCE", help="count several small sources as one")
    figures.set_defaults(func=stats.run, rules=RULES)

    shown = commands.add_parser("stats-page", help="make the browser's statistics page from the dashboard's page and the figures of stats",
                                description=stats_page.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    shown.add_argument("--root", required=True, help="folder with stats.json")
    shown.add_argument("--page", required=True, help="the dashboard's page file (its document files/index.html)")
    shown.add_argument("--d3", required=True, help="d3.min.js, version 7")
    shown.add_argument("--bucket", help="also write the page and stats.json to statistics/ in this bucket")
    shown.set_defaults(func=stats_page.run, rules=RULES)

    known = commands.add_parser("formulas", help="list the molecular formulas of the samples that suit structure elucidation, by sample id",
                                description=formulas.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    known.add_argument("--bucket", required=True)
    known.add_argument("--root", required=True, help="folder for spectra.csv, the same as for stats")
    known.set_defaults(func=formulas.run, rules=RULES)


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
