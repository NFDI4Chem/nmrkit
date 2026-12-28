"""NMRKit command line.

Usage: python -m app.cli dataset {plan,register,add,import,rebuild,run,check,verify,sync,list,labels,compounds} --root ROOT ...

To add a group of commands, write a function like add_dataset_commands and call it in main.
Exit codes: 0 clean, 1 at least one sample has a problem, 2 usage error.
"""

import argparse
import sys
from pathlib import Path

from app.modules import dataset
from app.modules.dataset import (
    anonymise,
    articles,
    compounds,
    drawings,
    grouping,
    importer,
    labels,
    match,
    reader,
    registry,
    storage,
)
from app.modules.dataset.common import RULES, UsageError, load_rules
from app.modules.dataset.sources import SOURCES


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

    fetch = commands.add_parser("import", help="bring the samples of a repository into an S3 bucket",
                                description=importer.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    fetch.add_argument("source", help=f"one of: {', '.join(sorted(SOURCES))}")
    fetch.add_argument("--limit", type=int, help="stop after this many new samples")
    fetch.add_argument("--only", nargs="+", metavar="PATH", help="only these samples, by their address at the source")
    fetch.add_argument("--cache", type=Path, help="folder where the source may keep large downloads")
    fetch.add_argument("--part", metavar="K/N", help="only the K-th of N parts of a journal; several parts can run at the same time")
    fetch.set_defaults(func=importer.run_import)

    again = commands.add_parser("rebuild", help="build anonymised copies again from the originals in an S3 bucket")
    again.add_argument("ids", nargs="*")
    again.add_argument("--source", help="all samples of this source that other rules were used for")
    again.add_argument("--blocked", action="store_true", help="with --source: the blocked and held samples instead")
    again.set_defaults(func=importer.rebuild)

    for command in (fetch, again):
        command.add_argument("--bucket", required=True)
        command.add_argument("--workers", type=int, default=4)
        command.add_argument("--merge-every", type=int, metavar="N",
                             help="samples between two updates of the bucket's tables (100); more when several imports run at once")

    show = commands.add_parser("list", help="show ids and the compounds behind them")
    show.set_defaults(func=registry.show)

    for command in commands.choices.values():
        command.add_argument("--root", required=True, help="folder laid out like the dataset bucket")
        command.add_argument("--rules", default=RULES, type=Path, help="allow-list to use")

    pair = commands.add_parser("match", help="find the compounds of a journal's samples in the papers' supporting information",
                               description=match.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    pair.add_argument("source", help="one of: " + ", ".join(sorted(s for s in SOURCES if s.startswith("acs-"))))
    pair.add_argument("--papers", nargs="+", metavar="DOI", help="only these papers")
    pair.add_argument("--again", action="store_true", help="replace the compounds that an earlier run found, too")
    pair.add_argument("--articles", type=Path, metavar="DIR", help="folder with articles (PDF, or XML from `dataset articles`); only their papers are read")
    pair.add_argument("--dry-run", type=Path, metavar="CSV", help="write the samples that would get a structure to this table and change nothing")
    pair.add_argument("--leave-out", type=Path, metavar="FILE", help="ids of samples whose spectra do not fit the structure found")
    pair.add_argument("--cache", type=Path, help="folder where lists and answers are kept, the same as for import")
    pair.add_argument("--bucket", required=True)
    pair.add_argument("--workers", type=int, default=6)
    pair.add_argument("--merge-every", type=int, default=1000, metavar="N", help="samples between two updates of the bucket's tables")
    pair.set_defaults(func=match.run, rules=RULES)

    text = commands.add_parser("articles", help="get the open articles of papers whose samples have no structure",
                               description=articles.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    text.add_argument("sources", nargs="+", help="names of journals in the index, such as acs-joc")
    text.add_argument("--articles", type=Path, required=True, metavar="DIR", help="folder for the articles")
    text.add_argument("--bucket", required=True)
    text.set_defaults(func=articles.run, rules=RULES)

    drawn = commands.add_parser("drawings", help="name a journal's samples by the structures drawn next to the spectra",
                                description=drawings.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    drawn.add_argument("step", choices=["read", "accept"])
    drawn.add_argument("source", help="name of the journal, as for match")
    drawn.add_argument("--papers", nargs="+", metavar="DOI", help="only these papers")
    drawn.add_argument("--known", action="store_true", help="test with samples that have a structure; changes nothing in the bucket")
    drawn.add_argument("--part", default="1/1", metavar="K/N", help="read every Nth paper, for several runs at once")
    drawn.add_argument("--limit", type=int, metavar="N", help="read at most N papers")
    drawn.add_argument("--minutes", type=float, help="stop reading after this time; the next run goes on at the same page")
    drawn.add_argument("--suggested", type=Path, metavar="CSV", help="accept structures from this table (sample_id, smiles) instead of the drawings")
    drawn.add_argument("--leave-out", type=Path, metavar="FILE", help="ids of samples that must not get a structure")
    drawn.add_argument("--dry-run", type=Path, metavar="CSV", help="write the accepted structures to this table and change nothing")
    drawn.add_argument("--cache", type=Path, required=True, help="folder where the readings are kept, the same as for match")
    drawn.add_argument("--bucket", required=True)
    drawn.set_defaults(func=lambda a, rules: getattr(drawings, a.step)(a, rules), rules=RULES)

    plan = commands.add_parser("plan", help="write grouping.csv: which folders belong to one sample, and why",
                               description=grouping.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    plan.add_argument("data", help="the collection as received")
    plan.add_argument("--config", required=True, type=Path)
    plan.add_argument("--out", required=True, type=Path)
    plan.set_defaults(func=grouping.plan, rules=RULES)

    one = commands.add_parser("labels", help="find the structures behind the compound numbers of a paper",
                                description=labels.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    one.add_argument("labels", nargs="+", help="as in the folder names, e.g. 3aa or 'Compound 4 (denigrin G)'")
    one.add_argument("--doi", default="", help="of the paper")
    one.add_argument("--pdf", nargs="*", type=Path, default=[], help="supporting information")
    one.add_argument("--structures", nargs="*", type=Path, default=[], help="structure files, or folders with some")
    one.add_argument("--offline", action="store_true", help="do not look trivial names up in PubChem")
    one.set_defaults(func=labels.run, rules=RULES)

    table = commands.add_parser("compounds", help="list the compounds in an S3 bucket, each with its samples",
                                description=compounds.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    table.add_argument("--bucket", required=True)
    table.add_argument("--look-up", action="store_true",
                       help="send CAS numbers without a structure to the Cheminformatics Microservice and PubChem")
    table.set_defaults(func=compounds.run, rules=RULES)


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
