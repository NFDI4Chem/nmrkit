"""NMRKit command line.

Usage: python -m app.cli dataset {plan,register,add,import,rebuild,run,check,verify,bag,bag-bucket,validate,sync,list,compounds,quickcheck} --root ROOT ...
       python -m app.cli hose {build,cumulative,predict} ...

To add a group of commands, write a function like add_dataset_commands and call it in main.
Exit codes: 0 clean, 1 at least one sample has a problem, 2 usage error.
"""

import argparse
import importlib
import os
import sys
from pathlib import Path

from app.modules import dataset
from app.modules.dataset import anonymise, bags, bucket_bags, compounds, grouping, importer, reader, registry, storage
from app.modules.dataset.sources import SOURCES
from app.modules.dataset.common import RULES, UsageError, load_rules


QUICKCHECK_HELP = "Compare the peaks of each compound's 1D spectra with predicted shifts, and store reports in quickcheck/."


def run_quickcheck(a, rules) -> int:
    try:
        from app.modules.quickcheck.run import quickcheck  # only this command needs RDKit and Java
    except ImportError as e:
        raise UsageError(f"quickcheck needs RDKit, jpype1 and pystow: {e}") from e
    return quickcheck(a, rules)


HOSE_HELP = "Results go to hose/ in the bucket: compounds.csv, shifts.csv.gz, corpus.sqlt.gz and summary.json. See docs/src/modules/hose.md."


def run_hose(name: str):
    def run(a, rules) -> int:
        try:
            module = importlib.import_module(f"app.modules.hose.{name}")  # only these commands need RDKit, Java and lwreg
        except ImportError as e:
            raise UsageError(f"hose {name} needs RDKit, numpy, jpype1 and pystow: {e}") from e
        return getattr(module, name)(a, rules)
    return run


def run_hmbc(module: str, name: str):
    def run(a, rules) -> int:
        try:
            found = importlib.import_module(f"app.modules.hmbc.{module}")
        except ImportError as e:
            raise UsageError(f"hmbc needs RDKit, numpy and scipy: {e}") from e
        return getattr(found, name)(a, rules)
    return run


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

    quick = commands.add_parser("quickcheck", help="check for each compound whether its spectra fit its structure, and store reports",
                                description=QUICKCHECK_HELP, formatter_class=argparse.RawDescriptionHelpFormatter)
    quick.add_argument("ids", nargs="*", metavar="COMPOUND_ID")
    quick.add_argument("--bucket", required=True)
    quick.add_argument("--root", required=True, help="folder for temporary files")
    quick.add_argument("--source", nargs="+", metavar="NAME", help="all compounds with a sample in these collections")
    quick.add_argument("--all", action="store_true")
    quick.add_argument("--limit", type=int, help="only the first of the chosen compounds")
    quick.add_argument("--force", action="store_true", help="pick peaks again that were picked before")
    quick.add_argument("--jobs", type=int, default=os.cpu_count() or 1, help="samples to read at the same time")
    quick.add_argument("--peaks-only", action="store_true", help="collect the peaks in quickcheck/peaks/ and stop")
    quick.set_defaults(func=run_quickcheck, rules=RULES)

    table = commands.add_parser("compounds", help="list the compounds in an S3 bucket, each with its samples",
                                description=compounds.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    table.add_argument("--bucket", required=True)
    table.add_argument("--look-up", action="store_true",
                       help="send CAS numbers without a structure to the Cheminformatics Microservice and PubChem")
    table.set_defaults(func=compounds.run, rules=RULES)


def add_hose_commands(groups) -> None:
    group = groups.add_parser("hose", help="HOSE codes of the dataset's compounds, and shifts predicted from them")
    commands = group.add_subparsers(dest="command", required=True)

    build = commands.add_parser("build", help="register the compounds, and build the table from HOSE code to measured shifts",
                                description=HOSE_HELP, formatter_class=argparse.RawDescriptionHelpFormatter)
    build.add_argument("--bucket", required=True)
    build.add_argument("--root", required=True, help="folder for the results and for what a second run can use again")
    build.add_argument("--upload", action="store_true", help="store the results in hose/ in the bucket")
    build.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    build.add_argument("--nmrshiftdb2", type=Path, metavar="FILE", help="nmrshiftdb2withsignals.sd; downloaded if not given")
    build.add_argument("--without-nmrshiftdb2", action="store_true", help="use the dataset's own spectra only")
    build.add_argument("--csp5", action="store_true",
                       help="match peaks with atoms by the shifts that the neural network CSP5 expects; needs the csp5 package")
    build.set_defaults(func=run_hose("build"), rules=RULES)

    group = commands.add_parser("testgroup", help="choose, once, the papers and compounds that every error is measured on")
    group.add_argument("--bucket", required=True)
    group.add_argument("--root", required=True, help="the folder that hose build used; its corpus.sqlt is read")
    group.add_argument("--upload", action="store_true", help="store the list as hose/test-group.csv in the bucket")
    group.set_defaults(func=run_hose("testgroup"), rules=RULES)

    cumulative = commands.add_parser("cumulative", help="one table of the measured shifts and the predicted ones of the COCONUT natural products")
    cumulative.add_argument("--root", required=True, help="the folder that hose build used; its corpus.sqlt is read")
    cumulative.add_argument("--bucket", help="where --upload stores cumulative.sqlt.gz")
    cumulative.add_argument("--upload", action="store_true", help="store the result in hose/ in the bucket")
    cumulative.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    cumulative.add_argument("--coconut", type=Path, metavar="FILE", help="the Parquet file with the shifts; downloaded if not given")
    cumulative.add_argument("--nmrexp", type=Path, nargs="+", metavar="FILE", help="Parquet files with the assigned shifts of NMRexp, see external.py")
    cumulative.add_argument("--dft8k", type=Path, nargs="+", metavar="FILE", help="the same with the calculated shifts of DFT8K")
    cumulative.set_defaults(func=run_hose("cumulative"), rules=RULES)

    papers = commands.add_parser("nmrexp", help="match the peak lists of NMRexp, read from papers, with atoms; needs the csp5 package")
    papers.add_argument("--source", type=Path, required=True, metavar="FILE", help="NMRexp_with_ids.parquet, from doi 10.5281/zenodo.23668018")
    papers.add_argument("--root", required=True, help="the parts are stored in nmrexp/ in this folder; those that are there are not made again")
    papers.add_argument("--without", type=Path, metavar="FILE", help="test-group.csv: papers and constitutions to leave out")
    papers.add_argument("--first", type=int, default=0, help="number of the first part")
    papers.add_argument("--last", type=int, help="number of the part to stop before")
    papers.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    papers.set_defaults(func=run_hose("nmrexp"), rules=RULES)

    predict = commands.add_parser("predict", help="predict the 13C and 1H shifts of a structure")
    predict.add_argument("smiles")
    predict.add_argument("--database", required=True, help="cumulative.sqlt, written by hose cumulative, or corpus.sqlt, written by hose build")
    predict.add_argument("--table", choices=("cumulative", "all", "dataset", "nmrshiftdb2"),
                         help="the shifts to predict from; if not given, all that the file has")
    predict.add_argument("--json", action="store_true")
    predict.set_defaults(func=run_hose("predict"), rules=RULES)


def add_hmbc_commands(groups) -> None:
    group = groups.add_parser("hmbc", help="learn which HMBC peaks come from 2 or 3 bonds, for structure elucidation")
    commands = group.add_subparsers(dest="command", required=True)

    collect = commands.add_parser("collect", help="describe and label the HMBC peaks of the samples whose structure is known; only reads the bucket")
    collect.add_argument("--bucket", required=True)
    collect.add_argument("--root", required=True, help="the folder of hose build --csp5, with corpus.sqlt and csp5.sqlt; the result is written there")
    collect.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    collect.add_argument("--limit", type=int, help="only the first samples")
    collect.add_argument("--picked", action="store_true", help="use the peaks of hmbc pick instead of the stored ones")
    collect.set_defaults(func=run_hmbc("collect", "collect"), rules=RULES)

    learn = commands.add_parser("learn", help="learn from them, and compare with simple rules on the fixed test group; needs lightgbm")
    learn.add_argument("--root", required=True, help="the folder of hmbc collect; the model and the report are written there")
    learn.set_defaults(func=run_hmbc("learn", "learn"), rules=RULES)

    pick = commands.add_parser("pick", help="pick the HMBC peaks again with lower limits, for hmbc collect --picked; only reads the bucket")
    pick.add_argument("--bucket", required=True)
    pick.add_argument("--root", required=True, help="folder for the peaks; a second run goes on where the first stopped")
    pick.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    pick.add_argument("--limit", type=int, help="only the first samples")
    pick.set_defaults(func=run_hmbc("pick", "pick"), rules=RULES)

    scored = commands.add_parser("list", help="one list with the score of each picked HMBC peak of all samples, for structure elucidation")
    scored.add_argument("--bucket", required=True)
    scored.add_argument("--root", required=True, help="the folder of hmbc pick and hmbc learn")
    scored.add_argument("--upload", action="store_true", help="store it as hmbc/peaks.csv.gz in the bucket")
    scored.set_defaults(func=run_hmbc("scored", "scored"), rules=RULES)

    score = commands.add_parser("score", help="how likely each HMBC peak of a sample is real, without its structure; needs lightgbm")
    score.add_argument("peaks", help="peaks of the sample, as quickcheck/peaks/<sample id>.json has them")
    score.add_argument("--formula", required=True)
    score.add_argument("--model", required=True, help="hmbc-model.json, written by hmbc learn")
    score.set_defaults(func=run_hmbc("learn", "score_file"), rules=RULES)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.cli")
    groups = parser.add_subparsers(dest="group", required=True)
    add_dataset_commands(groups)
    add_hose_commands(groups)
    add_hmbc_commands(groups)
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
