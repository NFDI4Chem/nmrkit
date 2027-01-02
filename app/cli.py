"""NMRKit command line.

Usage: python -m app.cli dataset {plan,register,add,import,rebuild,run,check,verify,bag,bag-bucket,validate,sync,
                                  list,compounds,quickcheck,browse,challenge,paper-formulas,labels,match,zenodo-structures,mnova,
                                  stats,formulas,review,daily,history} --root ROOT ...
       python -m app.cli hose {build,cumulative,predict,diversity,nmrexp,learn} ...
       python -m app.cli ailsa {publish,enter} ...
       python -m app.cli matches {find,enter} ...

To add a group of commands, write a function like add_dataset_commands and call it in main.
Exit codes: 0 clean, 1 at least one sample has a problem, 2 usage error.
"""

import argparse
import getpass
import importlib
import os
import sys
from pathlib import Path

from app.modules import dataset, history, paper_formulas
from app.modules.dataset import (
    anonymise, articles, bags, bucket_bags, compounds, daily, drawings, formulas, grouping, importer, labels, match,
    reader, registry, stats, stats_page, storage, withhold,
)
from app.modules.dataset.mnova import collect
from app.modules.dataset.common import RULES, UsageError, load_rules
from app.modules.dataset.sources import SOURCES, zenodo


def publish_challenge(a, rules) -> int:
    from app.modules import challenge
    return challenge.publish(a, rules)


def browse_samples(a, rules) -> int:
    from app.modules import dataset_browser  # the other commands work without FastAPI
    return dataset_browser.browse(a, rules)


QUICKCHECK_HELP = "Compare the peaks of each compound's 1D spectra with predicted shifts, and store reports in quickcheck/."


CHALLENGE_HELP = "Store the formulas that papers print for samples without a compound in challenge/formulas.csv, for the challenge page of browse. " \
                 "Grades A and B whose mass fits are kept."


def run_quickcheck(a, rules) -> int:
    try:
        from app.modules.quickcheck.run import quickcheck  # only this command needs RDKit and DuckDB
    except ImportError as e:
        raise UsageError(f"quickcheck needs RDKit, duckdb and numpy: {e}") from e
    return quickcheck(a, rules)


HOSE_HELP = "Results go to hose/ in the bucket: compounds.csv, shifts.csv.gz, corpus.sqlt.gz and summary.json. See docs/src/modules/hose.md."


NETWORKS = ["flat", "3D", "3D and solvent", "3D, without automatic matches"]  # as in hose/network/training.py, which needs torch


def run_hose(name: str):
    def run(a, rules) -> int:
        try:
            module = importlib.import_module(f"app.modules.hose.{name}")  # only these commands need RDKit, Java and lwreg
        except ImportError as e:
            raise UsageError(f"hose {name} needs RDKit, numpy, jpype1 and pystow: {e}") from e
        return getattr(module, name)(a, rules)
    return run


REVIEW_HELP = "Look for faults a spectroscopist would notice, in signals, scales, solvents, peaks and structures."


def run_review(a, rules) -> int:
    try:
        from app.modules.review.run import review  # needs RDKit, which the other commands do not
    except ImportError as e:
        raise UsageError(f"review needs RDKit: {e}") from e
    return review(a, rules)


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
    fetch.add_argument("--part", metavar="K/N", help="only the K-th of N parts of a journal; several parts can run at the same time")
    fetch.add_argument("--since", metavar="DATE", help="only papers whose files were added or changed from this day on; for journals")
    fetch.add_argument("--small", action="store_true", help="leave out, and name, what does not look like a small molecule in solution")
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

    remote = commands.add_parser("bag-bucket", help="build the bags of an S3 bucket, without a local copy of the dataset",
                                 description=bucket_bags.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    remote.add_argument("bucket")
    remote.add_argument("ids", nargs="*")
    remote.add_argument("--source", nargs="+", metavar="NAME", help="all samples of these collections")
    remote.add_argument("--all", action="store_true")
    remote.add_argument("--force", action="store_true", help="rebuild bags that are up to date")
    remote.add_argument("--jobs", type=int, default=os.cpu_count() or 1, help="samples to build at the same time")
    remote.set_defaults(func=bucket_bags.bag_bucket)

    out = commands.add_parser("withhold", help="take samples out of an S3 bucket's dataset, with a reason for each; what was received stays",
                              description=withhold.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    out.add_argument("list", type=Path, help="CSV file with the columns id and why")
    out.add_argument("--bucket", required=True)
    out.add_argument("--jobs", type=int, default=16, help="samples to clear at the same time")
    out.add_argument("--dry-run", action="store_true", help="only check the list")
    out.set_defaults(func=withhold.withhold)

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

    browse = commands.add_parser("browse", help="open a web app to look at standardised samples and add metadata")
    where = browse.add_mutually_exclusive_group(required=True)
    where.add_argument("--root", help="folder laid out like the dataset bucket")
    where.add_argument("--bucket", help="S3 bucket; needs the AWS_ variables, as sync does")
    browse.add_argument("--port", type=int, default=8765)
    browse.add_argument("--author", default=os.environ.get("DATASET_AUTHOR") or getpass.getuser(),
                        help="name to store with your votes and metadata (or set DATASET_AUTHOR; else your account name)")
    browse.add_argument("--user-header", default=os.environ.get("DATASET_USER_HEADER", ""), metavar="NAME",
                        help="request header in which a server with a login passes on who it is, instead of --author; "
                             "that server must replace what visitors send in it (or set DATASET_USER_HEADER)")
    browse.add_argument("--signin", action="store_true", default=bool(os.environ.get("DATASET_SIGNIN")),
                        help="people sign in with app/modules/signin.py, so show who is signed in, and a way out (or set DATASET_SIGNIN)")
    browse.add_argument("--statistics-url", default=os.environ.get("DATASET_STATISTICS_URL", ""),
                        help="page with statistics, to link at the top while the dataset has no statistics/page.html (or set DATASET_STATISTICS_URL)")
    browse.add_argument("--nutmeg-url", default=os.environ.get("DATASET_NUTMEG_URL", "https://nutmeg.nmrxiv.org"),
                        help="Nutmeg server to link, also from the compounds it has calculated spectra of; empty for none (or set DATASET_NUTMEG_URL)")
    browse.add_argument("--uploads", type=Path, default=os.environ.get("DATASET_UPLOADS") or None, metavar="DIR",
                        help="folder for spectra that people upload to check them; without it the page is not there. Needs nmr-cli (or set DATASET_UPLOADS)")
    browse.add_argument("--nmrxiv-url", default=os.environ.get("NMRXIV_URL", ""),
                        help="nmrXiv to which people can submit the uploads that pass, which publishes them; needs --transfer-bucket (or set NMRXIV_URL)")
    browse.add_argument("--transfer-bucket", default=os.environ.get("NMRXIV_TRANSFER_BUCKET", ""),
                        help="S3 bucket from which nmrXiv fetches each submitted sample; it is deleted there afterwards (or set NMRXIV_TRANSFER_BUCKET)")
    browse.add_argument("--site-url", default=os.environ.get("DATASET_SITE_URL", "https://nmr-data.nmrxiv.org"), help="address of this browser, for nmrXiv")
    browse.set_defaults(func=browse_samples, rules=RULES)

    challenge = commands.add_parser("challenge", help="store the formulas of samples without a compound, for the challenge page of browse",
                                    description=CHALLENGE_HELP, formatter_class=argparse.RawDescriptionHelpFormatter)
    challenge.add_argument("table", type=Path, help="CSV with sample_id, printed_formula, neutral_formula, grade and mass_fits")
    challenge.add_argument("--bucket", required=True)
    challenge.add_argument("--dry-run", action="store_true", help="count, and write nothing")
    challenge.set_defaults(func=publish_challenge, rules=RULES)

    printed = commands.add_parser("paper-formulas", help="read the formulas that papers print for samples without a structure, for challenge",
                                  description=paper_formulas.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    printed.add_argument("texts", type=Path, help="folder with the text of the supporting information")
    printed.add_argument("table", type=Path, help="CSV to write, for `dataset challenge`")
    printed.add_argument("--bucket", required=True)
    printed.add_argument("--papers", nargs="+", metavar="DOI", help="only these papers")
    printed.add_argument("--jobs", type=int, default=os.cpu_count() or 1, help="papers to read at the same time")
    printed.set_defaults(func=paper_formulas.run, rules=RULES)

    quick = commands.add_parser("quickcheck", help="check for each compound whether its spectra fit its structure, and store reports",
                                description=QUICKCHECK_HELP, formatter_class=argparse.RawDescriptionHelpFormatter)
    quick.add_argument("ids", nargs="*", metavar="COMPOUND_ID")
    quick.add_argument("--bucket", required=True)
    quick.add_argument("--root", required=True, help="folder for temporary files")
    quick.add_argument("--tables", metavar="FOLDER", help="folder with the unpacked files of the HOSE table: corpus.sqlt, cumulative.sqlt, csp5.sqlt and *-codes.parquet")
    quick.add_argument("--source", nargs="+", metavar="NAME", help="all compounds with a sample in these collections")
    quick.add_argument("--all", action="store_true")
    quick.add_argument("--limit", type=int, help="only the first of the chosen compounds")
    quick.add_argument("--force", action="store_true", help="pick peaks again that were picked before")
    quick.add_argument("--jobs", type=int, default=os.cpu_count() or 1, help="samples to read at the same time")
    quick.add_argument("--peaks-only", action="store_true", help="collect the peaks in quickcheck/peaks/ and stop")
    quick.set_defaults(func=run_quickcheck, rules=RULES)

    one = commands.add_parser("labels", help="find the structures behind the compound numbers of a paper",
                              description=labels.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    one.add_argument("labels", nargs="+", help="as in the folder names, e.g. 3aa or 'Compound 4 (denigrin G)'")
    one.add_argument("--doi", default="", help="of the paper")
    one.add_argument("--pdf", nargs="*", type=Path, default=[], help="supporting information")
    one.add_argument("--structures", nargs="*", type=Path, default=[], help="structure files, or folders with some")
    one.add_argument("--offline", action="store_true", help="do not look trivial names up in PubChem")
    one.set_defaults(func=labels.run, rules=RULES)

    fill = commands.add_parser("zenodo-structures", help="look again for the structures of samples imported from Zenodo or for a journal",
                               description=zenodo.fill_in.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    fill.add_argument("--bucket", required=True)
    fill.add_argument("--cache", required=True, type=Path, help="as for the import; may hold structures.csv and papers/<record>/*.pdf")
    fill.add_argument("--source", choices=["zenodo", "angewandte", "journals", "imperial"], default="zenodo")
    fill.add_argument("--dry-run", action="store_true", help="only show what would be filled in")
    fill.set_defaults(func=zenodo.fill_in, rules=RULES)
    documents = commands.add_parser("mnova", help="read MestReNova documents: metadata, multiplets, assignments, structures",
                                    description=collect.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    documents.add_argument("files", nargs="*", type=Path, help="print what these documents hold, and stop")
    documents.add_argument("--bucket", help="read all documents of the dataset in this S3 bucket")
    documents.add_argument("--source", help="only the samples of this source")
    documents.add_argument("--root", type=Path, help="folder for the tables")
    documents.add_argument("--upload", action="store_true", help="copy the tables to mnova/ in the bucket")
    documents.add_argument("--workers", type=int, default=os.cpu_count(), help="processes; each reads several files at once")
    documents.set_defaults(func=collect.run, rules=RULES)

    look = commands.add_parser("review", help="look for faults a spectroscopist would notice, and list them with a fix",
                               description=REVIEW_HELP, formatter_class=argparse.RawDescriptionHelpFormatter)
    look.add_argument("ids", nargs="*", metavar="SAMPLE_ID")
    look.add_argument("--bucket", required=True)
    look.add_argument("--source", nargs="+", metavar="NAME", help="all samples of these collections")
    look.add_argument("--all", action="store_true")
    look.add_argument("--force", action="store_true", help="read samples again that have not changed")
    look.add_argument("--jobs", type=int, default=os.cpu_count() or 1, help="processes to use")
    look.set_defaults(func=run_review, rules=RULES)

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

    nightly = commands.add_parser("daily", help="look for new data at the sources, import it, and do all steps that follow",
                                  description=daily.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    nightly.add_argument("--bucket", required=True)
    nightly.add_argument("--root", required=True, type=Path, help="folder for work in progress, logs and lists; keep it between runs")
    nightly.add_argument("--check", action="store_true", help="only show what is new, and change nothing")
    nightly.add_argument("--sources", nargs="+", default=list(daily.AUTOMATIC), choices=daily.AUTOMATIC, metavar="NAME",
                         help=f"import from these only, of {', '.join(daily.AUTOMATIC)}")
    nightly.add_argument("--resume", nargs="+", default=[], choices=daily.AUTOMATIC, metavar="NAME", help="import again from a source that was paused")
    nightly.add_argument("--most", type=int, default=daily.MOST, metavar="N",
                         help=f"a source with more new samples than this in one run is paused after them ({daily.MOST})")
    nightly.add_argument("--hours", type=float, default=5, help="start no further step after this time (5)")
    nightly.add_argument("--jobs", type=int, default=2, help="samples to work on at the same time (2)")
    nightly.set_defaults(func=daily.run, rules=RULES)

    past = commands.add_parser("history", help="show what was changed in a sample, and record changes that were missed",
                               description=history.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    past.add_argument("ids", nargs="*", metavar="ID", help="samples (N...) or compounds (C...)")
    past.add_argument("--bucket", required=True)
    past.add_argument("--json", action="store_true", help="print the lines as they are stored")
    past.add_argument("--catch-up", action="store_true", help="write down the changes since the last catch-up that no line explains")
    past.add_argument("--add", type=Path, metavar="FILE", help="add earlier changes from a file with lines as --json prints them, each with an id")
    past.set_defaults(func=history.run, rules=RULES)

    for command in commands.choices.values():
        command.add_argument("--by", default="", help="your name, for the history of the samples (or set DATASET_AUTHOR; else your name in git)")
        command.add_argument("--why", default="", help="the reason for the change, for the history of the samples")


def run_diversity(a, rules) -> int:
    try:
        from app.modules.diversity.run import diversity
    except ImportError as e:
        raise UsageError(f"hose diversity needs RDKit, numpy, jpype1, pystow and umap-learn: {e}") from e
    return diversity(a, rules)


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

    extend = commands.add_parser("extend", help="let an unpacked table know compounds added since it was built, for the quick check; needs the csp5 package")
    extend.add_argument("--bucket", required=True)
    extend.add_argument("--root", required=True, help="the folder with corpus.sqlt and csp5.sqlt; both are changed, the bucket is not")
    extend.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    extend.set_defaults(func=run_hose("extend"), rules=RULES)

    cumulative = commands.add_parser("cumulative", help="one table of the measured shifts and the predicted ones of the COCONUT natural products")
    cumulative.add_argument("--root", required=True, help="the folder that hose build used; its corpus.sqlt is read")
    cumulative.add_argument("--bucket", help="where --upload stores cumulative.sqlt.gz")
    cumulative.add_argument("--upload", action="store_true", help="store the result in hose/ in the bucket")
    cumulative.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    cumulative.add_argument("--coconut", type=Path, metavar="FILE", help="the Parquet file with the shifts; downloaded if not given")
    cumulative.add_argument("--nmrexp", type=Path, nargs="+", metavar="FILE", help="Parquet files with the assigned shifts of NMRexp, see external.py")
    cumulative.add_argument("--nmrexp-lists", type=Path, metavar="FILE", help="NMRexp_with_ids.parquet, to add how the 1H signals are split, with J")
    cumulative.add_argument("--dft8k", type=Path, nargs="+", metavar="FILE", help="the same with the calculated shifts of DFT8K")
    cumulative.set_defaults(func=run_hose("cumulative"), rules=RULES)

    diverse = commands.add_parser("diversity", help="how different the compounds and their atoms are, as an interactive page")
    diverse.add_argument("--bucket", required=True)
    diverse.add_argument("--database", required=True, help="corpus.sqlt, written by hose build")
    diverse.add_argument("--root", required=True, help="folder for the results and for what a second run can use again")
    diverse.add_argument("--nmrshiftdb2", type=Path, metavar="FILE", help="nmrshiftdb2withsignals.sd; downloaded if not given")
    diverse.add_argument("--coconut", type=Path, metavar="FILE", help="Parquet file of doi 10.5281/zenodo.24872451, to compare with natural products")
    diverse.add_argument("--nmrexp", type=Path, metavar="FILE", help="hose/nmrexp-codes.parquet of the bucket, to count the shifts of NMRexp as known")
    diverse.add_argument("--coconut-sample", type=int, default=5000, metavar="N", help="compounds of COCONUT to compare with (default 5000)")
    diverse.add_argument("--geometries", nargs="?", const="all", choices=("all", "ready"),
                         help="also calculate 3D structures, which takes hours the first time; with ready, only show those calculated before")
    diverse.add_argument("--upload", action="store_true", help="store the results in the bucket")
    diverse.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    diverse.set_defaults(func=run_diversity, rules=RULES)

    learn = commands.add_parser("learn", help="test whether a neural network learns shifts from 3D surroundings, and compare it with the table")
    learn.add_argument("--database", required=True, help="corpus.sqlt, written by hose build with the test group")
    learn.add_argument("--root", required=True, help="folder for the results and for what a second run can use again")
    learn.add_argument("--geometries", type=Path, metavar="FILE", help="conformers.sqlt of hose diversity; what is not in it is calculated")
    learn.add_argument("--nmrshiftdb2", type=Path, metavar="FILE", help="nmrshiftdb2withsignals.sd; downloaded if not given")
    learn.add_argument("--csp5", type=Path, metavar="FILE", help="also compare with CSP5; its predictions are kept in this file, csp5.sqlt of hose build will do")
    learn.add_argument("--variants", nargs="+", choices=NETWORKS, default=NETWORKS, metavar="NAME", help=f"networks to train: {'; '.join(NETWORKS)}")
    learn.add_argument("--epochs", type=int, default=12)
    learn.add_argument("--seeds", type=int, default=1, help="trainings of each network, whose predictions are averaged")
    learn.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    learn.set_defaults(func=run_hose("learn"), rules=RULES)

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
    predict.add_argument("--csp5", action="store_true", help="join the shifts of the table with those of the neural network CSP5; needs the csp5 package")
    predict.add_argument("--solvent", default="", help="for CSP5, such as CDCl3 or DMSO-d6")
    predict.add_argument("--json", action="store_true")
    predict.set_defaults(func=run_hose("predict"), rules=RULES)


def publish_ailsa(a, rules) -> int:
    from app.modules import ailsa_runs  # only this command needs RDKit
    return ailsa_runs.publish(a, rules)


ENTER_HELP = "Give samples without a compound the structures that AILSA proposed, once two named people have confirmed them, nobody disagrees and the paper " \
             "does not contradict them. Only shows what it would do, unless --apply is given. See docs/src/modules/ailsa.md."


def enter_ailsa(a, rules) -> int:
    from app.modules import ailsa_confirmed
    return ailsa_confirmed.enter(a, rules)


def add_ailsa_commands(groups) -> None:
    group = groups.add_parser("ailsa", help="blind runs of AILSA, which finds structures from NMR spectra")
    commands = group.add_subparsers(dest="command", required=True)

    publish = commands.add_parser("publish", help="compare finished runs with the true structures and make their pages for dataset browse, with AILSA's own programs")
    publish.add_argument("results", type=Path, help="the results folder of AILSA's blind_case_batch.py")
    publish.add_argument("--ailsa", type=Path, required=True, help="AILSA's repository, installed in its .venv")
    publish.add_argument("--data", type=Path, required=True, help="folder with the spectra that the runs were given, one folder for each case")
    publish.add_argument("--cases", type=Path, required=True, help="CSV file: case, id of the sample")
    publish.add_argument("--compounds", type=Path, help="original/compounds.csv")
    publish.add_argument("--samples", type=Path, help="original/compound-samples.csv")
    publish.add_argument("--proposals", action="store_true", help="the samples have no known compound: compare nothing, and ask people to confirm the structures")
    publish.add_argument("--out", type=Path, required=True, help="folder for the result, laid out like the dataset; it names the compounds")
    publish.add_argument("--title", default="", help="what was tested")
    publish.add_argument("--about", default="", help="how it was tested, in one or two sentences")
    publish.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    publish.add_argument("--bucket")
    publish.add_argument("--upload", action="store_true", help="store the result in ailsa/ in the bucket")
    publish.set_defaults(func=publish_ailsa, rules=RULES)

    enter = commands.add_parser("enter", help="give samples without a compound the proposed structures that two people have confirmed", description=ENTER_HELP)
    enter.add_argument("--bucket", required=True)
    enter.add_argument("--papers", type=Path, required=True, metavar="CSV", help="comparison of the proposals with the papers: case, verdict, note, ailsa_proposal")
    enter.add_argument("--apply", action="store_true", help="enter the structures; without it nothing is changed")
    enter.add_argument("--by", default="", help="your name, for the history of the samples (or set DATASET_AUTHOR; else your name in git)")
    enter.add_argument("--why", default="", help="the reason for the change, for the history of the samples")
    enter.set_defaults(func=enter_ailsa, rules=RULES)


FIND_HELP = "Compare the peaks of the samples without a compound with printed peak lists and with our named samples, and propose compounds " \
            "for people to confirm. Changes nothing in the dataset. See docs/src/modules/matching.md."


def find_matches(a, rules) -> int:
    from app.modules.matching import run  # only this command needs these packages
    return run.find(a, rules)


def enter_matches(a, rules) -> int:
    from app.modules.matching import confirmed
    return confirmed.enter(a, rules)


def add_matching_commands(groups) -> None:
    group = groups.add_parser("matches", help="name samples by comparing their spectra with those of known compounds")
    commands = group.add_subparsers(dest="command", required=True)

    find = commands.add_parser("find", help="propose compounds for the samples that have none", description=FIND_HELP)
    find.add_argument("--bucket", required=True)
    find.add_argument("--root", type=Path, required=True, help="folder for peaks and predictions, which are kept for the next run")
    find.add_argument("--printed", type=Path, required=True, metavar="PARQUET", help="NMRexp_10to24_1_1004.parquet from doi 10.5281/zenodo.17296666")
    find.add_argument("--source", nargs="+", metavar="NAME", help="only samples of these collections; the stored proposals for the others are kept")
    find.add_argument("--test", type=int, default=0, metavar="N", help="name N samples whose compound is known, and count how many are right; stores nothing")
    find.add_argument("--minutes", type=float, default=90, help="stop fetching peaks after this time; the next run goes on")
    find.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    find.add_argument("--upload", action="store_true", help="store the proposals in matches/ in the bucket")
    find.set_defaults(func=find_matches, rules=RULES)

    enter = commands.add_parser("enter", help="give samples the proposed structures that two people have confirmed; only shows what it would do, unless --apply is given")
    enter.add_argument("--bucket", required=True)
    enter.add_argument("--apply", action="store_true", help="enter the structures; without it nothing is changed")
    enter.add_argument("--by", default="", help="your name, for the history of the samples (or set DATASET_AUTHOR; else your name in git)")
    enter.add_argument("--why", default="", help="the reason for the change, for the history of the samples")
    enter.set_defaults(func=enter_matches, rules=RULES)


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
    add_ailsa_commands(groups)
    add_matching_commands(groups)
    add_hmbc_commands(groups)
    a = parser.parse_args(argv)
    if a.command == "add" and len(a.folders) > 1 and (a.name or a.cas or a.source_path or a.clues):
        parser.error("--name, --cas, --clues and --source-path need exactly one folder")
    if a.group == "dataset":
        history.begin(f"dataset {a.command}", a.by, a.why)
    try:
        return a.func(a, load_rules(a.rules))
    except UsageError as e:
        print(e, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
