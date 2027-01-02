"""The daily look for new data, with a made-up bucket and without running the commands it starts."""
import argparse
import datetime as dt
import json

import pytest

from app.modules.dataset import daily, importer
from app.modules.dataset.common import RULES, UsageError, load_rules
from app.modules.dataset.registry import INDEX_COLUMNS
from app.modules.dataset.small import not_small
from app.modules.dataset.sources import Sample, acs
from app.modules.dataset.tables import read_table, table_bytes
from tests.test_dataset_acs import Here, Web
from tests.test_dataset_import import FakeS3

DAY = daily.today().isoformat()
OLD = {"id": "NOLD00001", "source": "acs-joc", "source_path": "10.1/old#1", "doi": "10.1/old", "added": "2026-12-27", "anonymised": "clean"}


class Steps:
    """Instead of each import, adds the given samples to the index."""

    large: dict = {}

    def __init__(self, s3, comes, fails=()):
        self.s3, self.comes, self.fails, self.results, self.commands = s3, comes, fails, [], []

    def stop(self, *_):
        pass

    def run(self, name, *command):
        self.commands.append(command)
        if command[0] == "import":
            rows = read_table(self.s3, "b", importer.ORIGINAL)[0]
            new = [{"id": f"N{command[1][-4:].upper().replace('-', '0')}{n:04}", "source": command[1], "source_path": f"{command[1]}{n}", "doi": "10.1/new",
                    "added": DAY, "anonymised": "clean", "review": acs.NO_STRUCTURE.format("3a") if command[1].startswith("acs") else ""}
                   for n in range(self.comes.get(command[1], 0))]
            self.s3.put_object("b", importer.ORIGINAL, table_bytes(rows + new, INDEX_COLUMNS))
            for r in new:
                for folder in ("original", "anonymised"):
                    self.s3.put_object("b", f"{folder}/{r['id']}/x", b"x")
        self.results.append({"step": name, "result": "failed" if name in self.fails else "ok", "last_line": "said so", "not_small": self.large.get(name, [])})
        return name not in self.fails


@pytest.fixture
def start(tmp_path, monkeypatch):
    s3 = FakeS3()
    s3.put_object("b", importer.ORIGINAL, table_bytes([OLD], INDEX_COLUMNS))
    monkeypatch.setattr(daily, "storage_free", lambda _: 1e12)
    monkeypatch.setattr(daily, "DISK_FREE", 0)
    monkeypatch.setattr(daily, "look", lambda rows, state, cache: (
        [{"source": "acs-jacs", "address": "10.1/jacs", "title": "T", "published": DAY, "experiments": 4}], ["acs-jacs"], []))

    def run(comes, fails=(), **options):
        steps = Steps(s3, comes, fails)
        a = argparse.Namespace(**{"root": tmp_path, "bucket": "b", "check": False, "sources": list(daily.AUTOMATIC), "resume": [], "most": 5,
                                  "hours": 1, "jobs": 1, **options})
        code = daily.run(a, None, s3=s3, steps=steps)
        return code, steps, json.loads(s3.objects("b")[daily.LATEST]), json.loads(s3.objects("b")[daily.STATE])

    return s3, run


def test_new_samples_go_through_all_steps(start):
    s3, run = start
    code, steps, report, state = run({"acs-joc": 2, "nmrxiv": 1})
    assert code == 0 and report["status"] == "ok"
    assert [c[0] for c in steps.commands] == ["import"] * 4 + ["match", "compounds", "bag-bucket"]
    joc = next(c for c in steps.commands if c[:2] == ("import", "acs-joc"))
    assert joc[joc.index("--since") + 1] == "2026-12-24"  # some days before the last import
    assert steps.commands[4][-1] == "10.1/new"
    assert "NOLD00001" not in steps.commands[6] and len([x for x in steps.commands[6] if x.startswith("N")]) == 3
    assert report["new"]["samples"] == 3 and report["new"]["by_source"] == {"acs-joc": 2, "nmrxiv": 1}
    assert state["looked"]["acs-joc"] == DAY and state["started"] == DAY
    assert [r["address"] for r in read_table(s3, "b", daily.WAITING)[0]] == ["10.1/jacs"]


def test_a_failed_import_is_reported_and_looked_at_again(start):
    _, run = start
    code, steps, report, state = run({"nmrxiv": 1}, fails=("import acs-joc",))
    assert code == 1 and report["status"] == "attention" and "said so" in report["problems"][0]
    assert "acs-joc" not in state["looked"] and "nmrxiv" in state["looked"]
    assert steps.commands[-1][0] == "bag-bucket"  # the others go on


def test_a_flood_of_samples_pauses_the_source(start):
    _, run = start
    assert run({"chemotion": 6})[3]["paused"] == {"chemotion": DAY}
    _, steps, report, _ = run({})
    assert ("import", "chemotion") not in [c[:2] for c in steps.commands] and "paused" in report["problems"][0]
    _, steps, report, state = run({}, resume=["chemotion"])
    assert ("import", "chemotion") in [c[:2] for c in steps.commands] and not state["paused"]


def test_nothing_is_imported_when_the_storage_is_nearly_full(start, monkeypatch):
    s3, run = start
    monkeypatch.setattr(daily, "storage_free", lambda _: 1e9)
    s3.put_object("b", daily.STATE, b"{}")
    code, steps, report, _ = run({"nmrxiv": 1})
    assert code == 1 and report["status"] == "failed" and not steps.commands and "nothing imported" in report["problems"][0]


def test_two_runs_at_once_are_refused(start, tmp_path):
    import fcntl
    with open(tmp_path / "lock", "w") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        with pytest.raises(UsageError):
            start[1]({})


def test_what_waits_leaves_the_list_once_imported():
    old = [{"source": "acs-jacs", "address": "10.1/a", "found": "2027-01-01"}, {"source": "zenodo", "address": "https://zenodo.org/records/7", "found": "x"}]
    rows = [{"source": "zenodo", "source_path": "7/3a", "doi": ""}]
    left = daily.still_waiting(old, [{"source": "acs-jacs", "address": "10.1/a"}, {"source": "acs-jacs", "address": "10.1/b"}], rows)
    assert [(r["address"], r["found"]) for r in left] == [("10.1/a", "2027-01-01"), ("10.1/b", DAY)]


def test_only_small_molecules_are_taken():
    assert not not_small(Sample("a", title="3a", smiles="CCO", credit="A. Person; Synthesis of a P-glycoprotein inhibitor by solid-phase synthesis"))
    assert "g/mol" in not_small(Sample("a", smiles="CCO; " + "C" * 120))
    assert "open ends" in not_small(Sample("a", smiles="*CC*"))
    assert "Homopolymers" in not_small(Sample("a", title="3a", credit="Easy Access to Conjugated Homopolymers"))
    assert not_small(Sample("a", title="crude NMR of 3a"))
    assert not not_small(Sample("a", smiles="CCO"), True)
    assert "no compound" in not_small(Sample("a"), True) and "2 compounds" in not_small(Sample("a", smiles="CCO; CCC"), True)


def test_what_is_not_small_waits_for_a_look(start, monkeypatch):
    s3, run = start
    monkeypatch.setattr(Steps, "large", {"import nmrxiv": ["https://nmrxiv.org/S9: 6512 g/mol"]})
    code, _, report, _ = run({})
    assert code == 0 and report["not_small"] == 1
    row = next(r for r in read_table(s3, "b", daily.WAITING)[0] if r["source"] == "nmrxiv")
    assert row["address"] == "https://nmrxiv.org/S9" and "6512" in row["title"]


def test_the_importer_leaves_out_what_is_not_small(tmp_path, capsys):
    from app.modules.dataset.sources import Source

    class Large(Source):
        name = "nmrxiv"

        def samples(self, known):
            yield Sample("big", smiles="C" * 120)
            yield Sample("late", smiles="CCO")

        def fetch(self, sample, folder):
            sample.smiles = "C" * 120

    s3 = FakeS3()
    a = argparse.Namespace(root=str(tmp_path), bucket="b", rules=RULES, limit=None, only=None, workers=1, small=True)
    assert importer.run_import(a, load_rules(RULES), s3=s3, source=Large()) == 0
    assert capsys.readouterr().out.count(importer.NOT_SMALL) == 2 and importer.ORIGINAL not in s3.objects("b")


def test_steps_stop_in_time_and_keep_what_failed(tmp_path, monkeypatch):
    log = tmp_path / "log"
    (tmp_path / "tmp").mkdir()
    steps = daily.Steps(argparse.Namespace(hours=1, root=tmp_path), log)
    assert not steps.run("list", "list", "--root", str(tmp_path / "missing"), "--no-such-option")
    assert steps.results[0]["result"] == "failed" and "no-such-option" in steps.results[0]["last_line"]
    steps.until = 0
    assert not steps.run("late", "list")
    assert "no time left" in steps.results[1]["result"]


def test_since_reads_only_papers_that_changed(tmp_path, monkeypatch):
    web, s3 = Web(), FakeS3()
    monkeypatch.setattr(acs, "ask", web.ask)

    def run(since, cache):
        source = acs.Joc(tmp_path / cache)
        source.readers = Here()
        web.asked.clear()
        a = argparse.Namespace(root=str(tmp_path / "work"), bucket="b", rules=RULES, limit=None, only=None, workers=1, merge_every=10, since=since)
        assert importer.run_import(a, load_rules(RULES), s3=s3, source=source) == 0
        return [u for u in web.asked if u.startswith("https://files/")], len(read_table(s3, "b", importer.ORIGINAL)[0])

    assert run("2020-01-02", "one") == ([], 0)
    assert run("2020-01-01", "one")[1] == 2
    assert run("2020-01-01", "empty") == ([], 2)  # the same version is in the index, so an empty cache costs no download
    with pytest.raises(UsageError):
        run("yesterday", "one")
    assert acs.Joc(tmp_path / "three").since == ""


def test_since_goes_back_some_days():
    assert daily.since({"looked": {"x": "2027-01-10"}}, "x", []) == "2027-01-07"
    assert daily.since({}, "new", []) == (daily.today() - dt.timedelta(days=daily.OVERLAP)).isoformat()
