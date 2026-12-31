"""ailsa publish, with stand-ins for AILSA's programs."""

import argparse
import contextlib
import datetime as dt
import gzip
import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

from app import cli
from app.modules import ailsa_record, ailsa_runs
from app.modules.dataset.common import UsageError
from tests.test_dataset_browser import FakeS3

GRADER = '''
import argparse, csv, json, os, pathlib
p = argparse.ArgumentParser(); p.add_argument("--results"); p.add_argument("--out"); a = p.parse_args()
truth = {r["case"]: r for r in csv.DictReader(open(os.environ["CASE_GROUNDTRUTH"]), delimiter="\\t")}
with open(a.out, "w") as f:
    print("case", "verdict", "matched_rank", sep="\\t", file=f)
    for d in sorted(pathlib.Path(a.results).glob("CASE*")):
        if (d / "postcheck.json").exists():
            answers = json.loads((d / "meta.json").read_text())["answers"]
            true = truth[d.name]["smiles"]
            rank = answers.index(true) + 1 if true in answers else ""
            print(d.name, "SOLVED_TOP1" if rank == 1 else f"CORRECT_RANK_{rank}" if rank else "WRONG" if answers else "NO_RESULT", rank, sep="\\t", file=f)
'''
VIEWER = '''
import argparse, pathlib, sys
p = argparse.ArgumentParser(); p.add_argument("run"); p.add_argument("data"); p.add_argument("-o"); p.add_argument("--label"); p.add_argument("--data-note")
a = p.parse_args()
if not pathlib.Path(a.data).is_dir(): sys.exit("Dataset folder not found")
if pathlib.Path(a.run, "no-map").exists(): sys.exit("ValueError: atom map does not cover every atom")
pathlib.Path(a.o).write_text(f"{a.label} ada@example.org /Users/ada/x /Users/Shared/y /home/ada adas-mac.local")
pathlib.Path(a.o).with_name("data.json").write_text(pathlib.Path(a.run, "view.json").read_text())
'''


def at(second):
    return (dt.datetime(2026, 1, 1, tzinfo=dt.timezone.utc) + dt.timedelta(seconds=second)).isoformat().replace("+00:00", "Z")


def lines(*things):
    return "".join(json.dumps(t) + "\n" for t in things)


def said(second, tokens, *tools, name="m"):
    return {"type": "assistant", "timestamp": at(second), "message": {"id": name, "usage": {"output_tokens": tokens}, "content": [{"type": "tool_use", "id": t, "name": t} for t in tools]}}


def answered(second, *tools):
    return {"type": "user", "timestamp": at(second), "message": {"content": [{"type": "tool_result", "tool_use_id": t} for t in tools]}}


def event(second, kind, **payload):
    return {"utc": at(second), "type": kind, "host": "adas-mac.local", "payload": payload}


EVENTS = lines(event(0, "run.created"), event(3, "agent.spawned", agent_id="7", agent_type="ailsa-nmr-chemist"), event(5, "phase.started", name="peak-picking"),
               event(20, "phase.started", name="lsd-iteration-01"), event(30, "solver.finished", iteration="it01", outcome="solutions", count=4, elapsed_s=0.5),
               event(50, "phase.started", name="ranking"), event(70, "phase.started", name="identity-check"), event(85, "final.declared"))
USAGE = {"inputTokens": 1, "outputTokens": 30, "cacheCreationInputTokens": 200, "cacheReadInputTokens": 3000}
COORDINATOR = lines(answered(0), said(2, 5, name="a"), said(4, 10, "Bash", name="a"), answered(80, "Bash"), said(81, 5, name="b"),
                    {"type": "cost-state", "sessionId": "s", "totalCostUSD": 0.1, "modelUsage": {}},
                    {"type": "cost-state", "sessionId": "s", "totalCostUSD": 0.25, "modelUsage": {"claude": USAGE}})
CHEMIST = lines(answered(4), said(6, 15, "Bash", "SendMessage"), answered(9, "Bash"), answered(12, "SendMessage"))
VIEW = {"structures": {"A": {"molblock": "of ada@example.org"}}, "atoms": [{"atom": 1, "obs": 58.3, "predA": 57.0, "errA": -1.3, "h": "–"}, {"atom": 2, "obs": 18.0}],
        "ledger": [{"kind": "HMBC", "ga": [2, 3], "gb": [1], "removed": None, "c_ppm": 18.0, "line": "HMBC (2 3) 1", "comment": "18.0", "added": 1, "njA": 2, "njB": 4},
                   {"kind": "HMBC", "ga": [2], "gb": [2], "removed": 2, "line": "HMBC 2 2", "added": 1}],
        "iterations": [{"id": "it01", "round": 1, "hmbc": 2, "cosy": 0}],
        "assumptions": [{"what": "Bond C1-O3 fixed", "basis": "C 58.3", "kind": "hard constraint"}],
        "story": [{"t": at(2), "from": "coordinator", "to": "nmr-chemist", "kind": "brief", "expert": "Wait."},
                  {"t": at(5), "from": "coordinator", "to": "ailsa-nmr-chemist", "kind": "request", "expert": "Begin."},
                  {"t": at(12), "from": "ailsa-nmr-chemist", "to": "coordinator", "kind": "report", "expert": "Done."}]}


class PublishTest(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.work = Path(work.name)
        self.write("ailsa/tests/case-benchmark/grade_blind.py", GRADER)
        self.write("ailsa/tools/run-viewer/build_record.py", VIEWER)
        python = self.work / "ailsa/.venv/bin/python"
        python.parent.mkdir(parents=True)
        python.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
        python.chmod(0o755)
        self.write("key.csv", "case,id\nCASE001,S1\nCASE002,S2\nCASE003,\n")
        self.write("samples.csv", "sample_id,compound_id\nS1,C1\nS2,C2\n")
        self.write("compounds.csv", "compound_id,inchikey,smiles,formula\nC1,A,CCO,C2H6O\nC2,B,CC=O,C2H4O\n")
        self.run_of("CASE001", ["CCO"])
        self.run_of("CASE002", ["C1CO1", "CC=O"])
        self.write("results/CASE003/meta.json", json.dumps({"answers": ["CCO"]}))  # its record is not checked yet

    def write(self, name, text):
        path = self.work / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    def run_of(self, case, answers):
        self.write(f"results/{case}/meta.json", json.dumps({"answers": answers, "top_smiles": answers[0], "runtime_s": 90}))
        self.write(f"results/{case}/postcheck.json", "{}")
        run = f"results/{case}/ailsa-runs/run"
        self.write(f"{run}/events.jsonl", EVENTS)
        self.write(f"{run}/transcript/s.jsonl", COORDINATOR)
        self.write(f"{run}/transcript/s/subagents/agent-7.jsonl", CHEMIST)
        self.write(f"{run}/view.json", json.dumps(VIEW))
        self.write(f"{run}/final/declaration.1.json", json.dumps({"ranking_id": "rk01", "candidate": 1, "iterations": ["it01"], "confidence": "high", "caveats": ["One."]}))
        self.write(f"{run}/rankings/rk01.json", json.dumps({"candidates": [{"smiles": answers[0], "mae": 0.4, "posterior": 0.9}]}))
        self.write(f"{run}/iterations/it01/compound.lsd", "MULT 1 C 3 2 ; 58.3 CH2\nMULT 2 C 3 3 ; 18.0 CH3\nMULT 3 O 3 1\nHSQC 1 1 ; 58.3 / 3.6 / 3.5\n")
        self.write(f"cases/{case}/1/fid", "")

    def publish(self):
        w = self.work
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(["ailsa", "publish", str(w / "results"), "--ailsa", str(w / "ailsa"), "--data", str(w / "cases"), "--cases", str(w / "key.csv"),
                             "--compounds", str(w / "compounds.csv"), "--samples", str(w / "samples.csv"), "--out", str(w / "out")])
        return code, out.getvalue() + err.getvalue()

    def test_lists_finished_runs_with_their_result(self):
        code, said = self.publish()
        self.assertEqual(code, 0, said)
        self.assertIn("2 of 3 runs: 1 right first, 1 right but lower", said)
        found = json.loads((self.work / "out/ailsa/runs.json").read_text())
        self.assertEqual(found["planned"], 3)
        self.assertEqual([(r["case"], r["compound"], r["result"], r["rank"], r["atoms"], r["minutes"], r["page"]) for r in found["runs"]],
                         [("CASE001", "C1", "first", 1, 3, 1.5, True), ("CASE002", "C2", "lower", 2, 3, 1.5, True)])

    def test_lists_samples_without_a_known_compound_on_their_own(self):
        self.publish()
        before = (self.work / "out/ailsa/runs.json").read_text()
        self.write("results/CASE001/meta.json", json.dumps({"answers": ["CCO"], "top_smiles": "CCO", "mf": "C2H6O", "runtime_s": 90}))
        (self.work / "compounds.csv").unlink()  # nothing is compared, so nothing is asked for
        w = self.work
        with contextlib.redirect_stdout(io.StringIO()) as out:
            code = cli.main(["ailsa", "publish", str(w / "results"), "--ailsa", str(w / "ailsa"), "--data", str(w / "cases"), "--cases", str(w / "key.csv"),
                             "--proposals", "--out", str(w / "out")])
        self.assertEqual(code, 0)
        self.assertIn("2 of 3 runs: 2 with a proposed structure", out.getvalue())
        self.assertEqual((w / "out/ailsa/runs.json").read_text(), before)
        run = json.loads((w / "out/ailsa/proposals.json").read_text())["runs"][0]
        self.assertEqual({k: run[k] for k in ("case", "sample", "formula", "atoms", "proposed", "inchikey", "confidence")},
                         {"case": "CASE001", "sample": "S1", "formula": "C2H6O", "atoms": 3, "proposed": "CCO", "inchikey": "LFQSCWFLJHTTHZ-UHFFFAOYSA-N", "confidence": "high"})
        self.assertFalse({"result", "smiles", "compound"} & set(run))

    def test_refuses_a_case_that_the_other_list_has(self):
        w = self.work
        a = argparse.Namespace(results=w / "results", ailsa=w / "ailsa", data=w / "cases", cases=w / "key.csv", compounds=None, samples=None, proposals=True,
                               out=w / "out", title="", about="", jobs=1, bucket="b", upload=True)
        s3 = FakeS3({"ailsa/runs.json": b'{"runs": [{"case": "CASE002"}]}'})
        with self.assertRaisesRegex(UsageError, "CASE002"):
            ailsa_runs.publish(a, None, s3)
        self.assertEqual(list(s3.files), ["ailsa/runs.json"])
        s3.files["ailsa/runs.json"] = b'{"runs": [{"case": "CASE777"}]}'
        with contextlib.redirect_stdout(io.StringIO()):
            ailsa_runs.publish(a, None, s3)
        self.assertIn("ailsa/proposals.json", s3.files)

    def test_pages_do_not_tell_whose_computer_it_was(self):
        self.publish()
        page = gzip.decompress((self.work / "out/ailsa/runs/CASE001.html.gz").read_bytes()).decode()
        self.assertEqual(page, "CASE001 [email] ~/x /Users/Shared/y ~ computer")

    def details(self, case):
        return json.loads(gzip.decompress((self.work / f"out/ailsa/runs/{case}.json.gz").read_bytes()))

    def test_tells_what_a_run_took(self):
        self.publish()
        found = self.details("CASE001")
        self.assertEqual(found["cost"], {"usd": 0.25, "tokens": {"input": 1, "output": 30, "cache_write": 200, "cache_read": 3000}})
        self.assertEqual([(s["stage"], s["round"], s["seconds"]) for s in found["stages"]],
                         [("start", "", 5), ("spectra", "", 15), ("search", "1", 30), ("ranking", "", 20), ("check", "", 15), ("end", "", 5)])
        self.assertEqual(found["team"], [{"name": "Coordinator", "model": 5.0, "commands": None, "output": 15}, {"name": "NMR chemist", "model": 2.0, "commands": 3.0, "output": 15}])
        self.assertEqual(found["searches"], [{"name": "it01", "outcome": "solutions", "count": 4, "seconds": 0.5, "at": 30, "round": 1, "hmbc": 2, "cosy": 0,
                                              "input": ["MULT 1 C 3 2 ; 58.3 CH2", "MULT 2 C 3 3 ; 18.0 CH3", "MULT 3 O 3 1", "HSQC 1 1 ; 58.3 / 3.6 / 3.5"]}])
        self.assertEqual(found["answerFrom"], "it01")
        self.assertEqual(found["phases"][:2], [{"at": 5, "name": "peak-picking"}, {"at": 20, "name": "lsd-iteration-01"}])
        run = json.loads((self.work / "out/ailsa/runs.json").read_text())["runs"][0]
        self.assertEqual((run["cost"]["usd"], sum(run["stages"].values())), (0.25, 90))

    def test_tells_what_the_answer_rests_on(self):
        self.publish()
        found = self.details("CASE001")
        self.assertEqual(found["molfile"], "of [email]")
        self.assertEqual([(s["nucleus"], s["atoms"], s["shift"], s["off"]) for s in found["signals"]],
                         [("13C", [0], 58.3, 1.3), ("1H", [0], 3.6, None), ("1H", [0], 3.5, None), ("13C", [1], 18.0, None)])
        self.assertEqual(found["correlations"], [{"type": "HMBC", "from": [0], "to": [1, 2], "at": [None, 18.0]}])
        self.assertEqual(found["candidates"], [{"smiles": "CCO", "mae": 0.4, "probability": 0.9, "within": None, "compared": None, "proposed": True}])
        self.assertEqual(found["story"][1], {"at": 5, "kind": "request", "from": "Coordinator", "to": "NMR chemist", "text": "Begin."})
        self.assertEqual(found["work"], [{"agent": "NMR chemist", "from": 5, "to": 12}])
        self.assertEqual(found["constraints"], [{"line": "HMBC (2 3) 1", "note": "18.0", "added": 1, "removed": None, "bonds": 2, "other": 4},
                                                {"line": "HMBC 2 2", "note": "", "added": 1, "removed": 2, "bonds": None, "other": None}])
        self.assertEqual(found["assumptions"], [{"what": "Bond C1-O3 fixed", "basis": "C 58.3"}])

    def test_moves_the_credits_out_of_sight(self):
        self.write("ailsa/LICENSE", "MIT")
        page = ailsa_runs.without_credits('<p>a</p><div class="block"><h3>Credits</h3>\n <ul x><li>LSD</li></ul></div><p>b</p>', self.work / "ailsa")
        self.assertTrue(page.startswith("<p>a</p><p>b</p>\n<!--"))
        self.assertIn("MIT", page)

    def test_reads_the_record_also_without_an_atom_map(self):
        run = self.work / "results/CASE001/ailsa-runs/run"
        copy, known = ailsa_runs.with_atom_map(run, self.work / "copy")
        self.assertIsNone(known)  # there are no solutions to look at
        self.assertFalse((copy / "transcript").exists())
        chosen = json.loads((copy / "rankings/rk01.json").read_text())["candidates"][0]
        self.assertEqual([(m["lsd_atom"], m["element"]) for m in chosen["atom_map"]], [(1, "C"), (2, "C"), (3, "O")])
        self.assertNotIn("atom_map", (run / "rankings/rk01.json").read_text())
        kept = ailsa_runs.without_atoms(VIEW)
        self.assertEqual((sorted(kept), kept["ledger"][0]["njA"]), (["assumptions", "iterations", "ledger", "story"], None))

    def solved(self, *answers, chosen=None):
        """2-Methylbutan-1-ol and the solutions of LSD, given as the neighbours of atoms 1 to 5."""
        run = self.work / "results/CASE001/ailsa-runs/run"
        self.write("results/CASE001/ailsa-runs/run/iterations/it02/compound.lsd",
                   "MULT 1 C 3 2 ; 58.3 CH2\nMULT 2 C 3 1 ; 30.0\nMULT 3 C 3 3 ; 18.0\nMULT 4 C 3 2 ; 25.0\nMULT 5 C 3 3 ; 12.0\nMULT 6 O 3 1\n")
        hydrogens = (2, 1, 3, 2, 3, 1)
        text = "; MULT 1\n"
        for number, near in enumerate(answers, 1):
            text += f"6 {number}\n" + "".join(f" 1  {'CCCCCO'[n]} 4 {hydrogens[n]} 1 1  0   {'   '.join(f'{x} 1' for x in near[n])}   0 0\n" for n in range(6))
        self.write("results/CASE001/ailsa-runs/run/iterations/it02/compound.sol", text + "0\n")
        candidate = {"smiles": "CC(CO)CC", "solutions": ["sol:it02:%d" % (chosen or 1)], **({"atoms": [{"lsd_atom": 1}]} if chosen else {})}
        self.write("results/CASE001/ailsa-runs/run/rankings/rk01.json", json.dumps({"candidates": [candidate]}))
        copy, known = ailsa_runs.with_atom_map(run, self.work / f"copy{chosen}")
        return {m["lsd_atom"]: m["depiction_index"] for m in json.loads((copy / "rankings/rk01.json").read_text())["candidates"][0]["atom_map"]}, known

    # C2 carries C1 (with O), C4 and a methyl; the methyls 3 and 5 are at C2 and C4, or the other way round
    ONE = [(2, 6), (1, 3, 4), (2,), (2, 5), (4,), (1,)]
    OTHER = [(2, 6), (1, 5, 4), (4,), (2, 3), (2,), (1,)]

    def test_takes_the_atoms_from_the_solution_that_the_ranking_chose(self):
        for chosen, methyls in ((1, (0, 5)), (2, (5, 0))):
            atoms, known = self.solved(self.ONE, self.OTHER, chosen=chosen)
            self.assertEqual((atoms[1], atoms[2], atoms[4], atoms[6], (atoms[3], atoms[5])), (2, 1, 4, 3, methyls))
            self.assertEqual(known["atoms"], {1, 2, 3, 4, 5, 6})
            self.assertEqual(known["shifts"][3], 18.0)

    def test_leaves_out_atoms_that_the_solutions_place_differently(self):
        atoms, known = self.solved(self.ONE, self.OTHER)
        self.assertEqual(known["atoms"], {1, 2, 4, 6})
        view = {"atoms": [{"atom": n} for n in range(1, 6)], "ledger": [{"ga": [1], "gb": [2], "njA": 2, "njB": 9}, {"ga": [1], "gb": [3], "njA": 3, "njB": 9, "kind": "HMBC"}]}
        kept = ailsa_runs.with_solutions(view, known)
        self.assertEqual([(a["atom"], a["obs"]) for a in kept["atoms"]], [(1, 58.3), (2, 30.0), (4, 25.0)])
        self.assertEqual([(c["njA"], c.get("open", False)) for c in kept["ledger"]], [(2, False), (None, True)])
        self.assertEqual(kept["unsettled"], [3, 5])

    def test_reads_hydrogen_shifts_from_the_notes_in_the_input(self):
        text = "MULT 1 C 2 0 ; 150.3 Cq\nMULT 2 C 2 1 ; 130.4 CH, H 7.416 t 7.7 Hz\nMULT 3 C 3 2 ; 36.2 CH2, H 2.065 (a) / 1.38 (b)\nMULT 4 C 3 3 ; 20.8 CH3\nMULT 5 O 3 1\n"
        text += "HSQC 2 2\nHSQC 4 4 ; 1.76\nHSQC 5 5 ; declares the OH proton 4.40\nHMBC 1 4 ; H 1.76\n"
        self.assertEqual(ailsa_record.hydrogen_shifts(text), {2: [7.416], 3: [2.065, 1.38], 4: [1.76]})

    def without_structure(self, declared, *events):
        """The details of CASE002 if AILSA proposed no structure for it."""
        run = "results/CASE002/ailsa-runs/run"
        (self.work / run / "final/declaration.1.json").unlink()
        if declared:
            self.write(f"{run}/final/declaration.1.json", json.dumps(declared))
        self.write(f"{run}/events.jsonl", EVENTS.replace("final.declared", "final.declared" if declared else "agent.stopped")
                   + lines(event(18, "lsd.input.registered", iteration="it01"), *events))
        self.write(f"{run}/view.json", json.dumps({**VIEW, "story": [*VIEW["story"], {"t": at(85), "from": "coordinator", "kind": "declare", "expert": "Declared: candidate 1."}]}))
        self.write("results/CASE002/run.log", "No structure, says the coordinator.")
        code, said = self.publish()
        self.assertEqual(code, 0, said)
        self.assertIn("CASE002: AILSA made no page, it proposed no structure\n", said)
        self.assertFalse((self.work / "out/ailsa/runs/CASE002.html.gz").exists())
        found = self.details("CASE002")
        self.assertEqual((found["molfile"], found["signals"], found["correlations"], found["answerFrom"]), ("", [], [], ""))
        self.assertEqual([(c["line"], c["bonds"], c["other"]) for c in found["constraints"]], [("HMBC (2 3) 1", None, None), ("HMBC 2 2", None, None)])
        self.assertEqual((found["searches"][0]["name"], found["searches"][0]["hmbc"]), ("it01", 2))
        self.assertEqual(found["report"], "No structure, says the coordinator.")
        return found

    def test_shows_a_run_that_ended_without_a_result(self):
        found = self.without_structure(None, event(88, "solver.started", iteration="it02"), event(90, "run.finished", state="running", reason="time budget reached"))
        self.assertEqual((found["none"], [c["proposed"] for c in found["candidates"]]), ("time budget reached", [False]))
        self.assertEqual([(s["name"], s["outcome"], s["seconds"]) for s in found["searches"]], [("it01", "solutions", 0.5), ("it02", "failed", None)])
        self.assertEqual([s["text"] for s in found["story"]], ["Wait.", "Begin.", "Done."])

    def test_shows_a_run_that_rejected_all_its_candidates(self):
        found = self.without_structure({"ranking_id": "rk01", "candidate": None, "iterations": ["it01"], "outcome": "inconclusive", "termination_reason": "the formula does not fit"})
        self.assertEqual((found["none"], [c["proposed"] for c in found["candidates"]]), ("the formula does not fit", [False]))
        self.assertEqual((found["story"][-1]["kind"], found["story"][-1]["text"]), ("end", "Result declared: no structure proposed."))

    def test_shows_the_rest_where_the_viewer_fails(self):
        shutil.rmtree(self.work / "cases/CASE002")
        self.write("results/CASE002/analysis/final_results.md", "1. `C1CO1` <b>")
        code, said = self.publish()
        self.assertEqual(code, 0)
        self.assertIn("CASE002: AILSA made no page, Dataset folder not found", said)
        self.assertEqual([r["page"] for r in json.loads((self.work / "out/ailsa/runs.json").read_text())["runs"]], [True, False])
        self.assertFalse((self.work / "out/ailsa/runs/CASE002.html.gz").exists())
        found = self.details("CASE002")
        self.assertEqual((found["report"], found["molfile"], found["signals"], found["cost"]["usd"]), ("1. `C1CO1` <b>", "", [], 0.25))


if __name__ == "__main__":
    unittest.main()
