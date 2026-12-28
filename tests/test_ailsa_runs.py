"""ailsa publish, with stand-ins for AILSA's programs."""

import contextlib
import gzip
import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

from app import cli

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
pathlib.Path(a.o).write_text(f"{a.label} ada@example.org /Users/ada/x /Users/Shared/y /home/ada adas-mac.local")
'''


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
        self.write(f"results/{case}/ailsa-runs/run/events.jsonl", '{"host": "adas-mac.local"}\n')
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

    def test_pages_do_not_tell_whose_computer_it_was(self):
        self.publish()
        page = gzip.decompress((self.work / "out/ailsa/runs/CASE001.html.gz").read_bytes()).decode()
        self.assertEqual(page, "CASE001 [email] ~/x /Users/Shared/y ~ computer")

    def test_shows_the_report_where_the_viewer_fails(self):
        shutil.rmtree(self.work / "cases")
        self.write("results/CASE002/analysis/final_results.md", "1. `C1CO1` <b>")
        code, said = self.publish()
        self.assertEqual(code, 0)
        self.assertIn("CASE002: AILSA made no page, Dataset folder not found", said)
        self.assertEqual([r["page"] for r in json.loads((self.work / "out/ailsa/runs.json").read_text())["runs"]], [False, True])
        self.assertIn("1. `C1CO1` &lt;b&gt;</pre>", gzip.decompress((self.work / "out/ailsa/runs/CASE002.html.gz").read_bytes()).decode())


if __name__ == "__main__":
    unittest.main()
