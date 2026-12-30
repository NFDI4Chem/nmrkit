"""Dataset commands, tested on made-up samples."""
import contextlib
import hashlib
import io
import json
import os
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import numpy as np

from app import cli
from app.modules.dataset import registry as tool
from app.modules.dataset import storage
from app.modules.dataset.common import CAS_RE, RULES, load_rules
from app.modules.dataset.jcamp import clean_jcamp

ACQUS = """##TITLE= Parameter file, TopSpin 3.5 pl 5
##OWNER= nmrsu
$$ C:/Bruker/av600/AV600-0101X01/1/acqus
##$BF1= 600.13
##$CHEMSTR= <menthol>
##$D= (0..3)
0 1 0
0
##$NUC1= <1H>
##$PULPROG= <{pulprog}>
##$SOLVENT= <{solvent}>
##$TD= 8
##$USERA1= <menthol>
##END=
"""
PROCS = "##TITLE= Parameter file, TopSpin 3.5 pl 5\n$$ C:/x/menthol_89-78-1/1/pdata/1/procs\n##$SF= 600.13\n##$SPECTYP= <{}>\n##END=\n"
JDX = """##TITLE= menthol
CAS: 89-78-1
##JCAMP-DX= 6.0
##DATA TYPE= LINK
##BLOCKS= 2
##TITLE= menthol
##JCAMP-CS= 3.7
##NAMES= menthol
##ATOMLIST=
1 C
##END=
##TITLE= menthol
##JCAMP-DX= 6.0 $$ menthol
##DATA TYPE= NMR SPECTRUM
##DATA CLASS= XYDATA
##ORIGIN= menthol lab
##.OBSERVE FREQUENCY= 600.13
##.OBSERVE NUCLEUS= ^1H
##$PARAMETER FILE= (acqus, c:/menthol/1)
$$ ##TITLE= menthol
##NPOINTS= 4
##XYDATA= (X++(Y..Y))
{table}
##END=
##END=
"""


class FakeS3:
    """The S3 calls that sync uses."""

    def __init__(self):
        self.objects = {}

    def get_paginator(self, _):
        return self

    def paginate(self, Bucket, Prefix):
        yield {"Contents": [{"Key": k, "Size": len(v), "ETag": f'"{hashlib.md5(v).hexdigest()}"'}
                            for k, v in self.objects.items() if k.startswith(Prefix)]}

    def put_object(self, Bucket, Key, Body):
        self.objects[Key] = Body.read()

    def get_object(self, Bucket, Key):
        return {"Body": io.BytesIO(self.objects[Key])}


class Case(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "root"
        self.src = Path(tmp.name) / "menthol_89-78-1"
        self.experiment("1")

    def experiment(self, name, pulprog="zg30", solvent="CDCl3", data=b"\1\2\3\4", base=None):
        exp = (base or self.src) / name
        for proc, kind in (("1", ""), ("700", "WOBBLE_CURVE")):
            (exp / "pdata" / proc).mkdir(parents=True)
            (exp / "pdata" / proc / "1r").write_bytes(data + proc.encode())
            (exp / "pdata" / proc / "procs").write_text(PROCS.format(kind))
            (exp / "pdata" / proc / "title").write_text("Name x\nCode menthol\nCAS: 89-78-1\nzg.tci CDCl3 {C:\\b} n 1\n")
        (exp / "acqus").write_text(ACQUS.format(pulprog=pulprog, solvent=solvent))
        (exp / "fid").write_bytes(data)
        (exp / "audita.txt").write_text("menthol")
        return exp

    def call(self, *args):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            code = cli.main(["dataset", args[0], *map(str, args[1:]), "--root", str(self.root)])
        return code, out.getvalue()

    def add_and_run(self):
        self.assertEqual(self.call("add", self.src, "--source", "t")[0], 0)
        code, text = self.call("run", "--all")
        row = tool.read_csv(self.root / "original" / "index.csv")[0]
        return code, text, row, self.root / "anonymised" / row["id"]

    def files(self, out):
        return sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())

    def test_clean_copy(self):
        code, text, row, out = self.add_and_run()
        self.assertEqual(code, 0, text)
        self.assertEqual(self.files(out), ["1/acqus", "1/fid", "1/pdata/1/1r", "1/pdata/1/procs"])
        self.assertEqual((out / "1/fid").read_bytes(), (self.src / "1/fid").read_bytes())
        acqus = (out / "1/acqus").read_text()
        for bad in ("menthol", "0101X01", "nmrsu", "CHEMSTR", "USERA1"):
            self.assertNotIn(bad, acqus)
        self.assertIn("##$D= (0..3)\n0 1 0\n0\n", acqus)
        self.assertNotIn("menthol", (self.root / "anonymised/index.csv").read_text())
        self.assertEqual(self.call("check", "--all")[0], 0)

    def test_names_and_cas_are_recorded(self):
        _, _, row, _ = self.add_and_run()
        self.assertEqual((row["compound_name"], row["cas"], row["review"]), ("menthol", "89-78-1", ""))
        facts = tool.read_csv(self.root / "original/evidence.csv")
        cas = next(f for f in facts if f["kind"] == "cas")
        self.assertIn("1/pdata/1/title", cas["found_in"])

    def test_conflicts_are_flagged(self):
        (self.src / "1/pdata/1/title").write_text("Code camphor\nCAS: 76-22-2\nCAS: 76-22-3\n")
        _, _, row, _ = self.add_and_run()
        self.assertEqual(row["cas"], "89-78-1")
        for part in ("several CAS numbers", "check digit wrong: 76-22-3", "camphor"):
            self.assertIn(part, row["review"])

    def test_name_in_an_allowed_field_blocks(self):
        self.experiment("2", pulprog="zg_menthol", data=b"5678")
        code, text, row, out = self.add_and_run()
        self.assertEqual((code, row["anonymised"]), (1, "blocked"))
        self.assertFalse(out.exists())
        self.assertNotIn("menthol", text)
        self.assertEqual(tool.read_csv(self.root / "anonymised/index.csv"), [])

    def test_name_inside_signal_data_blocks(self):
        self.src = self.src.rename(self.src.with_name("isoborneol_124-76-5"))
        self.experiment("2", data=b"xxIsoborneolxx")
        self.assertEqual(self.add_and_run()[0], 1)

    def test_pulse_program_name_in_a_title_is_not_a_clue(self):
        self.experiment("2", pulprog="hmbcgplpndqf", data=b"5678")
        (self.src / "2/pdata/1/title").write_text("Code menthol\nhmbcgp_short.x CDCl3 hmbcgp\n")
        code, text, _, _ = self.add_and_run()
        self.assertEqual(code, 0, text)

    def test_cas_number_before_a_file_extension_is_a_clue(self):
        (self.src / "x_76-22-2.mnova").write_bytes(b"x")
        self.experiment("2", pulprog="zg_76-22-2", data=b"5678")
        self.assertEqual(self.add_and_run()[0], 1)
        self.assertTrue(CAS_RE.search("x_76-22-2.mnova"))
        self.assertFalse(CAS_RE.search("10.76-22-2.5"))

    def test_unknown_solvent_is_left_out(self):
        self.experiment("2", solvent="menthol", data=b"5678")
        code, _, _, out = self.add_and_run()
        self.assertEqual(code, 0)
        self.assertNotIn("SOLVENT", (out / "2/acqus").read_text())

    def test_jcamp(self):
        (self.src / "menthol.jdx").write_text(JDX.format(table="10.5+1+2\n8.5+3+4"))
        code, text, _, out = self.add_and_run()
        self.assertEqual(code, 0, text)
        doc = (out / "jcamp/1.jdx").read_text()
        self.assertNotIn("menthol", doc)
        self.assertIn("##XYDATA= (X++(Y..Y))\n10.5+1+2\n8.5+3+4\n", doc)

    def test_2d_jcamp_keeps_the_axis_description(self):
        axes = "##NTUPLES=\tnD NMR SPECTRUM\n##VAR_NAME=\tFREQUENCY1,\tFREQUENCY2,\tSPECTRUM\n" \
               "##SYMBOL=\tF1,\tF2,\tY\n##.NUCLEUS=\t13C,\t1H\n##UNITS=\tHZ,\tHZ,\tARBITRARY UNITS\n" \
               "##PAGE=\tF1=10.5\n##DATA TABLE=\t(F2++(Y..Y)), PROFILE\n10.5+1+2\n##END NTUPLES=\tnD NMR SPECTRUM\n"
        text = JDX.format(table="1+1").replace("##DATA CLASS= XYDATA", "##DATA CLASS= NTUPLES")
        text = text.replace("##XYDATA= (X++(Y..Y))\n1+1\n", axes)
        (self.src / "menthol.jdx").write_text(text)
        code, message, _, out = self.add_and_run()
        self.assertEqual(code, 0, message)
        doc = (out / "jcamp/1.jdx").read_text()
        for field in ("VAR_NAME", "SYMBOL", ".NUCLEUS", "UNITS", "PAGE", "DATA TABLE", "END NTUPLES"):
            self.assertIn(f"##{field}=", doc)

    def spinsolve(self, reference, points=16384, base="61.7981315590441", nucleus="^1H", extra=""):
        """The reference line that the copy of a benchtop signal gets."""
        text = f"##TITLE= x\n##JCAMP-DX= 5.01\n##DATA TYPE= NMR FID\n##DATA CLASS= NTUPLES\n##.OBSERVE FREQUENCY= {base}\n" \
               f"##.OBSERVE NUCLEUS= {nucleus}\n##.SHIFT REFERENCE= {reference}\n##$SW= 80.9\n##$BF1= {base}\n##$SF= 61.7978386498045\n" \
               f"{extra}##VAR_DIM= {points}, {points}, {points}, 2\n##PAGE= N=1\n##DATA TABLE= (X++(R..R)), XYDATA\n0.0 1.0 2.0\n##END=\n"
        rules = load_rules(RULES)
        doc, = clean_jcamp(text, rules, [])
        self.assertEqual(clean_jcamp(doc, rules, []), [doc])  # a corrected copy passes the leak check
        return next(x for x in doc.splitlines() if "SHIFT REFERENCE" in x).split("= ", 1)[1]

    def test_reference_point_of_a_zero_filled_spectrum_is_corrected(self):
        for point in ("16384", "32767.5"):  # filled to two and four times its length
            self.assertEqual(self.spinsolve(f"(INTERNAL, Chloroform, {point}, 4.74)"), "(INTERNAL, Chloroform, 8192, 4.7398)")

    def test_reference_that_fits_the_frequencies_is_kept(self):
        right = "(INTERNAL, Methanol, 16384, 4.74)"
        self.assertEqual(self.spinsolve(right, points=32768), right)
        bruker = "(INTERNAL, CDCl3, 1, 16.1)"
        self.assertEqual(self.spinsolve(bruker, extra="##$SFO1= 61.8\n"), bruker)

    def test_text_in_jcamp_table_blocks(self):
        (self.src / "menthol.jdx").write_text(JDX.format(table="10.5+1+2\nmenthol"))
        self.assertEqual(self.add_and_run()[0], 1)

    def test_zip_is_read_and_duplicates_are_dropped(self):
        inner = self.src.parent / "inner"
        self.experiment("7", base=inner)
        self.experiment("8", base=inner, data=b"other")
        with zipfile.ZipFile(self.src / "menthol.zip", "w") as z:
            for p in inner.rglob("*"):
                z.write(p, p.relative_to(inner))
        code, text, _, out = self.add_and_run()
        self.assertEqual(code, 0, text)
        self.assertEqual(sorted(p.name for p in out.iterdir()), ["1", "2"])

    def test_damaged_file_blocks(self):
        (self.src / "x.jdf").write_bytes(b"JEOL")
        self.assertIn("not a JEOL Delta file", self.add_and_run()[1])

    def test_repeatable(self):
        for n in ("10", "2"):
            self.experiment(n, data=n.encode() * 4)
        _, _, row, out = self.add_and_run()
        self.assertEqual((out / "2/fid").read_bytes(), b"2222")  # 1, 2, 10: not 1, 10, 2
        self.assertEqual(self.call("run", "--all", "--force")[0], 0)
        again = tool.read_csv(self.root / "original/index.csv")[0]
        self.assertEqual(again["anonymised_sha256"], row["anonymised_sha256"])
        self.assertIn("already up to date", self.call("run", "--all")[1])

    def test_same_folder_keeps_its_id_and_changes_are_noticed(self):
        self.add_and_run()
        self.assertIn("already registered", self.call("add", self.src, "--source", "t")[1])
        (self.src / "1/fid").write_bytes(b"new")
        code, text = self.call("add", self.src, "--source", "t")
        self.assertEqual(code, 1)
        self.assertIn("CHANGED", text)
        self.assertEqual(len(tool.read_csv(self.root / "original/index.csv")), 1)

    def test_check_finds_later_changes(self):
        out = self.add_and_run()[3]
        (out / "notes.txt").write_text("hello")
        code, text = self.call("check", "--all")
        self.assertEqual(code, 1)
        self.assertIn("file that the rules do not allow", text)

    def plan_and_register(self):
        base = self.src.parent / "collection"
        self.experiment("1", base=base / "menthol_89-78-1")
        self.experiment("1", base=base / "to do" / "copy of menthol")
        self.experiment("1", base=base / "camphor_76-22-2", data=b"5678")
        (base / "old").mkdir()
        config, out = base.parent / "c.json", base.parent / "grouping.csv"
        config.write_text('{"source": "t", "origin": "lab", "wrappers": ["to do"], "reference": ["old"]}')
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(cli.main(["dataset", "plan", str(base), "--config", str(config), "--out", str(out)]), 0)
        return base, config, out

    def test_grouping(self):
        base, config, out = self.plan_and_register()
        rows = tool.read_csv(out)
        self.assertEqual([(r["sample"], r["source_folder"], r["joined_by"]) for r in rows], [
            ("camphor_76-22-2", "camphor_76-22-2", ""),
            ("menthol_89-78-1", "menthol_89-78-1", "same raw signal"),
            ("menthol_89-78-1", "to do/copy of menthol", "same raw signal")])
        code, text = self.call("register", base, "--config", config, "--plan", out)
        self.assertEqual(code, 0, text)
        self.assertIn("already registered", self.call("register", base, "--config", config, "--plan", out)[1])
        index = tool.read_csv(self.root / "original/index.csv")
        self.assertEqual([(r["compound_name"], r["source_path"]) for r in index],
                         [("camphor", "lab/camphor_76-22-2"), ("menthol", "lab/menthol_89-78-1")])

    def test_sync(self):
        self.add_and_run()
        bucket = FakeS3()
        with mock.patch.object(storage, "connect", return_value=bucket):
            self.assertEqual(self.call("sync", "b")[0], 1)
            self.assertEqual(bucket.objects, {})  # comparing changes nothing
            self.assertEqual(self.call("sync", "b", "--upload")[0], 0)
            self.assertIn("original/index.csv", bucket.objects)
            bucket.objects["original/extra"] = b"x"
            code, text = self.call("sync", "b", "--upload")
            self.assertEqual(code, 1)
            self.assertIn("1 only in bucket", text)
            self.assertIn("original/extra", bucket.objects)

    def correct(self, **fix):
        """Write a corrections file for the only sample, and run again."""
        sid = tool.read_csv(self.root / "original/index.csv")[0]["id"]
        path = self.root / "original/_sources/t/corrections.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"samples": {sid: fix}}))
        code, text = self.call("run", "--all")
        return code, text, tool.read_csv(self.root / "original/index.csv")[0]

    def signal(self, name, nucleus, mhz, lines, label="D2O"):
        """An experiment with a real signal; lines are given in ppm."""
        exp = self.experiment(name, pulprog="zgpg30" if nucleus == "13C" else "zg30", solvent=label)
        width, points = 200.0 * mhz if nucleus == "13C" else 12.0 * mhz, 32768
        centre = 100.0 if nucleus == "13C" else 6.0
        time = np.arange(points) / width
        fid = sum(np.exp(2j * np.pi * (ppm - centre) * mhz * time) for ppm in lines) * np.exp(-3 * time)
        fid = fid + np.random.default_rng(1).normal(size=points) * 0.02
        (np.stack([fid.real, fid.imag], 1).ravel() * 1e6).astype("<i4").tofile(exp / "fid")
        (exp / "acqus").write_text(
            f"##TITLE= x\n##$BF1= {mhz}\n##$BYTORDA= 0\n##$DTYPA= 0\n##$GRPDLY= 0\n##$NUC1= <{nucleus}>\n##$O1= {centre * mhz}\n"
            f"##$PULPROG= <{'zgpg30' if nucleus == '13C' else 'zg30'}>\n##$SFO1= {mhz + centre * mhz * 1e-6}\n"
            f"##$SOLVENT= <{label}>\n##$SW_h= {width}\n##END=\n")
        (exp / "pdata/1/procs").write_text(f"##$OFFSET= {centre + 6}\n##$SF= {mhz}\n##$SPECTYP= <>\n##END=\n")

    def wrongly_locked(self):
        """CDCl3 labelled D2O: 13C is 2.6 ppm and 1H 2.5 ppm too low."""
        self.signal("2", "13C", 150.0, [50, 74.56 - 32 / 150, 74.56, 74.56 + 32 / 150])
        self.signal("3", "1H", 600.0, [1.2, 4.76])

    def test_wrong_solvent_is_noticed(self):
        self.wrongly_locked()
        code, text, row, _ = self.add_and_run()
        self.assertEqual(code, 0, text)
        self.assertRegex(row["findings"], r"given as D2O, but experiment 2 shows CDCl3 at 74\.5\d ppm")

    def test_solvent_correction_moves_the_scale(self):
        self.wrongly_locked()
        out = self.add_and_run()[3]
        code, text, row = self.correct(solvent="CDCl3", rereference=True)
        self.assertEqual((code, row["findings"]), (0, ""), text)
        report = json.loads((self.root / "original" / row["id"] / "anonymise-report.json").read_text())
        self.assertAlmostEqual(report["reference_moved_ppm"]["13C"], 2.6, 2)
        self.assertAlmostEqual(report["reference_moved_ppm"]["1H"], 2.5, 2)
        self.assertIn("##$SOLVENT= <CDCl3>", (out / "3/acqus").read_text())
        self.assertEqual((out / "2/fid").read_bytes(), (self.src / "2/fid").read_bytes())
        self.assertEqual(tool.read_csv(self.root / "anonymised/index.csv")[0]["solvent"], "CDCl3")
        self.assertEqual(self.call("check", "--all")[0], 0)

    def test_corrections_are_applied_by_every_run(self):
        self.experiment("9", data=b"other", base=self.src / "wrong")
        out = self.add_and_run()[3]
        self.assertTrue((out / "2").exists())
        code, text, row = self.correct(compound_name="neomenthol", cas="2216-52-6", exclude=["wrong"])
        self.assertEqual((code, row["compound_name"], row["cas"], row["review"]), (0, "neomenthol", "2216-52-6", ""), text)
        self.assertFalse((out / "2").exists())
        self.assertIn("1 already up to date", self.call("run", "--all")[1])
        self.assertEqual(self.call("run", "--all", "--force")[0], 0)
        self.assertFalse((out / "2").exists())
        self.assertEqual(self.call("check", "--all")[0], 0)
        (self.root / "original/_sources/t/corrections.json").unlink()
        self.call("run", "--all")
        self.assertTrue((out / "2").exists())

    def test_first_name_stays_a_clue_after_a_correction(self):
        self.src = self.src.rename(self.src.with_name("folder"))
        self.experiment("2", pulprog="zg_isoborneol", data=b"5678")
        self.assertEqual(self.call("add", self.src, "--source", "t", "--name", "isoborneol")[0], 0)
        self.assertEqual(self.correct(compound_name="camphor")[0], 1)

    def test_withheld_sample_is_taken_out(self):
        out = self.add_and_run()[3]
        code, text, row = self.correct(withhold="mixture")
        self.assertEqual((code, row["anonymised"], out.exists()), (0, "withheld", False), text)
        self.assertEqual(tool.read_csv(self.root / "anonymised/index.csv"), [])
        self.assertEqual(self.call("run", "--all", "--force")[0], 0)
        self.assertFalse(out.exists())
        self.assertEqual(self.call("check", "--all")[0], 0)

    def test_mistakes_in_corrections_are_reported(self):
        self.add_and_run()
        self.assertEqual(self.correct(witholds="typo")[0], 2)
        self.assertEqual(self.correct(solvent="menthol")[0], 2)
        code, text, _ = self.correct(exclude=["not there"])
        self.assertEqual(code, 1)
        self.assertIn("1 paths to exclude were not found", text)

    def test_copy_with_a_processed_spectrum_is_preferred(self):
        self.experiment("1", base=self.src / "again")
        self.experiment("2", data=b"other")
        (self.src / "1/pdata/1/1r").unlink()
        code, text, row, out = self.add_and_run()
        self.assertEqual((code, row["findings"]), (0, ""), text)
        self.assertEqual(sorted(p.name for p in out.iterdir()), ["1", "2"])
        self.assertEqual((out / "1/fid").read_bytes(), b"\1\2\3\4")
        self.assertTrue((out / "1/pdata/1/1r").exists())
        report = json.loads((self.root / "original" / row["id"] / "anonymise-report.json").read_text())
        self.assertEqual(report["experiments"]["again/1"], "1")
        self.assertIn("without a processed spectrum", report["experiments"]["1"])

    def test_files_that_do_not_fit_together_are_noticed(self):
        copy = self.experiment("1", base=self.src / "again")
        (copy / "pdata/1/1r").write_bytes(b"processed another way")
        (self.src / "x.jdx").write_text(JDX.format(table="10.5+1+2").replace("c:/menthol/1", "c:/AV600-0202X02/1"))
        code, text, row, _ = self.add_and_run()
        self.assertEqual(code, 0, text)
        self.assertIn("different processed spectra", row["findings"])
        self.assertIn("jcamp/1.jdx comes from another run", row["findings"])

    def test_sync_keeps_rows_of_other_collections(self):
        sid = self.add_and_run()[2]["id"]
        bucket = FakeS3()
        tables = ("original/index.csv", "original/evidence.csv", "anonymised/index.csv")
        theirs = {t: b"\xef\xbb\xbfid,x\r\nNOTHERS22,1\r\n" for t in tables}
        bucket.objects.update(theirs)
        with mock.patch.object(storage, "connect", return_value=bucket):
            code, text = self.call("sync", "b", "--upload")
            self.assertEqual((code, text.count("NOT UPLOADED: the bucket has 1 samples")), (1, 3), text)
            self.assertEqual({t: bucket.objects[t] for t in tables}, theirs)
            self.assertIn(f"anonymised/{sid}/1/fid", bucket.objects)
            bucket.objects.update({t: f"id,x\r\n{sid},old\r\n".encode() for t in tables})
            self.assertEqual(self.call("sync", "b", "--upload")[0], 0)  # own rows can be updated
            self.correct(withhold="mixture")
            self.call("sync", "b", "--upload")
            self.assertNotIn(sid.encode(), bucket.objects["anonymised/index.csv"])  # and taken out

    def verify(self, reply):
        """Run verify against a stand-in for nmr-cli that prints the given reply."""
        self.add_and_run()
        script = self.src.parent / "reader.py"
        script.write_text(f"print({reply!r})")
        with mock.patch.dict(os.environ, {"NMR_CLI": f"{sys.executable} {script}"}):
            return self.call("verify", "--all")

    def test_verify_accepts_a_readable_copy(self):
        code, text = self.verify('{"nmriumState": {"data": {"spectra": [{}]}}, "logs": []}')
        self.assertEqual(code, 0, text)

    def test_verify_reports_missing_spectra_and_errors(self):
        code, text = self.verify('{"nmriumState": {"data": {"spectra": []}}, "logs": [{"levelLabel": "error", "message": "bad axis"}]}')
        self.assertEqual(code, 1)
        self.assertIn("bad axis", text)
        self.assertIn("0 of 1 spectra opened", text)

    def test_unknown_id_and_missing_reader_are_usage_errors(self):
        self.add_and_run()
        self.assertEqual(self.call("run", "NXXXXXXXX")[0], 2)
        with mock.patch.dict(os.environ, {"NMR_CLI": "no-such-command"}):
            self.assertEqual(self.call("verify", "--all")[0], 2)
