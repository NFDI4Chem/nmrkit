"""Dataset commands, tested on made-up samples."""
import contextlib
import hashlib
import io
import os
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

from app import cli
from app.modules.dataset import registry as tool
from app.modules.dataset import storage
from app.modules.dataset.common import CAS_RE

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
    """The three S3 calls that sync uses."""

    def __init__(self):
        self.objects = {}

    def get_paginator(self, _):
        return self

    def paginate(self, Bucket, Prefix):
        yield {"Contents": [{"Key": k, "Size": len(v), "ETag": f'"{hashlib.md5(v).hexdigest()}"'}
                            for k, v in self.objects.items() if k.startswith(Prefix)]}

    def put_object(self, Bucket, Key, Body):
        self.objects[Key] = Body.read()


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

    def test_unsupported_format_blocks(self):
        (self.src / "x.jdf").write_bytes(b"JEOL")
        self.assertIn("not supported", self.add_and_run()[1])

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
