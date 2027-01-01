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
from app.modules.dataset import bags, publication, reader, storage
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


# Stands in for nmr-cli: one spectrum per experiment, in no useful order and with new ids every time.
READER = """
import base64, json, sys, uuid
from pathlib import Path
assert sys.argv[1:] == ["serve-spectra"]
for line in sys.stdin:
    asked = json.loads(line)
    folder, picks = Path(asked["dir"]), "d" in asked
    assert asked["s"] and (picks or NOISY)
    if NOISY and picks:
        sys.exit(1)
    name = lambda p: p.relative_to(folder.parent).as_posix()
    one = [p for p in folder.rglob("procpar") if "HSQC" not in p.read_text()]  # like nmr-cli, no 2D Varian
    single = [p for p in folder.rglob("*") if p.suffix in {".jdx", ".jdf"} and "BLOCKS" not in p.read_text("latin-1")]
    found = sorted([*folder.rglob("acqus"), *single, *one], reverse=True)[BROKEN:]
    spectra = [{"id": str(uuid.uuid4()), "selector": {"files": [name(p)]}, "ranges": {"values": [{"from": 1, "to": 2}] if picks else []}, "info": {
        "nucleus": "1H", "dimension": 1, "experiment": "1d", "name": "x" if p in single else name(p.parent)}} for p in found]
    Path(asked["o"]).write_text(json.dumps({"nmriumState": {"version": 1, "data": {"spectra": spectra,
        "sources": [{"id": str(uuid.uuid4()), "entries": [{"relativePath": name(p)} for p in folder.rglob("*") if p.is_file()]}],
    }}, "logs": [], "hints": json.loads(Path(asked["hints"]).read_text()),
        "images": [{"id": s["id"], "image": base64.b64encode(b"png").decode()} for s in spectra]}))
    print(json.dumps({"done": True}), flush=True)
"""


def enter_context(case, context):
    """unittest's enterContext, which only Python 3.11 has."""
    value = context.__enter__()
    case.addCleanup(context.__exit__, None, None, None)
    return value


class FakeS3:
    """The S3 calls that sync uses."""

    class exceptions:
        class NoSuchKey(Exception):
            pass

    def __init__(self):
        self.objects = {}

    def get_paginator(self, _):
        return self

    def paginate(self, Bucket, Prefix):
        yield {"Contents": [{"Key": k, "Size": len(v), "ETag": f'"{hashlib.md5(v).hexdigest()}"'}
                            for k, v in self.objects.items() if k.startswith(Prefix)]}

    def put_object(self, Bucket, Key, Body, **condition):
        self.objects[Key] = Body if isinstance(Body, bytes) else Body.read()

    def get_object(self, Bucket, Key):
        if Key not in self.objects:
            raise self.exceptions.NoSuchKey
        body = self.objects[Key]
        return {"Body": io.BytesIO(body), "ETag": f'"{hashlib.md5(body).hexdigest()}"'}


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

    def test_probe_head_in_a_title_is_not_a_clue(self):
        self.experiment("2", data=b"5678")
        acqus = self.src / "2/acqus"
        acqus.write_text(acqus.read_text().replace("##END=", "##$PROBHD= <Z109742_0036 (CPQCI 600S3)>\n##END="))
        (self.src / "1/pdata/1/title").write_text("CPQCI\n")
        self.assertEqual(self.add_and_run()[0], 0)
        self.assertIn("CPQCI", next(self.root.glob("anonymised/N*/2/acqus")).read_text())

    def test_pulse_program_name_in_a_title_is_not_a_clue(self):
        self.experiment("2", pulprog="hmbcgplpndqf", data=b"5678")
        (self.src / "2/pdata/1/title").write_text("Code menthol\nhmbcgp_short.x CDCl3 hmbcgp\n")
        code, text, _, _ = self.add_and_run()
        self.assertEqual(code, 0, text)

    def test_noah_selective_noe_and_crapt_are_experiments(self):
        self.experiment("2", pulprog="noah2_BScqcqse", data=b"5678")
        (self.src / "2/pdata/1/title").write_text("Code menthol\nNOAH-2 BS - 2D HMBC & HSQC\n")
        self.experiment("3", pulprog="selnogp", data=b"91011")
        (self.src / "3/pdata/1/title").write_text("Code menthol\nSELNOGP\n")
        self.experiment("4", pulprog="crapt", data=b"1213")
        (self.src / "4/pdata/1/title").write_text("Code menthol\n100 mg CRAPT AQ 3 s D1 0.5 s\n")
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
            self.assertEqual(code, 0, text)
            for t in tables:
                self.assertIn(b"NOTHERS22", bucket.objects[t])
                self.assertIn(sid.encode(), bucket.objects[t])
            self.assertIn(f"anonymised/{sid}/1/fid", bucket.objects)
            bucket.objects.update({t: f"id,x\r\nNOTHERS22,1\r\n{sid},old\r\n".encode() for t in tables})
            self.assertEqual(self.call("sync", "b", "--upload")[0], 0)  # own rows can be updated
            self.correct(withhold="mixture")
            self.call("sync", "b", "--upload")
            self.assertNotIn(sid.encode(), bucket.objects["anonymised/index.csv"])  # and taken out
            self.assertIn(b"NOTHERS22", bucket.objects["anonymised/index.csv"])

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

    def bag(self, *args, broken=0, noisy=False):
        """Run bag against a stand-in for nmr-cli that describes each experiment it finds."""
        script = self.src.parent / "reader.py"
        script.write_text(READER.replace("BROKEN", str(broken)).replace("NOISY", str(noisy)))
        with mock.patch.dict(os.environ, {"NMR_CLI": f"{sys.executable} {script}"}):
            return self.call("bag", *(args or ["--all"]))

    def bagged(self):
        self.experiment("2", data=b"\5\6\7\x08")
        (self.src / ".a.jdx").write_text(JDX.format(table="0 1 2 3"))
        (self.src / "1/Icon\r").write_bytes(b"")  # a manifest cannot name it
        (self.src / "1/a\rb").write_bytes(b"")
        _, _, row, _ = self.add_and_run()
        (self.root / "standardised").mkdir()
        (self.root / bags.COLLECTIONS).write_text(json.dumps({"t": {"licence": "CC0-1.0", "publisher": "Unpublished", "authors": [
            {"given": "Ada", "family": "Example", "affiliation": "A University"}]}}))
        code, text = self.bag()
        self.assertEqual(code, 0, text)
        bag = self.root / "standardised" / row["id"]
        return row["id"], next((bag / "data").iterdir()), bag

    def test_bag_is_like_the_ones_of_nmrxiv(self):
        sid, payload, bag = self.bagged()
        self.assertEqual(sorted(p.name for p in bag.iterdir()),
                         ["bag-info.txt", "bagit.txt", "data", "manifest-sha256.txt", "tagmanifest-sha256.txt"])
        self.assertEqual(payload.name, "menthol_89-78-1")
        self.assertEqual({p.name for p in payload.iterdir() if p.is_dir()}, {"1_1h", "2_1h", "3_1h", "nmrxiv-meta"})
        self.assertEqual((payload / "1_1h/fid").read_bytes(), (self.src / "1/fid").read_bytes())
        self.assertEqual((payload / "1_1h/audita.txt").read_text(), "menthol")  # as received
        self.assertFalse((payload / "1_1h/pdata/700").exists())  # tuning curve
        self.assertEqual(self.files(payload / "3_1h"), ["a-readable-1.jdx", "a.jdx"])  # NMRium skips the wrapped original
        for line in (bag / "manifest-sha256.txt").read_text().splitlines():
            checksum, name = line.split(" ", 1)
            self.assertEqual(hashlib.sha256((bag / name).read_bytes()).hexdigest(), checksum)
        schema = json.loads((payload / "nmrxiv-meta/bio-schema.json").read_text())
        self.assertEqual([p["description"] for p in schema["hasPart"]], ["1_1h", "2_1h", "3_1h"])
        self.assertEqual(schema["hasPart"][0]["measurementTechnique"]["@id"], "CHMO:0000593")
        self.assertEqual(schema["license"]["@id"], "CC0-1.0")
        author = schema["author"][0]["author"]
        self.assertEqual((author["name"], author["affiliation"]), ("Ada Example", "A University"))
        self.assertNotIn("sameAs", author)  # no ORCID given, so none is shown
        self.assertNotIn("@id", schema)
        self.assertIn('family-names: "Example"', (payload / "nmrxiv-meta/CITATION.cff").read_text())
        spectra = json.loads((payload / f"nmrxiv-meta/{sid}.nmrium").read_text())["nmriumState"]["data"]["spectra"]
        self.assertEqual([s["info"]["name"] for s in spectra], [f"{payload.name}/{n}" for n in ("1_1h", "2_1h", "3_1h")])
        self.assertTrue(all(s["ranges"]["values"] for s in spectra))
        self.assertEqual(self.files(payload / "nmrxiv-meta/images"), sorted(f"{s['id']}.png" for s in spectra))
        self.assertEqual(self.call("validate", "--all"), (0, "1 checked, 0 with problems\n"))

    def test_bag_is_rebuilt_only_when_something_changed(self):
        sid, _, bag = self.bagged()
        self.assertIn("1 already up to date", self.bag()[1])
        self.assertIn("1 built", self.bag("--all", "--force")[1])
        (self.root / bags.COLLECTIONS).write_text(json.dumps({"t": {"licence": "CC-BY-4.0"}}))
        self.assertIn("1 built", self.bag()[1])
        self.assertEqual(self.call("validate", sid)[0], 0)

    def test_withheld_sample_loses_its_bag(self):
        sid, _, bag = self.bagged()
        index = self.root / "original/index.csv"
        rows = tool.read_csv(index)
        tool.write_csv(index, [{**rows[0], "anonymised": "withheld"}, {**rows[0], "id": "N22222222"}], list(rows[0]))
        self.assertIn("removed", self.bag()[1])
        self.assertFalse(bag.exists())

    def test_validate_finds_damage(self):
        sid, payload, bag = self.bagged()
        fid = payload / "1_1h/fid"
        good = fid.read_bytes()
        fid.write_bytes(b"other")
        code, text = self.call("validate", "--all")
        self.assertEqual(code, 1)
        self.assertIn("differ from manifest", text)
        fid.write_bytes(good)
        (payload / "extra").write_text("x")
        self.assertIn("extra", self.call("validate", sid)[1])
        (payload / "extra").unlink()
        self.assertEqual(self.call("validate", sid)[0], 0)

    def test_unreadable_experiment_is_listed_and_unreadable_sample_keeps_its_old_bag(self):
        sid, payload, bag = self.bagged()
        code, text = self.bag("--all", "--force", broken=2)  # only the first experiment opens
        self.assertEqual(code, 0, text)
        self.assertEqual(tool.read_csv(self.root / "standardised/index.csv")[0]["not_in_viewer"], "2_1h;3_1h")
        second = json.loads((payload / "nmrxiv-meta/bio-schema.json").read_text())["hasPart"][1]
        self.assertEqual(second["keywords"], ["CDCl3", "1D", "1H"])
        self.assertEqual(self.call("validate", "--all")[0], 0)
        code, text = self.bag("--all", "--force", broken=3)
        self.assertEqual(code, 1)
        self.assertIn("opened none of 3 experiments", text)
        self.assertEqual(self.call("validate", "--all")[0], 0)

    def test_bag_without_peaks_if_picking_them_fails(self):
        sid, payload, _ = self.bagged()
        self.assertEqual(self.bag("--all", "--force", noisy=True)[0], 0)
        spectra = json.loads((payload / f"nmrxiv-meta/{sid}.nmrium").read_text())["nmriumState"]["data"]["spectra"]
        self.assertEqual([s["ranges"]["values"] for s in spectra], [[], [], []])

    def test_imaginary_part_alone_is_left_out(self):
        proc = self.src / "1/pdata/1"
        (proc / "1r").rename(proc / "1i")
        (self.src / "1/pdata/2").mkdir()
        (self.src / "1/pdata/2/1r").write_bytes(b"\1\1\1\1")  # a spectrum without its parameters
        _, payload, _ = self.bagged()
        self.assertEqual(self.files(payload / "1_1h/pdata"), ["1/procs", "1/title"])

    def test_experiment_numbers(self):
        self.assertEqual(bags.numbers(["a/10", "a/11", "a/x.jdx"]), [10, 11, 12])
        self.assertEqual(bags.numbers(["a/1", "b/1"]), [1, 2])

    def test_water_suppression_is_a_proton_spectrum(self):
        for program, dimension, name in (("noesypr1d", 1, "1h"), ("tnnoesy", 1, "1h"), ("NOESY1D", 1, "noesy"), ("noesygpph", 2, "noesy"),
                                         ("selnogp", 1, "1h"), ("deptsp135", 1, "dept")):
            info = bags.named({"nucleus": ["1H"], "dimension": dimension, "pulseSequence": program, "solvent": ""})
            self.assertEqual(bags.short_name(info), name)

    def test_structure_comes_from_the_compound_table(self):
        rows = [{"id": "A", "smiles": ""}, {"id": "B", "smiles": ""}, {"id": "C", "smiles": "C"}]
        table = [{"compound_id": "1", "formula": "C2H6", "smiles": "CC", "inchi": "i", "inchikey": "k"}]
        links = [{"compound_id": "1", "sample_id": i, "compounds_in_sample": n} for i, n in (("A", "1"), ("B", "2"), ("C", "1"))]
        bags.add_structures(rows, table, links)
        self.assertEqual([r["smiles"] for r in rows], ["CC", "", "C"])  # a mixture and a stated structure are left

    def test_published_facts_of_chemotion(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "data").mkdir()
            (Path(folder) / publication.CHEMOTION).write_text(json.dumps({
                "@id": "https://doi.org/10.1234/s", "datePublished": "2025-01-02", "hasPart": {"about": {"hasPart": [
                    {"@id": "https://doi.org/10.1234/a", "analyses": "CRR-1", "license": {"rightsIdentifier": "CC-BY-4.0"}}]}},
                "author": {"givenName": "Ada", "familyName": "Example", "identifier": "0000-0001"}}))
            study = publication.study_of({"id": "N", "source": "chemotion", "original_name": "s", "licence": "CC-BY-4.0", "smiles": "C"},
                                         Path(folder))
        self.assertEqual((study["doi"], study["authors"][0]["orcid"]), ("10.1234/s", "https://orcid.org/0000-0001"))
        self.assertEqual(publication.facts_for(study, "data/CRR-1/x.zip: 1")["doi"], "10.1234/a")
        entry = bags.dataset_entry(study, "1_1h", "data/CRR-1/x.zip: 1", {"nucleus": "1H", "experiment": "1d"})
        self.assertEqual(entry["@id"], "10.1234/a")

    def test_published_facts_of_an_acs_article(self):
        row = {"id": "N", "source": "acs-jnatprod", "original_name": "4", "licence": "CC BY-NC 4.0", "doi": "10.1021/acs.x", "smiles": "C",
               "credit": "Ada\nB. Example; Yi-Ming van der Berg; Total, New Synthesis, J. Nat. Prod. 2024, 10.1021/acs.x.s002"}
        study = publication.study_of(row, Path("."))
        self.assertEqual([(a["given"], a["family"]) for a in study["authors"]], [("Ada B.", "Example"), ("Yi-Ming", "van der Berg")])
        self.assertEqual((study["doi"], study["licence"]), ("10.1021/acs.x.s002", "CC-BY-NC-4.0"))
        self.assertEqual(study["citations"], [{"title": "Total, New Synthesis", "doi": "10.1021/acs.x"}])
        row["credit"] += ", 10.1021/acs.x.s003"  # nothing says which of the two holds this sample
        self.assertNotIn("doi", publication.study_of(row, Path(".")))

    def test_every_acs_journal_is_recognised(self):
        for journal in ("J. Am. Chem. Soc.", "ACS Omega", "Org. Process Res. Dev."):
            row = {"id": "N", "source": "acs-x", "original_name": "x", "doi": "10.1021/x", "licence": "CC BY-NC 4.0", "smiles": "C",
                   "credit": f"Ada Example; Making a, b and 2,3-c, {journal} 2024, 10.1021/x.s002"}
            study = publication.study_of(row, Path("."))
            self.assertEqual((study["citations"][0]["title"], study["authors"][0]["family"]), ("Making a, b and 2,3-c", "Example"))

    def test_published_facts_of_a_bmrb_entry(self):
        row = {"id": "N", "source": "bmrb", "source_path": "bmse000001/sample_1", "original_name": "x", "doi": "10.13018/BMSE000001", "smiles": "C",
               "licence": 'public domain (bmrb.io: "...")', "credit": "Ada Example; Rebecca Del Conte", "version": "2017-12-19",
               "extra_clues": "bmse000001;NMR quality control of fragment libraries for screening"}
        study = publication.study_of(row, Path("."))
        self.assertEqual([(a["given"], a["family"]) for a in study["authors"]], [("Ada", "Example"), ("Rebecca", "Del Conte")])
        self.assertEqual([c["doi"] for c in study["citations"]], ["10.1007/s10858-020-00327-9", "10.1093/nar/gkac1050"])
        self.assertEqual(publication.bio_schema(study, [])["license"]["url"], "https://bmrb.io")
        cff = publication.citation_cff(study)
        self.assertIn('license-url: "https://bmrb.io"', cff)
        self.assertNotIn("license: ", cff)

    def test_published_facts_of_a_zenodo_record(self):
        row = {"id": "N", "source": "zenodo", "source_path": "123/1d", "original_name": "1d", "doi": "10.5281/zenodo.123", "smiles": "C",
               "licence": "cc-zero", "credit": "Example, Ada; Müller, Max (paper: 10.1000/x)", "version": "2021-07-06T17:18:39+00:00"}
        study = publication.study_of(row, Path("."))
        self.assertEqual([(a["given"], a["family"]) for a in study["authors"]], [("Ada", "Example"), ("Max", "Müller")])
        self.assertEqual((study["licence"], study["url"]), ("CC0-1.0", "https://zenodo.org/records/123"))
        self.assertEqual(study["citations"][0]["doi"], "10.1000/x")
        self.assertIn("license: ", publication.citation_cff(study))

    def test_published_facts_of_another_repository(self):
        row = {"id": "N", "source": "angewandte", "source_path": "10.17035_d.1/2a", "original_name": "2a", "doi": "10.17035/d.1", "smiles": "C",
               "licence": "cc-by-nc-4.0", "credit": "Ada van Example; M Müller (paper: 10.1002/x)", "version": ""}
        study = publication.study_of(row, Path("."))
        self.assertEqual([(a["given"], a["family"]) for a in study["authors"]], [("Ada", "van Example"), ("M", "Müller")])
        self.assertEqual((study["licence"], study["url"], study["publisher"]["name"]),
                         ("CC-BY-NC-4.0", "https://doi.org/10.17035/d.1", "Cardiff University"))

    def test_a_missing_page_for_pictures_is_noticed(self):
        with mock.patch.dict(os.environ, {"BASE_NMRIUM_URL": "http://127.0.0.1:9/"}), self.assertRaises(reader.UsageError):
            reader.check_viewer()

    def test_hydrogens_of_one_known_compound(self):
        def count(*smiles):
            return bags.hydrogens({"molecules": [{"smiles": s} for s in smiles]})
        self.assertEqual(count("CCO.Cl"), {"hydrogens": 6, "exchangeable": 1})
        self.assertEqual((count("CCO", "C"), count("")), ({}, {}))

    def test_solvent_of_a_single_experiment_is_corrected(self):
        self.experiment("2", data=b"\5\6\7\x08")
        _, _, row, _ = self.add_and_run()
        self.correct(solvents={"2": "DMSO"})
        code, text = self.bag()
        self.assertEqual(code, 0, text)
        home = next((self.root / "standardised" / row["id"] / "data").iterdir())
        said = {p.parent.name[0]: bags.parameter(p.read_text(), "SOLVENT") for p in home.glob("*/acqus")}
        self.assertEqual(said, {"1": "CDCl3", "2": "DMSO"})

    def test_techniques(self):
        def technique(**info):
            return bags.dataset_entry({"name": "N"}, "1", "1", info)["measurementTechnique"]
        self.assertEqual(technique(nucleus=["1H", "13C"], experiment="hsqc")["@id"], "CHMO:0000604")
        self.assertEqual(technique(nucleus="19F", experiment="1d")["name"], "19F nuclear magnetic resonance spectroscopy")
        self.assertNotIn("@id", technique(nucleus=["1H", "1H"], experiment="noesy"))

    def test_sync_covers_bags_and_leaves_added_metadata_alone(self):
        sid, _, _ = self.bagged()
        bucket = FakeS3()
        bucket.objects[f"metadata/{sid}.json"] = b"{}"
        with mock.patch.object(storage, "connect", return_value=bucket):
            code, text = self.call("sync", "b", "--upload", "--only", "standardised/")
            self.assertEqual(code, 0, text)
            self.assertEqual(self.call("sync", "b", "--upload")[0], 0)
        self.assertIn(f"standardised/{sid}/bagit.txt", bucket.objects)
        self.assertEqual(bucket.objects[f"metadata/{sid}.json"], b"{}")

    def test_unknown_id_and_missing_reader_are_usage_errors(self):
        self.add_and_run()
        self.assertEqual(self.call("run", "NXXXXXXXX")[0], 2)
        with mock.patch.dict(os.environ, {"NMR_CLI": "no-such-command"}):
            self.assertEqual(self.call("verify", "--all")[0], 2)
