"""The NP-MRD source, tested on made-up archives."""
import contextlib
import io
import json
import struct
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

from app.modules.dataset.anonymise import VENDOR_PULSE
from app.modules.dataset.common import unpack
from app.modules.dataset.sources import npmrd
from tests.test_dataset import enter_context

ACQUS = "##TITLE= x\n##$SOLVENT= <{}>\n##END=\n"
JCAMP = "##TITLE={}\n##JCAMP-DX=5.00 $$ {}\n##.SOLVENT NAME={}\n##END=\n"


def experiment(signal: bytes, solvent="CDCl3", folder="1H_1D/") -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        z.writestr(f"{folder}acqus", ACQUS.format(solvent))
        z.writestr(f"{folder}fid", signal)
    return out.getvalue()


def wrap_offsets(path: Path, wrap: int) -> None:
    """Store member positions modulo `wrap`, as archives above 4 GB do that were written without zip64."""
    data = bytearray(path.read_bytes())
    size, start = struct.unpack_from("<II", data, len(data) - 10)
    at = start
    while data[at:at + 4] == b"PK\1\2":
        lengths = struct.unpack_from("<3H", data, at + 28)
        offset, = struct.unpack_from("<I", data, at + 42)
        struct.pack_into("<I", data, at + 42, offset % wrap)
        at += 46 + sum(lengths)
    struct.pack_into("<I", data, len(data) - 6, wrap - 1)
    path.write_bytes(data)


class NpMrd(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cache = Path(tmp.name)
        enter_context(self, mock.patch.object(npmrd, "ARCHIVES", [("deposited", "http://x/a.zip"), ("backfilled", "http://x/b.zip")]))
        enter_context(self, mock.patch.object(npmrd, "METADATA", ["http://x/m.zip"]))
        enter_context(self, contextlib.redirect_stdout(io.StringIO()))
        about = [{"accession": f"NP000000{n}", "name": f"compound {n}", "inchikey": f"KEY{n}", "synonyms": {"synonym": ["a;b", "c"]}}
                 for n in (1, 2, 3)]
        self.archive("m.zip", {"m.json": json.dumps({"np_mrd": {"natural_product": about}})})

    def archive(self, name, members):
        with zipfile.ZipFile(self.cache / name, "w") as z:
            for member, content in members.items():
                z.writestr(member, content)
        return self.cache / name

    def test_samples(self):
        self.archive("a.zip", {
            "NP0000001_1_1H_1D.zip": experiment(b"one"),
            "NP0000001_2_13C_1D.zip": experiment(b"two", "CDCL3"),
            "NP0000002_8_1H_1D.zip": experiment(b"eight", "H2O+D2O"),
            "NP0000002_9_1H_1D.zip": experiment(b"nine again", "H2O+D2O_met"),
            "NP0000001_3_1H_1D.zip": experiment(b"three", "DMSO"),
            "NP0000001_4_1H_1D.zip": experiment(b"both"),
            "NP0000002_5_1H_1D.zip": experiment(b"both"),
            "NP0000003_6_1H_1D.zip": b"not a zip file",
            "NP0000009_7_1H_1D.zip": experiment(b"nine", "")})
        self.archive("b.zip", {
            "NP0000001_nmroned_1_2.jdx": JCAMP.format("x", "ACD/SpecManager v 9.11", "DEUTERIUM OXIDE"),
            "NP0000001_nmroned_3_4.jdx": JCAMP.format("Simulated spectrum from assignments", "", "D2O"),
            "NP0000001_nmroned_5_6.jdx": JCAMP.format("x", "another program", "D2O")})
        source = npmrd.NpMrd(self.cache)
        with mock.patch.object(npmrd, "current_accession", side_effect={"NP0000009": "NP0000003"}.get) as asked:
            samples = {s.path.removeprefix(npmrd.PAGE): s for s in source.samples()}
            asked.assert_called_once_with("NP0000009")
        self.assertEqual({k: len(source.parts[s.path]) for k, s in samples.items()}, {
            "NP0000001#deposited,cdcl3": 2, "NP0000001#deposited,dmso": 1, "NP0000001+NP0000002#deposited,cdcl3": 2,
            "NP0000002#deposited,h2od2o": 2, "NP0000003#deposited,unknown": 1, "NP0000001#backfilled,d2o": 1})
        both = samples["NP0000001+NP0000002#deposited,cdcl3"]
        self.assertEqual((both.inchikey, both.review), ("KEY1; KEY2", "the same signal is listed under 2 compounds"))
        one = samples["NP0000001#deposited,cdcl3"]
        self.assertEqual((one.name, one.clues, one.review, one.kind), ("compound 1", "NP0000001;a b;c", "", "measured"))
        self.assertIn("NonCommercial", one.licence)
        folder = self.cache / "out"
        folder.mkdir()
        source.fetch(one, folder)
        self.assertEqual(sorted(p.name for p in folder.iterdir()), ["NP0000001_1_1H_1D.zip", "NP0000001_2_13C_1D.zip"])

    def test_archive_above_4_gb_without_zip64(self):
        members = {f"m{n}": bytes([n]) * 300 for n in range(9)}
        path = self.archive("big.zip", members)
        wrap_offsets(path, 1000)
        with self.assertRaises(zipfile.BadZipFile):
            zipfile.ZipFile(path).read("m8")
        with mock.patch.object(npmrd, "WRAP", 1000):
            z = npmrd.open_archive(path)
        self.assertEqual({n: z.read(n) for n in members}, members)

    def answer(self, status, length, *chunks):
        answer = mock.MagicMock(headers={"Content-Length": str(length)}, status=status)
        answer.__enter__.return_value = answer
        answer.read.side_effect = [*chunks, b""]
        return answer

    def test_download_continues(self):
        answers = [self.answer(200, 10, b"first"), self.answer(206, 5, b"-half")]
        with mock.patch("urllib.request.urlopen", side_effect=answers) as asked, mock.patch("time.sleep"):
            self.assertEqual(npmrd.download("http://x/new.zip", self.cache / "new.zip").read_bytes(), b"first-half")
        self.assertEqual(asked.call_args.args[0].get_header("Range"), "bytes=5-")

    def test_broken_download_is_not_kept(self):
        answers = [self.answer(200, 10, b"short") for _ in range(npmrd.TRIES)]
        with mock.patch("urllib.request.urlopen", side_effect=answers), mock.patch("time.sleep"), self.assertRaises(OSError):
            npmrd.download("http://x/new.zip", self.cache / "new.zip")
        self.assertFalse((self.cache / "new.zip").exists())


class Shared(unittest.TestCase):
    def test_capital_file_names(self):
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            with zipfile.ZipFile(Path(a) / "x.zip", "w") as z:
                z.writestr("MENTHOL.FID/FID", b"1")
                z.writestr("MENTHOL.FID/PROCPAR", b"2")
            _, (_, tree) = unpack(Path(a), Path(b), [])
            self.assertEqual(sorted(p.name for p in tree.rglob("*")), ["MENTHOL.FID", "fid", "procpar"])

    def test_pulse_words_are_not_names(self):
        for word in ("single", "pulseex2", "proton1ex2", "pfgzzjxp", "ghmbcad", "s2pul"):
            self.assertTrue(VENDOR_PULSE.match(word), word)
        for word in ("menthol", "decanol", "carbonate", "phaseollin", "singlet"):
            self.assertFalse(VENDOR_PULSE.match(word), word)


if __name__ == "__main__":
    unittest.main()
