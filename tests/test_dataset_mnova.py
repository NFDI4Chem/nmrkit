"""The reader for MestReNova documents, tested on made-up documents in the same layout."""
import argparse
import contextlib
import csv
import gzip
import io
import json
import struct
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

from app.modules.dataset.mnova import MnovaError, collect, read

PEAK, METHYL, PROTON, OTHER = (bytes([n]) * 16 for n in (1, 2, 3, 4))
ETHANOL = """
  Test

  3  2  0  0  0  0  0  0  0  0999 V2000
    0.0000    0.0000    0.0000 C   0  0  0  0  0  0
    1.0000    0.0000    0.0000 C   0  0  0  0  0  0
    2.0000    0.0000    0.0000 O   0  0  0  0  0  0
  1  2  1  0
  2  3  1  0
M  END
"""


def u32(n):
    return struct.pack(">I", n)


def f64(x):
    return struct.pack(">d", x)


def blob(data):
    return u32(len(data)) + data


def text(value):
    return blob(value.encode("utf-16-be"))


def parameter(name, *values, shown=1):
    head = bytes.fromhex("0000000d0000000500000000") + bytes([shown]) + u32(1000) + u32(len(values))
    return head + b"".join(u32(0) + text("acqus") + u32(0xFFFFFFFF) + b"\xff" + text(v) for v in values) + b"\xec" + text(name)


def spectrum(nucleus, solvent="CDCl3", title="run.1.fid"):
    nuclei = [nucleus] if isinstance(nucleus, str) else nucleus
    return (parameter("Data File Name", "/x/fid") + parameter("Title", title) + parameter("Site", "", shown=0)
            + parameter("Solvent", solvent) + parameter("Nucleus", *nuclei) + parameter("Experiment", "1D"))


def multiplet(uuid, shift, kind, couplings, atoms, label):
    inner = b"\0" * 80 + b"\xff\xff" + b"\0" * 8 + b"\1\1\1"
    body = u32(len(inner)) + inner + b"\0" * 4 + f64(shift) + b"\0" * 8 + u32(len(couplings))
    body += b"".join(u32(0) + f64(j) + f64(0) for j in couplings) + u32(atoms) + text(label) + text(kind) + b"\0" * 40
    return b"\0" * 8 + uuid + blob(body)


def shift(uuid, value, joined=()):
    if not joined:
        return blob(u32(0) + uuid + b"\1") + f64(value) * 2
    record = u32(0x21) + u32(8) + b"\0" * 8 + u32(len(joined)) + b"".join(u + b"\1" for u in joined)
    # The lengths in front do not matter to the reader, the end does.
    record = b"\0" * 4 + record + f64(value) + uuid + b"\1"
    return blob(record) + f64(value - 0.5) + f64(value + 0.4)


def entry(*shifts, **correlations):
    links = b"".join(blob(k.encode()) + u32(len(v)) + b"".join(u32(0) + u32(a) + bytes([h]) for a, h in v)
                     for k, v in correlations.items())
    return blob(b"\0" * 48) + u32(len(shifts)) + b"".join(shifts) + u32(len(correlations)) + links


def atom(label, *entries, extra=b"", count=0):
    fields = blob(b"Number") + u32(12) + blob(label.encode())
    fields += blob(b"1H-ChemShift") + u32(0) + u32(0xFFFFFFFF)  # empty, and never a result
    fields += extra
    if entries:
        fields += blob(b"NMR Assignment") + u32(12) + blob(u32(0) + u32(len(entries)) + b"".join(entries))
    return b"\0\0\0\x14" + b"\0" * 20 + blob(b"\0" * 16) + blob(u32(2 + count + bool(entries)) + fields) + blob(b"\0" * 14)


def molecule(*atoms, molfile=ETHANOL):
    return blob(molfile.encode()) + blob(u32(len(atoms)) + b"".join(atoms))


def document(*parts):
    head = b"Mestrelab Research S.L.\xf1\xe2\xd3\xc4\0" + text("MestReNova") + text("14.2.0-26256")
    return head + b"".join(b"\0" * 6 + p for p in parts)


COLOUR = blob(b"Color") + u32(67) + b"\0" * 11
ASSIGNED = molecule(
    atom("2", entry(shift(PEAK, 18.1), HSQC=[(0, 1)]), *[entry(shift(METHYL, 1.22), HSQC=[(0, 0)])] * 3),
    atom("1", entry(shift(OTHER, 58.2, joined=(PEAK, OTHER))), entry(shift(b"\0" * 16, 3.7)), extra=COLOUR, count=1),
    atom("OH", entry(), entry(shift(PROTON, 2.6))),
)
FULL = document(
    ASSIGNED, multiplet(METHYL, 1.22, "t", [7.0, 7.0], 3, "2"), spectrum("1H"), b"\0" * 20 + PROTON,
    spectrum("13C", title="run.2.fid"), b"\0" * 20 + PEAK, spectrum(["1H", "13C"], title="run.3.ser"), b"\0" * 9 + OTHER,
)


class ReaderTest(unittest.TestCase):
    def test_parameters_of_every_spectrum(self):
        spectra = read(FULL)["spectra"]
        self.assertEqual([s["parameters"]["Nucleus"] for s in spectra], ["1H", "13C", ["1H", "13C"]])
        self.assertEqual(spectra[0]["parameters"]["Solvent"], "CDCl3")
        self.assertEqual(spectra[0]["parameters"]["Site"], "")

    def test_version(self):
        self.assertEqual(read(FULL)["version"], "14.2.0-26256")

    def test_multiplet_belongs_to_the_spectrum_after_it(self):
        spectra = read(FULL)["spectra"]
        self.assertEqual([len(s["multiplets"]) for s in spectra], [1, 0, 0])
        found = spectra[0]["multiplets"][0]
        self.assertEqual((found["shift"], found["multiplicity"], found["couplings"], found["atoms"], found["label"]),
                         (1.22, "t", [7.0, 7.0], 3, "2"))

    def test_multiplet_of_version_6_has_no_id(self):
        old = b"\0\0\0\x0f\0\0\0\0" + b"\xff\xff" + b"\0" * 8 + b"\1\1\1" + b"\0" * 4 + f64(7.8) + b"\0" * 8 + u32(1)
        old += u32(0) + f64(8.57) + f64(0) + u32(1) + text("C") + text("d") + f64(0.4) + b"\0" * 20
        (found,) = read(document(old, spectrum("1H")))["spectra"][0]["multiplets"]
        self.assertEqual((found["shift"], found["couplings"], found["label"]), (7.8, [8.57], "C"))

    def test_assignments(self):
        (found,) = read(FULL)["molecules"]
        self.assertIsNone(found["error"])
        methyl, methylene, hydroxyl = found["atoms"]
        self.assertEqual([e["shifts"][0]["value"] for e in methyl["entries"]], [18.1, 1.22, 1.22, 1.22])
        self.assertEqual([e["shifts"][0]["nucleus"] for e in methyl["entries"]], ["13C", "1H", "1H", "1H"])
        self.assertEqual(methyl["entries"][0]["correlations"], {"HSQC": [[0, 1]]})
        self.assertEqual(methyl["entries"][1]["shifts"][0]["multiplet"], METHYL.hex())
        self.assertEqual((methylene["label"], hydroxyl["entries"][0]["shifts"]), ("1", []))
        self.assertEqual(hydroxyl["entries"][1]["shifts"][0]["value"], 2.6)

    def test_shift_joined_from_several_peaks_keeps_its_range(self):
        joined = read(FULL)["molecules"][0]["atoms"][1]["entries"][0]["shifts"][0]
        self.assertAlmostEqual(joined["value"], 58.2)
        self.assertAlmostEqual(joined["low"], 57.7)
        self.assertEqual((joined["source"], joined["others"]), (OTHER.hex(), [PEAK.hex()]))

    def test_peak_is_found_in_a_spectrum_of_its_nucleus(self):
        atoms = read(FULL)["molecules"][0]["atoms"]
        self.assertEqual(atoms[0]["entries"][0]["shifts"][0]["spectrum"], 1)
        self.assertEqual(atoms[2]["entries"][1]["shifts"][0]["spectrum"], 0)

    def test_predicted_shifts_are_not_read(self):
        predicted = blob(b"Background Prediction-13C-ChemShift") + u32(12) + blob(f64(99.9))
        data = document(molecule(*[atom("1", extra=predicted, count=1)] * 3), spectrum("13C"))
        self.assertNotIn("99.9", json.dumps(read(data)["molecules"]))

    def test_unknown_field_type_does_not_hide_assignments(self):
        odd = blob(b"Odd") + u32(127) + b"\0" * 30
        lost = read(document(molecule(atom("1", entry(shift(PEAK, 18.1)), extra=odd, count=1))))
        self.assertFalse([m for m in lost["molecules"] if not m["error"]])

    def test_other_files_are_refused(self):
        with self.assertRaises(MnovaError):
            read(b"PK\3\4 something else")

    def test_cut_off_document_does_not_crash(self):
        for end in range(60, len(FULL), 41):
            read(FULL[:end])


class Bucket:
    """As much of S3 as the command uses."""

    def __init__(self, files):
        self.files = files

    def get_object(self, Bucket, Key, Range=None):
        data = self.files[Key]
        if Range:
            start, end = map(int, Range.removeprefix("bytes=").split("-"))
            data = data[start:end + 1]
        return {"Body": io.BytesIO(data), "ETag": '"1"'}

    def put_object(self, Bucket, Key, Body):
        self.files[Key] = Body

    def get_paginator(self, name):
        return self

    def paginate(self, Bucket, Prefix):
        return [{"Contents": [{"Key": k, "Size": len(v)} for k, v in self.files.items() if k.startswith(Prefix)]}]


def archive(**members):
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w", zipfile.ZIP_DEFLATED) as z:
        for name, content in members.items():
            z.writestr(name + ".mnova", content)
    return data.getvalue()


PLAIN = document(molecule(atom("1"), atom("2"), atom("3")), spectrum("1H"))
INDEX = """id,source,source_path,original_name,smiles,inchikey,review
NAAAAAAAA,here,/a,ethanol,CCO,LFQSCWFLJHTTHZ-UHFFFAOYSA-N,
NBBBBBBBB,paper,10.1/a#3a,3a,,,
NCCCCCCCC,paper,10.1/b#1,1,,,
NDDDDDDDD,paper,10.1/b#2,2,,,
"""


class StructureTest(unittest.TestCase):
    def test_coordinates_too_large_for_their_columns(self):
        large = ETHANOL.replace("    1.0000    0.0000    0.0000 C", "-278499.0236-694792.2002    0.0000 C")
        self.assertEqual(collect.structure(large)["smiles"], "CCO")
        (found,) = read(document(molecule(atom("2", entry(shift(PEAK, 18.1))), atom("1", entry(shift(OTHER, 58.2))), atom("3"),
                                          molfile=large)))["molecules"]
        self.assertEqual([a["element"] for a in found["atoms"]], ["C", "C", "O"])


class CollectTest(unittest.TestCase):
    def setUp(self):
        self.bucket = Bucket({
            "original/index.csv": INDEX.encode(),
            "original/NAAAAAAAA/files/a.mnova": FULL,
            "original/NBBBBBBBB/files/x.zip": archive(**{"run/3a": PLAIN, "__MACOSX/3a": PLAIN}),
            "original/NCCCCCCCC/files/x.zip": archive(**{"run/1": PLAIN}),
            "original/NDDDDDDDD/files/x.zip": archive(**{"run/2": PLAIN, "broken": b"nothing"}),
            "original/NDDDDDDDD/files/bad.zip": b"not an archive",
        })
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        a = argparse.Namespace(files=[], bucket="b", source=None, root=self.root, upload=True, workers=1)
        serial = mock.Mock(side_effect=lambda n: contextlib.nullcontext(mock.Mock(map=map)))
        with mock.patch.object(collect, "ProcessPoolExecutor", serial), \
                mock.patch.object(collect, "connect", return_value=self.bucket), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(collect.run(a, {}, self.bucket), 0)

    def table(self, name):
        data = self.bucket.files["mnova/" + name]
        data = gzip.decompress(data) if name.endswith(".gz") else data
        return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))

    def test_documents_also_inside_archives(self):
        rows = self.table("documents.csv")
        self.assertEqual([(r["sample_id"], r["member"]) for r in rows],
                         [("NAAAAAAAA", ""), ("NBBBBBBBB", "run/3a.mnova"), ("NCCCCCCCC", "run/1.mnova"),
                          ("NDDDDDDDD", ""), ("NDDDDDDDD", "broken.mnova"), ("NDDDDDDDD", "run/2.mnova")])
        self.assertIn("cannot be opened", rows[3]["problem"])
        self.assertIn("not a MestReNova", rows[4]["problem"])

    def test_assignment_rows(self):
        rows = self.table("assignments.csv.gz")
        first = rows[0]
        self.assertEqual((first["atom"], first["hydrogen"], first["nucleus"], first["shift"], first["solvent"]),
                         ("1", "0", "13C", "18.1", "CDCl3"))
        self.assertEqual((rows[1]["multiplicity"], rows[1]["couplings_Hz"], rows[1]["correlations"]), ("t", "7 7", "HSQC:1.0"))

    def test_structures_are_compared_with_the_index(self):
        self.assertEqual({r["sample_id"]: r["agrees"] for r in self.table("structures.csv")},
                         {"NAAAAAAAA": "yes", "NBBBBBBBB": "", "NCCCCCCCC": "", "NDDDDDDDD": ""})

    def test_drawing_shared_by_a_paper_is_no_suggestion(self):
        self.assertEqual([(r["sample_id"], r["smiles"]) for r in self.table("structure-suggestions.csv")], [("NBBBBBBBB", "CCO")])


if __name__ == "__main__":
    unittest.main()
