"""The review, tested on made-up signals, peaks and structures."""
import argparse
import csv
import io
import json
import struct

import numpy as np
import pytest

pytest.importorskip("rdkit")

from app import cli
from app.modules import history
from app.modules.dataset.tables import table_bytes
from app.modules.review import run
from app.modules.review.axes import diagonal, displacement
from app.modules.review.rules import RULES, check_sample, placeholders, shared_signals
from app.modules.review.scales import corrections, with_measured
from app.modules.review.signals import is_mirrored, jeol_facts, magnitude, read_fid, signal_facts
from app.modules.review.solvents import SOLVENTS, standard_name
from app.modules.review.structures import Structure, element_counts, structure_problems
from tests.test_dataset_import import FakeS3

BASE, WIDTH, POINTS = 100.612769, 24000.0, 32768
RANDOM = np.random.default_rng(1)


def carbon(solvent, moved=0.0, others=(150.0, 128.0), spike=False):
    """Raw signal and parameters of a 13C spectrum in which the solvent is `moved` ppm out of place."""
    s = SOLVENTS[solvent]
    time = np.arange(POINTS) / WIDTH
    centre = 100.0
    half = len(s.lines) // 2
    lines = [((s.carbon + moved - centre) * BASE + (n - half) * s.coupling, h * 60) for n, h in enumerate(s.lines)]
    lines += [((ppm - centre) * BASE, 150) for ppm in others]
    z = sum(h * np.exp(2j * np.pi * hz * time - time * 3) for hz, h in lines) * 10
    z = z + RANDOM.normal(0, 100, POINTS) + 1j * RANDOM.normal(0, 100, POINTS)
    if spike:
        z[0] = 1e7
    raw = np.empty(2 * POINTS, "<i4")
    raw[0::2], raw[1::2] = z.real, z.imag
    return raw.tobytes(), {"NUC1": "13C", "SFO1": str(BASE + centre * BASE * 1e-6), "BF1": str(BASE), "SW_h": str(WIDTH), "DTYPA": "0", "BYTORDA": "0"}


def sample(label, solvent, moved=0.0, **settings):
    raw, acqus = carbon(solvent, moved)
    f = {"nucleus": "13C", "program": "zgpg30", "solvent": label, "BF1": BASE, "SFO1": float(acqus["SFO1"]), "SW_h": WIDTH, "NS": 64, "TE": 298.0,
         "signal": signal_facts(raw, acqus, BASE), "checksum": "a"}
    return {"id": "N1", "problems": [], "experiments": {"1": {**f, **settings}}}


def rules(facts, structure=None):
    return [x.rule for x in check_sample(facts, structure)]


@pytest.mark.parametrize("name", sorted(SOLVENTS))
def test_every_solvent_is_recognised(name):
    raw, acqus = carbon(name)
    ppm, height = signal_facts(raw, acqus, BASE)["solvents"][name]
    assert ppm == pytest.approx(SOLVENTS[name].carbon, abs=0.03)
    assert height > 12


@pytest.mark.parametrize("label, solvent, moved, expected", [
    ("CDCl3", "CDCl3", -0.12, []),
    ("MeOD", "CD3OD", 0.0, []),
    ("MeOD", "CD3OD", -1.40, ["not-calibrated"]),
    ("CDCl3", "CDCl3", 2.0, ["not-calibrated"]),
    ("D2O", "CD3OD", -0.01, ["wrong-solvent"]),
    ("CDCl3", "CDCl3", 2.55, ["dss-scale"]),
    ("CDCl3", "DMSO-d6", 5.24, ["wrong-lock"]),
    ("DMSO", "CDCl3", -4.86, ["wrong-lock"]),
    ("Acetone", "CDCl3", -0.12, ["wrong-solvent"]),
])
def test_solvent_and_scale(label, solvent, moved, expected):
    assert rules(sample(label, solvent, moved)) == expected


def test_labelled_solvent_is_hard_to_overrule():
    facts = sample("CDCl3", "CDCl3", -0.12)
    facts["experiments"]["1"]["signal"]["solvents"] = {"CDCl3": [77.04, 427.0], "C6D6": [128.1, 2068.0]}
    assert rules(facts) == []
    facts["experiments"]["1"]["signal"]["solvents"]["CDCl3"] = [77.9, 4.0]
    assert rules(facts) == ["wrong-solvent"]


def test_wrong_calibration():
    assert rules(sample("CDCl3", "CDCl3", -1.15, SF=BASE * (1 + 1e-7))) == ["scale-off"]


def test_missing_solvent_and_edited_spectra():
    facts = sample("Acetone", "CDCl3")
    facts["experiments"]["1"]["signal"]["solvents"] = {}
    assert rules(facts) == ["solvent-absent"]
    facts["experiments"]["1"]["program"] = "dept135"  # shows no carbon without hydrogen
    assert rules(facts) == []


def test_first_point_spike_does_not_hide_the_spectrum():
    raw, acqus = carbon("CDCl3", spike=True)
    facts = signal_facts(raw, acqus, BASE)
    assert facts["spike"] > 20 and "CDCl3" in facts["solvents"]


def test_empty_signal():
    assert signal_facts(bytes(8 * 1024), {"NUC1": "13C"}, BASE) == {"empty": True}


def test_settings():
    assert rules(sample("CDCl3", "CDCl3", TE=660.0)) == ["temperature"]
    assert rules(sample("CDCl3", "CDCl3", nucleus="Carbon13")) == ["nucleus-name"]
    assert rules(sample("CDCl3", "CDCl3", SF=400.13)) == ["wrong-nucleus-frequency"]


@pytest.mark.parametrize("move, expected", [(0.001, []), (-2.66, ["dss-scale"]), (2.0, ["two-scales"])])
def test_shared_scale(move, expected):
    facts = sample("D2O", "CDCl3", SF=BASE * (1 + move * 1e-6))
    facts["experiments"]["1"]["signal"]["solvents"] = {}
    facts["experiments"]["2"] = {"nucleus": "1H", "program": "zg30", "solvent": "D2O", "BF1": 400.13, "SF": 400.13, "SFO1": 400.132}
    assert rules(facts) == expected


def test_narrow_window_and_element():
    facts = sample("CDCl3", "CDCl3", SW_h=8000.0)
    assert rules(facts, Structure("CC(=O)c1ccccc1")) == ["narrow-window"]
    assert rules(facts, Structure("Cc1ccccc1")) == []
    fluorine = {"nucleus": "19F", "program": "zg", "solvent": "CDCl3", "SFO1": 376.5}
    assert rules({"id": "N1", "experiments": {"1": fluorine}}, Structure("Cc1ccccc1")) == ["element"]


def test_axes():
    ranges = [(1.0, 1.1), (2.3, 2.4), (3.6, 3.65), (5.1, 5.2), (7.2, 7.3), (8.0, 8.05)]
    peaks = [1.05, 2.35, 3.62, 5.15, 7.25, 8.02]
    assert displacement(peaks, ranges, "1H") is None
    assert displacement([p - 0.5 for p in peaks], ranges, "1H") == pytest.approx(0.5, abs=0.06)
    assert diagonal([(p, p) for p in peaks]) is None
    assert diagonal([(p, p + 5) for p in peaks]) == pytest.approx(5, abs=0.03)


def test_structures():
    assert element_counts("4C3H7O.Ti")["C"] == 12
    assert structure_problems("CCO", "C2H6O") == []
    assert structure_problems("[K+].[O-]C=O", "CH2O2.K") == []
    assert [r for r, _ in structure_problems("C.CCO", "C2H6O.CH4")] == ["stray-fragment"]
    assert [r for r, _ in structure_problems("CC[O]", "C2H5O")] == ["open-valence"]
    assert [r for r, _ in structure_problems("CCO", "C3H8O")] == ["formula"]
    assert structure_problems("C", "CH4") == []


def test_shared_signals():
    def facts(sid):
        return {"id": sid, "experiments": {"1": {"checksum": "same"}}}
    three = [facts("N1"), facts("N2"), facts("N3")]
    found = {x.id: x.rule for x in shared_signals(three, {"N1": {"C1"}, "N2": {"C1"}, "N3": {"C2"}})}
    assert found == {i: "same-signal-two-compounds" for i in ("N1", "N2", "N3")}
    found = {x.rule for x in shared_signals(three[:2], {"N1": {"C1"}, "N2": {"C1"}})}
    assert found == {"same-signal-two-samples"}


def test_placeholder():
    links = [{"sample_id": f"N{n}", "compound_id": c} for n in range(5) for c in ("CX", f"C{n}")]
    assert list(placeholders(links)) == ["CX"]
    assert placeholders([*links, {"sample_id": "N9", "compound_id": "CX"}]) == {}


def table(rows):
    return table_bytes(rows, list(rows[0]))


def test_command(monkeypatch):
    s3 = FakeS3()
    raw, acqus = carbon("DMSO-d6", 5.24)
    text = "".join(f"##${k}= {v}\n" for k, v in {**acqus, "PULPROG": "<zgpg30>", "SOLVENT": "<CDCl3>", "NS": 64, "TE": 298}.items())
    bucket = s3.objects("b")
    bucket["anonymised/N1/1/acqus"], bucket["anonymised/N1/1/fid"] = text.encode(), raw
    bucket["original/index.csv"] = table([{"id": "N1", "source": "made-up", "anonymised": "clean", "anonymised_sha256": "x"},
                                          {"id": "N2", "source": "made-up", "anonymised": "held", "anonymised_sha256": ""}])
    bucket["original/compounds.csv"] = table([{"compound_id": "C1", "smiles": "C.CCO", "formula": "C2H6O"}])
    bucket["original/compound-samples.csv"] = table([{"compound_id": "C1", "sample_id": "N1", "compounds_in_sample": "1"}])
    before = dict(bucket)
    monkeypatch.setattr(run, "connect", lambda **_: s3)
    monkeypatch.setattr(run, "ProcessPoolExecutor", run.ThreadPoolExecutor)
    assert cli.main(["dataset", "review", "--bucket", "b", "--all"]) == 0
    rows = list(csv.DictReader(io.StringIO(bucket["review/findings.csv"].decode("utf-8-sig"))))
    assert [(r["rule"], r["id"]) for r in rows] == [("wrong-lock", "N1"), ("stray-fragment", "C1"), ("formula", "C1")]
    assert json.loads(bucket["review/summary.json"])["samples"] == 1
    assert "wrong-lock" in bucket["review/report.html"].decode()
    assert {k: v for k, v in bucket.items() if not k.startswith(("review/", "history/"))} == before  # changes nothing else
    corrected = [line for key, data in bucket.items() if key.startswith("history/") for line in history.lines_of(data)]
    assert [(line["where"], len(line["rows_added"])) for line in corrected] == [("review/scales.csv", 1)]

    monkeypatch.setattr(run, "sample_facts", lambda *_: pytest.fail("read again although nothing changed"))
    assert run.review(argparse.Namespace(bucket="b", ids=[], source=None, all=True, force=False, jobs=1), None, s3) == 0


def test_every_rule_is_explained():
    assert all(r.why and r.fix and r.level in ("error", "warning", "note") for r in RULES.values())
    assert standard_name("MeOD") == standard_name("METHANOL-D4") == "CD3OD"


def test_stored_peaks_that_miss_carbons():
    facts = sample("CDCl3", "CDCl3")
    raw, acqus = carbon("CDCl3", others=(150.0, 140.0, 128.0, 60.0, 30.0, 20.0))
    facts["experiments"]["1"]["signal"] = signal_facts(raw, acqus, BASE)
    assert facts["experiments"]["1"]["signal"]["lines"] == 6
    facts["picked"] = [{"name": "1", "nucleus": "13C", "type": "1d", "program": "zgpg30", "zones": 0, "signals": 2}]
    six = Structure("CCOc1ccccc1")
    assert six.carbons == 6
    assert rules(facts, six) == ["missed-peaks"]
    facts["picked"][0]["signals"] = 5
    assert rules(facts, six) == []


def test_corrections_bring_spectra_to_tms():
    def row(facts, note=""):
        return [(r["experiment"], r["add_ppm"], r["certain"], r["reason"]) for r in corrections(facts, note)]

    assert row(sample("CDCl3", "CDCl3", -0.12)) == []
    assert row(sample("MeOD", "CD3OD", -1.40)) == [("1", pytest.approx(1.40, abs=0.03), "yes", "never calibrated")]
    assert row(sample("CDCl3", "CDCl3", 2.54)) == [("1", pytest.approx(-2.54, abs=0.03), "yes", "DSS scale")]

    locked = sample("CDCl3", "DMSO-d6", 5.24, SF=BASE)
    locked["experiments"]["2"] = {"nucleus": "1H", "solvent": "CDCl3", "SF": 400.0, "BF1": 400.0, "program": "zg30", "signal": {"range": [6.1, 12.4]}}
    locked["experiments"]["3"] = {**locked["experiments"]["1"], "program": "dept135", "signal": {}}
    found = {r[0]: r for r in row(locked)}
    assert found["1"][1:] == (pytest.approx(-5.24, abs=0.03), "yes", "locked on another solvent")
    assert found["2"][1] == pytest.approx(-4.76, abs=0.1) and found["3"][1] == found["1"][1]


@pytest.mark.parametrize("label, reach, certain", [("CDCl3", [6.1, 12.4], "yes"), ("CDCl3", [0.9, 8.2], None), ("CDCl3", [], "no"), ("DMSO", [6.1, 12.4], "yes")])
def test_proton_scale_needs_its_own_evidence(label, reach, certain):
    facts = sample(label, "DMSO-d6", 5.24, SF=BASE)  # "DMSO": the label has been corrected, the scale has not
    facts["experiments"]["2"] = {"nucleus": "1H", "solvent": "CDCl3", "SF": 400.0, "BF1": 400.0, "program": "zg30", "signal": {"range": reach}}
    assert rules(facts)[0] == "wrong-lock"
    rows = {r["experiment"]: r for r in corrections(facts)}
    assert rows["1"]["reason"] == "locked on another solvent" and rows.get("2", {}).get("certain") == certain
    if certain:
        assert rows["2"]["add_ppm"] == pytest.approx(-4.76, abs=0.1)


def test_lock_on_the_other_line_of_methanol():
    facts = sample("MeOD", "CD3OD", -2.94, SF=None)
    facts["experiments"]["2"] = {"nucleus": "1H", "solvent": "MeOD", "BF1": 800.0, "program": "zg30", "signal": {"range": [-1.52, 6.4]}}
    assert rules(facts)[0] == "wrong-lock"
    assert [r["add_ppm"] for r in corrections(facts)] == [pytest.approx(2.94, abs=0.03), 1.54]


def test_measured_scales_replace_the_own_ones():
    facts = {"N1": {"experiments": {"1": {"nucleus": "1H", "solvent": "CDCl3"}}}}
    row = {"id": "N1", "experiment": "1", "nucleus": "1H", "add_ppm": "2.42", "certain": "yes", "evidence": "CDCl3 at 4.84", "solvent": "CDCl3"}
    own = [{**row, "add_ppm": 1.0}, {**row, "id": "N0"}]
    found = with_measured(own, [row, {**row, "experiment": "9"}, {**row, "nucleus": "13C"}], facts)
    assert [(r["id"], r["add_ppm"]) for r in found] == [("N0", "2.42"), ("N1", "2.42")]
    assert found[1]["reason"] == "measured by hand" and found[1]["stored_solvent"] == "CDCl3"


def test_mirrored_signal():
    raw, acqus = carbon("CDCl3")
    finished = magnitude(read_fid(raw, acqus)[1], WIDTH, 1.0)
    assert not is_mirrored(raw, acqus, finished)
    assert is_mirrored(raw, acqus, finished[::-1])
    turned = signal_facts(raw, acqus, BASE, mirrored=True)
    assert turned["mirrored"] and turned["solvents"].get("CDCl3", (0, 0))[1] < 10  # 77 ppm lies at 123 now


def test_dept_follows_the_carbon_spectrum_beside_it():
    facts = sample("MeOD", "CD3OD", -1.40, SF=None)
    main = facts["experiments"]["1"]
    facts["experiments"]["2"] = {**main, "program": "deptsp135", "signal": {"solvents": {"CD3OD": [47.8, 20.0]}}}
    facts["experiments"]["3"] = {**main, "program": "deptsp135", "signal": {}, "SF": BASE * (1 + 1e-6)}
    main["SF"] = BASE
    facts["experiments"]["2"] |= {"BF1": BASE * (1 + 2.7e-6), "SF": BASE}
    assert {r["experiment"]: r["add_ppm"] for r in corrections(facts)} == {"1": pytest.approx(1.40, abs=0.03), "2": pytest.approx(1.40, abs=0.03)}


def test_one_zero_set_by_hand_counts_whatever_the_label_says():
    facts = sample("CDCl3", "CDCl3", -1.15, SF=BASE * (1 + 1e-6))
    facts["experiments"]["2"] = {**facts["experiments"]["1"], "program": "dept135", "signal": {}, "solvent": "D2O", "BF1": BASE * (1 + 2.7e-6)}
    assert [r["experiment"] for r in corrections(facts)] == ["1", "2"]
    facts["experiments"]["1"]["SF"] = facts["experiments"]["2"]["SF"] = facts["experiments"]["2"]["BF1"] = BASE
    assert [r["experiment"] for r in corrections(facts)] == ["1"]


def test_source_alone_does_not_make_a_correction_certain():
    facts = {"id": "N1", "experiments": {"1": {"nucleus": "13C", "program": "zgpg30", "solvent": "D2O", "BF1": BASE, "SF": BASE}}}
    assert [(r["add_ppm"], r["certain"]) for r in corrections(facts, "1H DSS, 13C DSS")] == [(-2.66, "no")]


@pytest.mark.parametrize("finished", [False, True])
def test_jeol_file(finished):
    points, frequency, width, offset = 16384, 100.5e6, 31565.0, 100.0
    s = SOLVENTS["CDCl3"]
    half = len(s.lines) // 2
    lines = [((s.carbon - offset) * frequency * 1e-6 + (n - half) * s.coupling, h * 60) for n, h in enumerate(s.lines)]
    time = np.arange(points) / width
    z = sum(h * np.exp(2j * np.pi * hz * time - time * 6) for hz, h in lines) + RANDOM.normal(0, 5, points)
    first, last, unit = 0.0, float(time[-1]), 28
    if finished:
        z = np.fft.fftshift(np.fft.fft(z))[::-1]
        reach = width / 2 / frequency * 1e6
        first, last, unit = offset + reach, offset - reach, 26
    else:
        z = z.conj()
    texts = {"x_domain": "13C", "solvent": "CDCl3", "experiment": "carbon.jxp"}
    record = [struct.pack("<16x16si28s", v.encode().ljust(16), 0, k.upper().encode().ljust(28)) for k, v in texts.items()]
    record += [struct.pack("<16xd8xi28s", v, 2, k.upper().encode().ljust(28)) for k, v in {"x_freq": frequency, "x_sweep": width, "x_offset": offset}.items()]
    block = struct.pack("<4I", 64, 0, len(record) - 1, len(record)) + b"".join(record)
    data = np.concatenate([z.real, z.imag]).astype("<f8").tobytes()
    head = bytearray(1360)
    head[:8], head[8], head[12], head[24], head[33] = b"JEOL.NMR", 1, 1, 3, unit
    struct.pack_into(">I", head, 176, points)
    struct.pack_into(">I", head, 240, points - 1)
    struct.pack_into(">d", head, 272, first)
    struct.pack_into(">d", head, 336, last)
    struct.pack_into(">2I", head, 1212, 1360, len(block))
    struct.pack_into(">IQ", head, 1284, 1360 + len(block), len(data))
    facts = jeol_facts(bytes(head) + block + data)
    assert facts["nucleus"] == "13C" and facts["solvent"] == "CDCl3"
    assert facts["signal"]["solvents"]["CDCl3"][0] == pytest.approx(77.16, abs=0.05)
