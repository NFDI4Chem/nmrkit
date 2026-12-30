"""Raw data of ACS journals: grouping by path, the Figshare source, and adding compounds after the import."""

import argparse
import hashlib
import io
import json
import zipfile

import pytest

from app.modules.dataset import importer, labels, match
from app.modules.dataset.common import RULES, load_rules
from app.modules.dataset.sources import acs
from app.modules.dataset.sources.sifolders import group, readable, roots_of
from app.modules.dataset.tables import read_table
from tests.test_dataset_import import ACQUS, FakeS3

DOI = "10.1021/acs.joc.0c00001"


def keys(*roots):
    """The sample of each experiment folder or single-file spectrum."""
    paths = [r if r.endswith((".jdf", ".jdx")) else f"{r}/fid" for r in roots]
    found = {}
    for place, files in group(paths).items():
        for root in roots_of(files):
            found[root] = place.key
    return [found[r] for r in roots]


@pytest.mark.parametrize("roots, expected", [
    (["FID/3aa/3aa-13C/2", "FID/3aa/3aa-1H/1", "FID/3ab/1H/1"], ["3aa", "3aa", "3ab"]),
    (["1H-NMR/2j_PROTON_01.fid", "13C-NMR/2j_CARBON_01.fid", "1H-NMR/2k_PROTON_01.fid"], ["2j", "2j", "2k"]),
    (["9/H/10", "9/C/11", "12/AKR-02-53_Proton-1-1.jdf"], ["9", "9", "12"]),
    (["FID-(4a-4y)/4f/C", "FID-(4a-4y)/4g/C"], ["4f", "4g"]),
    (["NMR/1H NMR N-Benzylformamide (6)", "NMR/13C NMR N-Benzylformamide (6)", "NMR/13C NMR Indole (7a)"], ["6", "6", "7a"]),
    (["Compound 12/1H", "Compound #s16/1H"], ["12", "s16"]),
    # 1h is a compound next to 1g, and a proton spectrum otherwise
    (["1g/1", "1h/1", "1i/1"], ["1g", "1h", "1i"]),
    (["1h/3a.jdf", "13c/3a.jdf", "1h/3b.jdf"], ["3a", "3a", "3b"]),
    # isomers and derivatives under one number
    (["3ak/cis-3ak 1H", "3ak/trans-3ak 1H"], ["3ak cis", "3ak trans"]),
    (["6a-Ts/1H", "6a-Ac/1H", "6a/1H"], ["6a ts", "6a ac", "6a"]),
    (["2a-D/1H", "2a/1H"], ["2a d", "2a"]),
    (["7b_diastereomer A/1H", "7b_diastereomer B/1H"], ["7b diastereomer a", "7b diastereomer b"]),
    (["3a_KB12/1H", "3a_KB12/13C", "3b_KB13/1H"], ["3a", "3a", "3b"]),
    (["3 A/1H", "3 B/1H", "3 C/1H"], ["3A", "3B", "3C"]),
    # names without a number
    (["1-methoxyadamantane/1H", "1-methoxyadamantane/13C", "Hancinone C/1H", "Hancinone B/1H"],
     ["1-methoxyadamantane", "1-methoxyadamantane", "Hancinone C", "Hancinone B"]),
])
def test_grouping(roots, expected):
    assert keys(*roots) == expected


def test_folders_that_disagree_never_get_a_structure():
    places = {p.key: p for p in group(["5ha/1H/fid", "5ha/6ka/1H/fid", "6a/1H/fid", "6a-Ts/1H/fid"])}
    assert places["5ha"].sure and places["6a"].sure
    assert not places["5ha with 6ka"].sure
    assert not places["6a ts"].sure


def test_files_beside_the_spectra_join_their_compound():
    (place, files), = group(["3a/1H/fid", "3a/3a.mol", "3b/3b.pdf", "__MACOSX/3a/1H/fid"]).items()
    assert (place.key, files) == ("3a", ["3a/1H/fid", "3a/3a.mol"])


def test_names_in_other_encodings():
    assert readable("核磁/1".encode().decode("cp437")) == "核磁/1"
    assert readable("核磁\\1".encode("gbk").decode("cp437")) == "核磁/1"


def make_zip(files):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        for name, data in files.items():
            z.writestr(name, data)
    return out.getvalue()


def spectrum(folder, signal):
    return {f"{folder}/acqus": ACQUS.format(pulprog="zg30", solvent="CDCl3"), f"{folder}/fid": signal}


class Web:
    """Figshare with one paper: two zips, one of them with a zip in it, and a PDF."""

    def __init__(self):
        inner = make_zip({**spectrum("1H", b"signal 1"), **spectrum("13C", b"signal 2")})
        self.files = {"a_si_002.zip": make_zip({"FID/3a.zip": inner, **spectrum("FID/3b/1H", b"signal 3"), "FID/3b/3b.mol": "x"}),
                      "a_si_003.zip": make_zip(spectrum("2D/3b/COSY", b"signal 4")), "a_si_001.pdf": b"%PDF"}
        self.asked = []

    def ask(self, url, headers=None, body=None):
        self.asked.append(url)
        if body:
            zips_only = "extension" in body["search_for"]
            found = [{"id": n, "doi": f"{DOI}.s00{n}", "resource_doi": DOI, "published_date": "2020-01-01", "modified_date": "2020-01-01"}
                     for n, name in enumerate(self.files) if name.endswith(".zip") or not zips_only]
            return io.BytesIO(json.dumps(found).encode())
        if "/articles/" in url:
            name = list(self.files)[int(url.rsplit("/", 1)[1])]
            data = self.files[name]
            return io.BytesIO(json.dumps({
                "id": 1, "version": 1, "doi": f"{DOI}.s001", "title": "A <i>paper</i>", "published_date": "2020-01-01",
                "authors": [{"full_name": "A. Author"}], "license": {"name": "CC BY-NC 4.0"},
                "files": [{"id": hash(name) % 10**6, "name": name, "size": len(data), "download_url": f"https://files/{name}",
                           "computed_md5": hashlib.md5(data).hexdigest()}]}).encode())
        data = self.files[url.rsplit("/", 1)[1]]
        if headers:
            first, last = headers["Range"].removeprefix("bytes=").split("-")
            data = data[int(first):int(last) + 1]
        return io.BytesIO(data)


class Here:
    """Runs a job at once instead of in another process."""

    def submit(self, job, *args):
        class Done:
            def result(_):
                return job(*args)
        return Done()


@pytest.fixture
def imported(tmp_path, monkeypatch):
    web, s3 = Web(), FakeS3()
    monkeypatch.setattr(acs, "ask", web.ask)

    def run():
        source = acs.Joc(tmp_path / "cache")
        source.readers = Here()
        a = argparse.Namespace(root=str(tmp_path / "work"), bucket="b", rules=RULES, limit=None, only=None, workers=2, merge_every=10)
        assert importer.run_import(a, load_rules(RULES), s3=s3, source=source) == 0
        return source

    return web, s3, run


def rows(s3):
    return {r["original_name"]: r for r in read_table(s3, "b", "original/index.csv")[0]}


def test_import_joins_the_files_of_a_paper(imported):
    web, s3, run = imported
    run()
    found = rows(s3)
    assert set(found) == {"3a", "3b"}
    assert found["3b"]["source_path"] == f"{DOI}#3b" and found["3b"]["review"] == "no structure found for compound 3b of the paper"
    assert found["3b"]["anonymised"] == "clean" and "A. Author; A paper, J. Org. Chem. 2020" in found["3b"]["credit"]
    stored = {k.rsplit("/", 1)[1] for k in s3.objects("b") if k.startswith(f"original/{found['3b']['id']}/files/")}
    assert stored == {"a_si_002.zip", "a_si_003.zip"}
    public = {r["id"]: r["experiments"] for r in read_table(s3, "b", "anonymised/index.csv")[0]}
    assert public == {found["3a"]["id"]: "2", found["3b"]["id"]: "2"}

    web.asked.clear()
    run()  # nothing new: the plan in the cache saves the download
    assert not [u for u in web.asked if u.startswith("https://files/")]
    assert rows(s3) == found


def test_match_fills_in_compounds(imported, monkeypatch):
    web, s3, run = imported
    source = run()
    before = rows(s3)
    asked = {}

    def match_paper(doi, pdfs, structures, wanted, folders=None, abstract=""):
        asked.update(doi=doi, pdfs=len(pdfs), structures=[str(p) for p in structures], labels=sorted(wanted), folders=folders)
        return {"3b": labels.Match("3b", "ethanol", "CCO", "InChI=1S/x", "KEY", "C2H6O", "name in the paper: ethanol"),
                "3a": labels.Match("3a", "something", review="PubChem has 2 structures called something")}

    monkeypatch.setattr(acs, "match_paper", match_paper)
    a = argparse.Namespace(source="acs-joc", papers=None, again=False, bucket="b", workers=1, merge_every=10, cache=None)
    assert match.run(a, None, s3=s3, source=source) == 0
    assert asked["structures"] == ["FID/3b/3b.mol"] and asked["labels"] == ["3a", "3b"] and asked["pdfs"] == 1
    after = rows(s3)
    assert (after["3b"]["compound_name"], after["3b"]["inchikey"], after["3b"]["review"]) == ("ethanol", "KEY", "")
    assert (after["3a"]["compound_name"], after["3a"]["inchikey"]) == ("something", "")
    assert after["3a"]["review"] == "no structure found for compound 3a of the paper; PubChem has 2 structures called something"
    assert {k: v for k, v in after["3b"].items() if v != before["3b"][k]}.keys() == {"compound_name", "smiles", "inchi", "inchikey", "formula", "review"}
    found_in = [r["found_in"] for r in read_table(s3, "b", "original/evidence.csv")[0] if r["value"] == "ethanol"]
    assert found_in == ["supporting information: name in the paper: ethanol"]

    a.again = True
    monkeypatch.setattr(acs, "match_paper", lambda *args, **more: {})
    assert match.run(a, None, s3=s3, source=source) == 0
    assert rows(s3) == before


def test_match_with_other_numbers_in_the_raw_data(imported, monkeypatch):
    web, s3, run = imported
    source = run()
    s3.put_object(Bucket="b", Key="original/_sources/acs-joc/numbers.json", Body=json.dumps({DOI: {"3a": "2z", "3b": ""}}).encode())
    asked = []

    def match_paper(doi, pdfs, structures, wanted, folders=None, abstract=""):
        asked.extend(wanted)
        return {"2z": labels.Match("2z", "ethanol", "CCO", "InChI=1S/x", "KEY", "C2H6O", "name in the paper: ethanol")}

    monkeypatch.setattr(acs, "match_paper", match_paper)
    a = argparse.Namespace(source="acs-joc", papers=None, again=True, bucket="b", workers=1, merge_every=10, cache=None)
    assert match.run(a, None, s3=s3, source=source) == 0
    after = rows(s3)
    assert asked == ["2z"]
    assert (after["3a"]["inchikey"], after["3a"]["review"]) == ("KEY", "number 2z in the paper, by its printed 13C shifts")
    assert after["3b"]["inchikey"] == "" and after["3b"]["review"].endswith("and this one is not known")


def test_match_with_articles(imported, monkeypatch, tmp_path):
    web, s3, run = imported
    source = run()
    before = rows(s3)
    folder = tmp_path / "articles"
    folder.mkdir()
    (folder / "any name.xml").write_text(f'<article><article-id pub-id-type="doi">{DOI}</article-id><body/></article>')
    (folder / "other.xml").write_text('<article><article-id pub-id-type="doi">10.1021/other</article-id><body/></article>')
    read = []

    def match_paper(doi, pdfs, structures, wanted, folders=None, abstract=""):
        read[:] = [p.name for p in pdfs][:1]
        return {"3b": labels.Match("3b", "ethanol", "CCO", "InChI=1S/x", "KEY", "C2H6O", "name in the paper: ethanol")}

    monkeypatch.setattr(acs, "match_paper", match_paper)
    a = argparse.Namespace(source="acs-joc", papers=None, again=False, bucket="b", workers=1, merge_every=10, cache=None,
                           articles=folder, dry_run=tmp_path / "found.csv", leave_out=None)
    assert match.run(a, None, s3=s3, source=source) == 0
    assert read == ["any name.xml"] and rows(s3) == before
    assert "KEY" in a.dry_run.read_text(encoding="utf-8")

    a.dry_run, a.leave_out = None, tmp_path / "ids.txt"
    a.leave_out.write_text(before["3b"]["id"])
    assert match.run(a, None, s3=s3, source=source) == 0
    assert rows(s3)["3b"]["inchikey"] == "" and rows(s3)["3b"]["review"].endswith("the structure found does not fit the spectra")
    a.leave_out = None
    assert match.run(a, None, s3=s3, source=source) == 0
    assert rows(s3)["3b"]["inchikey"] == "KEY"


def test_open_articles(tmp_path, monkeypatch):
    from app.modules.dataset import articles

    def ask(url):
        if url.startswith(articles.EUROPE_PMC):
            return io.BytesIO(json.dumps({"resultList": {"result": [{"doi": DOI.upper(), "pmcid": "PMC1"}, {"doi": "10.1021/closed"}]}}).encode())
        if "prefix=PMC1." in url:
            return io.BytesIO(b"<Key>PMC1.2/PMC1.2.xml</Key><Key>PMC1.10/PMC1.10.xml</Key><Key>PMC1.10/a.jpg</Key>")
        assert url.endswith("PMC1.10/PMC1.10.xml")
        return io.BytesIO(f'<article><article-id pub-id-type="doi">{DOI}</article-id><body/></article>'.encode())

    monkeypatch.setattr(acs, "ask", ask)
    there = articles.in_pubmed_central([DOI, "10.1021/closed"])
    assert there == {DOI: "PMC1"}
    # an empty <body/> stands for an article here; without any there is nothing to read
    assert articles.take(DOI, "PMC1", tmp_path)
    assert list(articles.articles_in(tmp_path, {DOI})) == [DOI]
