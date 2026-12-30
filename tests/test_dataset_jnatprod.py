"""Sorting the files of J. Nat. Prod. papers into samples."""

from app.modules.dataset.sources.jnatprod import group_natural


def keys(paths, zips=None):
    return {place.key: sorted(files) for place, files in group_natural(paths, (zips or {}).get if zips else lambda p: "si.zip").items()}


def test_figure_numbers_are_not_compounds():
    spectra = [f"Compound {n} (denigrin G)/{x} (S{n * 5 + i})/fid" for n in (1, 2) for i, x in enumerate(("1H NMR", "13C NMR", "HSQC"))]
    assert sorted(map(len, keys(spectra).values())) == [3, 3]
    spectra = [f"NMR data/Botryolide {x}/Figure S{n}. {e} spectrum of botryolide {x}/fid" for x in "FG" for n, e in ((3, "COSY NMR"), (4, "1H NMR"))]
    assert sorted(map(len, keys(spectra).values())) == [2, 2]


def test_rare_experiments_do_not_split_a_sample():
    assert len(keys([f"NMR JNP/Compound 2/Compound 2_{x}.jdf" for x in ("DQF_COSY", "PROTON", "gHSQCAD", "gnoe_2.14")])) == 1


def test_one_zip_for_each_compound():
    zips = {f"{x}/{n}/fid": f"si_00{n // 10}.zip" for n in (11, 12, 21, 22) for x in ("1H", "COSY")}
    found = keys(list(zips), zips)
    assert sorted(found) == ["si_001", "si_002"] and all(len(f) == 4 for f in found.values())


def test_papers_with_other_numbers_in_their_folders():
    paths = ["1_paenidepsin_A/13C/2_not_used/2/fid", "1_paenidepsin_A/1H/109_used_for_COSY/109/fid", "np5c01579_si_002/1_paenidepsin_A/1H/3/fid"]
    found = group_natural(paths, lambda path: "np5c01579_si_002.zip")
    assert [(p.key, p.label, len(files)) for p, files in found.items()] == [("1", "1", 3)]
    # the same folders in another paper are sorted by the usual rules
    assert len(group_natural(paths[:2], lambda path: "np0x00000_si_002.zip")) == 2
