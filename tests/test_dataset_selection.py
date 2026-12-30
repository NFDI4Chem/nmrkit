"""Which folders of the smaller ACS journals are taken, and which compound they belong to."""

import pytest

from app.modules.dataset.sources.selection import group_selected
from app.modules.dataset.sources.sifolders import roots_of


def samples(zip_name, *roots):
    paths = [r if r.endswith(".jdf") else f"{r}/fid" for r in roots]
    return {place.key: (place.label, len(roots_of(files))) for place, files in group_selected(paths, lambda _: zip_name).items()}


@pytest.mark.parametrize("folder", [
    "OA NMR/Std and KIE sample 13C FIDs PhCl/1", "KTcO4_99Tc_DP_MAS/2", "NMR/3Z switching in CD2Cl2/3", "FID/Time-Course (Figure 2)/1",
    "1. NMR yield/3aa/1", "Primary Data 1/Scheme 7A (crude NMR)/4", "NMR/2Z proton/scoutfids/PROTON_01.fid"])
def test_other_folders_are_left_out(folder):
    assert samples("ja0c00000_si_002.zip", "FID/3aa/1H", folder) == {"3aa": ("3aa", 1)}


def test_ordinary_names_are_kept():
    assert samples("ja0c00000_si_002.zip", "Masked amine/3a/1H", "Christmas/3b/1H", "mechanistic study/3c/1H").keys() == {"3a", "3b", "3c"}


def test_words_for_experiments_do_not_split_a_compound():
    assert samples("ja0c00000_si_002.zip", "NMR/3a/Primary_NMR_Data_files/13C", "NMR/3a/Primary_NMR_Data_files/1H",
                   "NMR/S34/S34_CarbonNMR/1", "NMR/S34/S34_ProtonNMR/1", "NMR/S34/S34_AllNMR/2") == {"3a": ("3a", 2), "S34": ("S34", 3)}


@pytest.mark.parametrize("zip_name, roots, expected", [
    ("ja3c04837_si_003.zip", ["NMR Files/[10] a carbamate/Primary_Files/13C", "NMR Files/[10] a carbamate/Primary_Files/1H"], {"10": ("10", 2)}),
    ("ao2c07920_si_002.zip", ["FID for Publication/18", "FID for Publication/18C", "FID for Publication/19"], {"18": ("18", 2), "19": ("19", 1)}),
    ("ja1c07187_si_002.zip", ["FID/13-S/13C", "FID/13-S/1H", "FID/11-U/1H"], {"13-S": ("13-S", 2), "11-U": ("11-U", 1)}),
    ("om4008339_si_004.zip", ["APT_001.fid", "PROTON_001.fid"], {"om4008339_si_004": ("", 2)}),
])
def test_papers_with_their_own_order(zip_name, roots, expected):
    assert samples(zip_name, *roots) == expected
