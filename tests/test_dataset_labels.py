"""Matching the compound numbers of a paper to structures."""

import pytest

pytest.importorskip("rdkit")

from rdkit import Chem  # noqa: E402

from app.modules.dataset import labels  # noqa: E402
from app.modules.dataset.labels import Label, match_paper, read_label  # noqa: E402

ETHYL = "ethyl 2-nitro-4,5-diphenyl-1H-pyrrole-3-carboxylate"
SMILES = {ETHYL: "CCOC(=O)c1c(-c2ccccc2)c(-c2ccccc2)[nH]c1[N+](=O)[O-]",
          "methyl 3-phenylpropanoate": "COC(=O)CCc1ccccc1", "3-phenylpropanoic acid": "OC(=O)CCc1ccccc1"}


def structure(smiles):
    return labels.facts(Chem.MolFromSmiles(smiles))


@pytest.fixture
def paper(tmp_path, monkeypatch):
    """Matches labels against a text and structure files, without OPSIN, PDF files and PubChem."""
    monkeypatch.setattr(labels, "read_names", lambda names: {n: structure(SMILES[n]) for n in names if n in SMILES})

    def run(text, wanted, files=None, known=None, **more):
        monkeypatch.setattr(labels, "pdf_text", lambda path: labels.plain(text))
        paths = []
        for name, content in (files or {}).items():
            path = tmp_path / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content if content.startswith("<") else Chem.MolToMolBlock(Chem.MolFromSmiles(content)))
            paths.append(path)
        look_up = (lambda name: [structure(s) for s in (known or {}).get(name, [])])
        return match_paper("10.1/x", [tmp_path / "si.pdf"], paths, wanted, look_up, **more)

    return run


@pytest.mark.parametrize("text, label", [
    ("3aa", Label("3aa")), ("01", Label("1")), ("3aa-13C", Label("3aa")), ("11_13C", Label("11")), ("H,C-NMR-10", Label("10")),
    ("Compound 4 (denigrin G)", Label("4", "", "denigrin G")), ("NMR FID for compound 1", Label("1")),
    ("Violaceotide B (1)", Label("1", "", "Violaceotide B")), ("methyl ester (5）", Label("5", "", "methyl ester")),
    ("kagimminol_A_1", Label("1", "", "kagimminol A")), ("Compound3_LinadiacinA", Label("3", "", "Linadiacin A")),
    ("Compound rac-1", Label("1", "rac-")), ("compound (±)-1", Label("1", "(±)-")), ("Raw data of graphiumin K", Label(name="graphiumin K")),
    ("(-)(7R,8R)-amovillosumin A 1a", Label("1a", "", "(-)(7R,8R)-amovillosumin A")),
    ("8-isopentyl-methoxychroman-2-one", Label(name="8-isopentyl-methoxychroman-2-one")), ("1-d-a", Label(code="1-d-a")),
    ("FID for publication 10-Trichodimerol (7)", Label("7", "", "Trichodimerol")),
    ("HA-6h_ (3)", Label(code="HA-6h_ (3)")),  # the third copy of a file
    ("NMR Data", Label()), ("1H", Label()), ("PROTON_01.fid", Label()), ("5a and 5b", Label(code="5a and 5b")),
])
def test_what_a_folder_name_says(text, label):
    assert read_label(text) == label


def test_ester_of_a_compound_is_not_the_compound():
    assert not read_label("compound (R)-MTPA ester of (S)-4").number


def test_structure_file_with_the_same_number(paper):
    found = paper("", ["1", "2", "3"], {"a/Compound 1/1.mol": "CCCCCO", "a/Compound 2/structure.mol": "CCCCCN"})
    assert found["1"].smiles == "CCCCCO" and "1.mol" in found["1"].evidence
    assert found["2"].smiles == "CCCCCN"
    assert "3" not in found


def test_different_structures_for_one_number_are_no_match(paper):
    found = paper("", ["1"], {"1/1.mol": "CCCCCO", "1/compound 1.mol": "CCCCCN"})
    assert not found["1"].inchikey and "2 different structures" in found["1"].review


def test_drawing_of_several_compounds(paper):
    def fragment(n, x):
        bonds = "".join(f'<b id="{n}{i}9" B="{n}{i}" E="{n}{i + 1}"/>' for i in range(1, 6))
        atoms = "".join(f'<n id="{n}{i}" p="{x + 10 * i} {50 + 5 * (i % 2)}"' + (' Element="8" NumHydrogens="1"/>' if i == 6 and n == 2 else "/>")
                        for i in range(1, 7))
        return f'<fragment id="{n}" BoundingBox="{x} 40 {x + 70} 60">{atoms}{bonds}</fragment>'

    def text(words, x):
        return f'<t BoundingBox="{x} 65 {x + 40} 75"><s>{words}</s></t>'

    drawing = f"<CDXML><page>{fragment(1, 0)}{fragment(2, 200)}{text('hexane (1)', 10)}{text('2', 210)}</page></CDXML>"
    found = paper("", ["1", "2"], {"all compounds.cdxml": drawing})
    assert (found["1"].smiles, found["2"].smiles) == ("CCCCCC", "CCCCCO")


def test_name_over_two_lines_with_its_formula(paper):
    text = "General procedure.\nethyl 2-nitro-4,5-diphenyl-\n1H-pyrrole-3-carboxylate (5a). White solid.\nHRMS calcd for C19H17N2O4 [M + H]+ 337.1183"
    assert paper(text, ["5a"])["5a"].name == ETHYL
    assert paper(text, ["5a"])["5a"].formula == "C19H16N2O4"


def test_name_that_does_not_fit_the_formula(paper):
    text = "\nmethyl 3-phenylpropanoate (2). HRMS calcd for C12H9NO3 [M]+ 215.0582"
    found = paper(text, ["2"])["2"]
    assert not found.inchikey and "does not fit" in found.review


def test_starting_material_is_not_the_product(paper):
    text = "4b was synthesized from 3-phenylpropanoic acid (1b) in methanol.\n\n1b: C9H11O2"
    found = paper(text, ["4b", "1b"])
    assert not found.get("4b") or not found["4b"].inchikey
    assert found["1b"].name == "3-phenylpropanoic acid"


def test_trivial_name_is_looked_up(paper):
    known = {"cinnamol": ["OCC=Cc1ccccc1"], "twofold": ["CCCCCO", "CCCC(C)O"]}
    found = paper("HRMS C9H11O", ["cinnamol (1)", "twofold (2)", "unheard (3)"], known=known)
    assert found["cinnamol (1)"].formula == "C9H10O"
    assert not found["twofold (2)"].inchikey
    assert found["unheard (3)"].name == "unheard" and not found["unheard (3)"].inchikey


def test_name_from_the_folders_of_the_spectra(paper):
    found = paper("", ["4"], known={"cinnamol": ["OCC=Cc1ccccc1"]}, folders={"4": ["zip/Compound 4 (cinnamol)/1H/fid"]})
    assert found["4"].name == "cinnamol" and found["4"].inchikey


def test_ions_fit_their_compound():
    assert labels.fits("C19H16N2O4", ["C19H17N2O4"]) and labels.fits("C19H16N2O4", ["C19H16N2O4Na"])
    assert not labels.fits("C19H16N2O4", ["C19H18N2O4", "C20H16N2O4"])


def test_names_in_an_abstract():
    text = labels.plain("Denigrins D–G (1–4), pemuchiamides A and B (5 and 6), and pestanoid A (7), with four known compounds (8–11).")
    names = {number: labels.name_of(found, 1) for number, found in labels.numbered_names(text).items()}
    assert names == {"1": "Denigrin D", "2": "Denigrin E", "3": "Denigrin F", "4": "Denigrin G",
                     "5": "pemuchiamide A", "6": "pemuchiamide B", "7": "pestanoid A"}


def test_name_that_the_abstract_gives(paper):
    found = paper("", ["2"], known={"Cinnamol B": ["OCC=Cc1ccccc1"]}, abstract="Cinnamols A–C (1–3) were isolated.")
    assert found["2"].name.lower() == "cinnamol b"


FORMULA = "HRMS calcd for C19H17N2O4 [M + H]+ 337.1183"


@pytest.mark.parametrize("text", [
    f"{ETHYL}\n(5a):\nwas prepared as above. {FORMULA}",  # the number on a line of its own
    f"ethyl 2-nitro-4,5-diphenyl-\n\n1H-pyrrole-3-carboxylate (5a).\n{FORMULA}",  # an empty line within the name
    f"{ETHYL}7\n\n5a: 69.2 mg, 88 % yield, white solid. {FORMULA}",  # the name above, with the number of a reference
    f"{ETHYL} 5a: Prepared as above. {FORMULA}",
    f"ethyl 2-nitro-4,5-diphenyl-1H-pyrrole3-carboxylate (5a)\n{FORMULA}",  # a hyphen lost at the end of a line
])
def test_ways_to_print_a_name(paper, text):
    assert paper("General procedure.\n" + text, ["5a"])["5a"].formula == "C19H16N2O4"


def test_known_compound_without_a_formula(paper):
    other = "C19H17N2O4 is another compound.\n\n"
    assert paper(other + "3-phenylpropanoic acid (2). Prepared from 1.", ["2"])["2"].review == labels.NO_FORMULA
    assert not paper(other + "We used some more 3-phenylpropanoic acid (2) for this.", ["2"]).get("2", labels.Match("2")).inchikey
    # a caption in pieces: the start of the name is somewhere else
    assert not paper(other + "spectrum\n\n3-phenylpropanoic acid (2).", ["2"]).get("2", labels.Match("2")).inchikey


def test_one_structure_for_two_numbers_is_no_match(paper):
    found = paper("", ["3h", "3i", "3j"], {"3h.mol": "CCOc1ccccc1", "3i.mol": "CCOc1ccccc1", "3j.mol": "CCCOc1ccccc1"})
    assert not found["3h"].inchikey and not found["3i"].inchikey and "3h and 3i" in found["3h"].review
    assert found["3j"].inchikey


def test_structure_without_stereochemistry_is_not_that_of_an_isomer(paper):
    assert not paper("", ["ent-3"], {"3.mol": "C[C@H](O)c1ccccc1"})["ent-3"].inchikey
    assert not paper("", ["(S)-3"], {"3.mol": "CC(O)c1ccccc1"})["(S)-3"].inchikey
    assert paper("", ["(S)-3"], {"(S)-3.mol": "C[C@H](O)c1ccccc1"})["(S)-3"].inchikey


@pytest.mark.parametrize("folder, mixed", [("3b & 3c", True), ("3b_3c_competitive", True), ("3b, 3c/3b", False), ("3b_1H", False), ("3b", False)])
def test_spectra_of_a_mixture(paper, folder, mixed):
    found = paper("", ["3b"], {"3b.mol": "CCOc1ccccc1"}, folders={"3b": [f"{folder}/1"]})["3b"]
    assert bool(found.inchikey) != mixed


def test_compound_without_the_element_of_a_spectrum():
    from app.modules.dataset.match import suited

    match = {"name": "phenol", "smiles": "Oc1ccccc1", "inchi": "x", "inchikey": "y", "formula": "C6H6O", "evidence": "", "review": ""}
    assert suited(match, "1H;13C;1H-13C") == match
    assert not suited(match, "1H;19F")["inchikey"] and "19F" in suited(match, "1H;19F")["review"]
    assert suited({**match, "formula": "C6H5FO"}, "1H;19F")["inchikey"]


def test_number_of_a_paper_is_no_name_of_a_compound():
    from app.modules.dataset.compounds import without_labels

    row = {"source": "acs-joc", "original_name": "10m", "compound_name": "10m", "cas": "10-25-3"}
    assert (without_labels(row)["compound_name"], without_labels(row)["cas"]) == ("", "")
    assert without_labels({**row, "compound_name": "methyl benzoate"})["compound_name"] == "methyl benzoate"
    assert without_labels({**row, "source": "chemotion"})["cas"] == "10-25-3"


def mol_file(path, smiles):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(Chem.MolToMolBlock(Chem.MolFromSmiles(smiles)))
    return path


def test_atoms_without_bonds_are_a_damaged_file(tmp_path):
    assert labels.structures_in(mol_file(tmp_path / "2na.mol", "c1ccccc1.O" + "".join(f".[CH4:{n}]" for n in range(1, 18)))) == []


@pytest.mark.parametrize("stray", ["C", "[HH]"])
def test_one_stray_atom_in_a_drawing_is_left_out(tmp_path, stray):
    found = labels.structures_in(mol_file(tmp_path / "4k.mol", f"c1ccc2[nH]ccc2c1.{stray}"))
    assert [f["smiles"] for f in found] == ["c1ccc2[nH]ccc2c1"]


def test_salts_keep_their_acid(tmp_path):
    assert labels.structures_in(mol_file(tmp_path / "4.mol", "Cl.Nc1ccccc1Br"))[0]["smiles"] == "Cl.Nc1ccccc1Br"


def test_mol_percent_is_not_a_compound_number():
    table = "Ni(OAc)2 (5)\n\n1,10-Phenanthroline (5)\n\n22\n\nNi(OAc)2 (5)\n\nNeocuproine (5)\n\n70\n\nTMEDA (5)\n"
    assert labels.mentions(table, {"5"}) == {}
    assert len(labels.mentions(table + "Synthesis of 1,4-diphenylhex-5-en-1-ol (5). A solution", {"5"})["5"]) == 1
    assert labels.mentions("1,10-Phenanthroline (5). White solid. The product (5) was dried.", {"5"})["5"]


def test_uncertainties_of_a_crystal_structure_do_not_hide_a_name():
    text = "N1 7175(2) 1962(5)\nN2 7986(2)\nBr1 5135.3(2)\n1-Benzyl-5-(4-bromophenyl)-1H-tetrazole (2). White solid."
    assert labels.mentions(text, {"2"})["2"]


@pytest.mark.parametrize("text", [
    f"{ETHYL}, 3b\nYellow solid. HRMS calcd for C19H16N2O4 337.1183",
    f"{ETHYL}\nCompound 3b was isolated in 80% yield. HRMS calcd for C19H16N2O4 337.1183",
])
def test_numbers_after_a_comma_or_in_the_next_line(paper, text):
    assert paper(text, ["3b"])["3b"].inchikey
    assert not paper(text.replace("C19H16N2O4", "C12H11NO2"), ["3b"]).get("3b", Label()).__dict__.get("inchikey")


def test_mass_number_in_a_formula():
    assert labels.fits("C20H22O2", labels.formulas_in("calcd for C20H22O223Na 317.1512"))
    assert labels.fits("C20H22O", labels.formulas_in("calcd for C20H22ONa 301.1563"))
    assert labels.formulas_in("C20H23NaO") == ["C20H23NaO", "C20HNaO"]


def test_ester_written_with_a_hyphen():
    assert labels.with_hyphens("1-phenylethyl-2,2,2-triphenylacetate") == "1-phenylethyl 2,2,2-triphenylacetate"
    assert labels.with_hyphens("dimethyl 2-phenylmalonate") == "dimethyl 2-phenylmalonate"


def test_text_of_an_article_in_xml(tmp_path):
    path = tmp_path / "article.xml"
    path.write_text("<article><front><p>left out</p></front><body><sec><title>Ethyl <italic>N</italic>-phenyl\n carbamate (<bold>3b</bold>)</title>"
                    "<p>HRMS calcd for C<sub>9</sub>H<sub>11</sub>NO<sub>2</sub>.<fig><p>A figure.</p></fig> White solid.</p></sec></body>"
                    "<back><ref-list><ref><p>left out</p></ref></ref-list></back></article>")
    text = labels.pdf_text(path)
    assert [line for line in text.split("\n") if line] == ["Ethyl N-phenyl carbamate (3b)", "A figure.", "HRMS calcd for C9H11NO2. White solid."]


def test_a_starting_material_does_not_end_the_data_of_a_compound():
    text = "\fSynthesis of methyl 3-phenylpropanoate, 3ad\nPrepared from 3-phenylpropanoic acid (1a) (35 mg, 0.1 mmol). White solid. HRMS: calculated for C10H13O2 165.09\n"
    for wanted in ({"3ad"}, {"3ad", "1a"}):
        places = labels.mentions(text, wanted)["3ad"]
        assert any(("methyl 3-phenylpropanoate", True) in m.names and m.heading and m.formulas == ["C10H13O2"] for m in places)


def test_title_with_a_reference_and_section_number(paper):
    text = "Synthesis of methyl 3-phenylpropanoate 1d[5]\nA mixture was stirred.\n"
    assert paper(text, ["1d"])["1d"].formula == "C10H12O2"
    assert paper("Figure S3: 13C NMR (101 MHz, CDCl3) spectrum of methyl 3-phenylpropanoate, 3kk.\n", ["3kk"])["3kk"].formula == "C10H12O2"
    assert paper("Synthesis of methyl 3-phenylpropanoate, 3af 21\n", ["3af"])["3af"].formula == "C10H12O2"
    assert ("methyl 3-phenylpropanoate", True) in labels.name_starts("\n\n7.2.1.2 methyl 3-phenylpropanoate ")


def test_hydrogen_of_a_ring_is_not_a_nucleus():
    assert read_label("(4-(ethoxycarbonyl)-1H-pyrazol-5-olate)sodium (14)").name == "(4-(ethoxycarbonyl)-1H-pyrazol-5-olate)sodium"
    assert read_label("3-phenyl-1H-indole 1H NMR").name == "3-phenyl-1H-indole"
    assert read_label("menthol 1H-cosy").name == "menthol"


def test_number_with_a_run_code():
    assert read_label("33-(LER-088)") == Label(number="33")
    assert read_label("24-(LER-034 a)").number == "24"
    assert read_label("menthol (CDCl3)").number == ""


def test_number_and_colon_in_front_of_a_name(paper):
    assert paper("19: methyl 3-phenylpropanoate\nIt was made by procedure B.\n", ["19"])["19"].formula == "C10H12O2"
