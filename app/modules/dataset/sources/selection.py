"""What is taken from journals in which many raw spectra are not of small molecules in solution.

Read by eye, paper by paper: papers and folders with solids, polymers, proteins, mixtures and reactions that were
followed over time are left out here. sifolders.py sorts the rest into samples. A new paper may need a line in one
of the tables: look at papers where one named folder became several samples.
"""

from __future__ import annotations

import re
from collections.abc import Callable

from app.modules.dataset.sources.sifolders import OTHER_LABEL, Place, group, labels_in, roots_of

OTHER_PAPERS = {
    "10.1021/ac202123k": "body fluids",
    "10.1021/ac4033966": "mixtures of metabolites",
    "10.1021/acs.analchem.1c02549": "infrared spectra",
    "10.1021/acs.analchem.1c04565": "isotope ratios of a few standards, measured over and over",
    "10.1021/acs.analchem.2c03276": "neat liquids on a benchtop instrument, together with calculated spectra",
    "10.1021/acs.inorgchem.6b02694": "solids",
    "10.1021/acs.jafc.4c04368": "a protein",
    "10.1021/acscatal.5c05698": "mixtures of aluminium alkyls",
    "10.1021/acschembio.5c00957": "a large peptide",
    "10.1021/acsomega.0c01634": "extracts of aerosols",
    "10.1021/acsomega.2c02708": "dendrimers",
    "10.1021/acsomega.6c04605": "coal tar",
    "10.1021/acsomega.6c11902": "a reaction followed over time",
    "10.1021/jacs.4c04047": "a reaction followed over time",
    "10.1021/jacs.5c11317": "solids",
    "10.1021/jacs.5c18194": "an example for a pulse sequence with parahydrogen",
    "10.1021/jacs.6c11297": "a polymer",
    "10.1021/jacs.7b04930": "solids",
    "10.1021/jacs.7b07223": "solids",
    "10.1021/jacs.8b03883": "solids",
    "10.1021/jm500734a": "samples with a standard added",
}
# Folders with something else than one compound, in any paper
OTHER_FOLDERS = re.compile(
    r"kinetic|titration|monitoring|time[ _-]?course|switching|(?<![a-z])kie(?![a-z])|conversion determination|disproportionation|"
    r"spe(?:n)?t[ _]?media|crude nmr|nmr yield|stability stud|hours in the|days in the|isolated mixture|scoutfids|"
    r"(?<![a-z])(?:cp|dp)?[ _-]?mas(?![a-z])|"
    # reactions and series of single papers
    r"77Se with 4 and|Acetophenone\+HBpin| \+ diimine|L4-VT|/DOSY/|& 32min isomerization|H2 detection|acid degradation|/\dto\d(?=[/_. ])|\][a-z0-9]+_mix(?=[_/])|_crude(?=[_/])|(?<=\d[a-z]{2}[ _-])rxn|recorded after dissolution", re.I)
# Words for experiments that sifolders.py takes for names. That module must stay as it is, or its journals come in anew.
WORDS = ((re.compile(r"/Primary(?:_NMR_Data)?_files(?=/)", re.I), ""), (re.compile(r"[_ ]?CarbonNMR"), "_13C"),
         (re.compile(r"[_ ]?Proto?n?NMR"), "_1H"), (re.compile(r"[_ ]?Fluor(?:ine|o)NMR"), "_19F"), (re.compile(r"[_ ]?AllNMR"), "_NMR"),
         (re.compile(r"_C135(?=[./])"), "_13C"), (re.compile(r"(?<![a-z])(?:z|1D)(?=(?:TOCSY|NOESY)(?![a-z]))", re.I), ""))
# Papers whose folders have to be read in their own way. By the start of the zip's name: how a path begins; the group is the compound
COMPOUND = {
    "ac2c00599": r"Database/([^/]+)(?=/)",
    "ao2c07920": r"[^/]+/(\d+)C?(?=/)",
    "ao6c08064": r"[^/]*\((\d)\)-NMR Data",
    "ao4c05909": r"(amantamide \w)_1/",
    "ao6c04642": r"Echinodin \w \((\d)\)",
    "cs2c03228": r".*?/(1h\(D\))-",
    "cs3c01294": r".*?/GntC-(SI-\d+)-NMR-raw/",
    "cs5c06140": r"[^/]+/([A-Z]{3}-[IV]+-\d+[A-Z]?(?:-2)?)(?=[/_-])",
    "ic2c00651": r".*/(?:Mono Selenides|Spiroselenuranes)/[^/]* (\d)(?=/)",
    "ic801793p": r"[^/]+/1[34][CN]-(\w+)",
    "gg6c00104": r"[^/]+/([^/]+?)_NMR ?data(?=/)",
    "id6c00433": r".*?/((?:ADL|HAG)-[IVX]+-\d+[ _][A-Za-z0-9]+)",
    "ja0c03874": r"FID_(compound\d)(?=/)",
    "ja1c06654": r"[^/]+/([^/]+)(?=/)",
    "ja1c07187": r"[^/]+/([^/]+)(?=/)",
    "ja2c00877": r".*?/([^/]+?)-[HCF](?=/)",
    "ja3c01906": r"([^/]+?)(?: -\d+C)?(?=/)",
    "ja3c04837": r"(?:[^/]+/)*?\[(\d+)\]",
    "ja4c05288": r".*?/(\(rac\)-3af')(?=/)",
    "ja4c12510": r".*?/NMR/(\d[EZ])",
    "ja9b13786": r"(?:[^/]+/)*?\d+_(SymplocolideA)_",
    "oc5c01046": r".*?/Comp(S?\d+)-",
    "oc5c02343": r".*?/(\d+'?[a-z]?)/NMR/",
}
ONE_ZIP_EACH = ("jf6b01005", "om4008339")


def compound_of(path: str, zip_name: str) -> Place | None:
    pattern = next((p for start, p in COMPOUND.items() if zip_name.startswith(start)), "")
    if not pattern or not (m := re.match(pattern, path.removeprefix(zip_name.rsplit(".", 1)[0] + "/"))):
        return None
    text = m[1].strip()
    is_number = re.fullmatch(r"\d{1,3}(?:-?[A-Z])?", text) or labels_in(text) == [text] or OTHER_LABEL.match(text)
    return Place(text, text if is_number else "")


def group_selected(paths: list[str], zip_of: Callable[[str], str]) -> dict[Place, list[str]]:
    """The files of every sample with a small molecule. `zip_of` gives the name of the published zip that a path came in."""
    found: dict[Place, list[str]] = {}
    rest: dict[str, list[str]] = {}
    for path in paths:
        name = zip_of(path)
        if OTHER_FOLDERS.search(path):
            continue
        if place := compound_of(path, name):
            found.setdefault(place, []).append(path)
        elif name.startswith(ONE_ZIP_EACH):
            found.setdefault(Place(name.rsplit(".", 1)[0]), []).append(path)
        else:
            clean = path
            for word, instead in WORDS:
                clean = word.sub(instead, clean)
            rest.setdefault(clean, []).append(path)
    for place, files in group(list(rest)).items():
        same = next((p for p in found if p.key.lower() == place.key.lower()), place)
        found[same] = found.get(same, []) + [path for f in files for path in rest[f]]
    return {place: files for place, files in found.items() if roots_of(files)}
