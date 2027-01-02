"""Where samples come from. One module for each repository, with a class that yields its samples."""

from __future__ import annotations

import dataclasses
import importlib
from collections.abc import Iterator
from pathlib import Path

from app.modules.dataset.common import UsageError

SOURCES = {
    "acs-acscatal": "app.modules.dataset.sources.acs:AcsCatal",
    "acs-analchem": "app.modules.dataset.sources.acs:AnalChem",
    "acs-bioconjchem": "app.modules.dataset.sources.acs:BioconjChem",
    "acs-centsci": "app.modules.dataset.sources.acs:CentSci",
    "acs-infecdis": "app.modules.dataset.sources.acs:InfecDis",
    "acs-inorgchem": "app.modules.dataset.sources.acs:InorgChem",
    "acs-jacs": "app.modules.dataset.sources.acs:Jacs",
    "acs-jacsau": "app.modules.dataset.sources.acs:JacsAu",
    "acs-jafc": "app.modules.dataset.sources.acs:Jafc",
    "acs-jmedchem": "app.modules.dataset.sources.acs:JMedChem",
    "acs-jnatprod": "app.modules.dataset.sources.acs:JNatProd",
    "acs-joc": "app.modules.dataset.sources.acs:Joc",
    "acs-medchemlett": "app.modules.dataset.sources.acs:MedChemLett",
    "acs-omega": "app.modules.dataset.sources.acs:AcsOmega",
    "acs-oprd": "app.modules.dataset.sources.acs:Oprd",
    "acs-organomet": "app.modules.dataset.sources.acs:Organometallics",
    "acs-orginorgau": "app.modules.dataset.sources.acs:OrgInorgAu",
    "acs-orglett": "app.modules.dataset.sources.acs:OrgLett",
    "acs-suschemeng": "app.modules.dataset.sources.acs:SusChemEng",
    "angewandte": "app.modules.dataset.sources.angewandte:Angewandte",
    "bmrb": "app.modules.dataset.sources.bmrb:Bmrb",
    "chemotion": "app.modules.dataset.sources.chemotion:Chemotion",
    "imperial": "app.modules.dataset.sources.imperial:Imperial",
    "journals": "app.modules.dataset.sources.journals:Journals",
    "nmrxiv": "app.modules.dataset.sources.nmrxiv:NmrXiv",
    "npmrd": "app.modules.dataset.sources.npmrd:NpMrd",
    "zenodo": "app.modules.dataset.sources.zenodo:Zenodo",
}


@dataclasses.dataclass
class Sample:
    """One physical sample with all its spectra. Several values in one field are joined by '; '."""

    path: str  # stable address, unique within the source; decides whether the sample was imported before
    title: str = ""  # what the source calls it
    name: str = ""  # compound name
    cas: str = ""
    smiles: str = ""
    inchi: str = ""
    inchikey: str = ""
    formula: str = ""
    licence: str = ""  # exactly as the source states it
    credit: str = ""  # authors or citation
    doi: str = ""
    version: str = ""  # version or date of the record, to repeat the import
    clues: str = ""  # other words that reveal the compound, separated by ;
    review: str = ""  # doubts about the labels
    sharing: str = ""  # limits on passing on an anonymised copy
    hold: str = ""  # why no anonymised copy may be made
    solvent: str = ""  # as a name in rules.json, if the source states it; replaces another one in the files
    note: str = ""  # anything else to know, such as the shift reference
    kind: str = "measured"  # or predicted, simulated


class Source:
    """Base class. The object lives for the whole import, so it may keep connections and open archives."""

    name = ""
    part: tuple[int, int] | None = None  # (2, 4) for the second of four parts; for sources that can be split
    names_compounds = False  # whether samples() gives the structure, so that one without it is unclear
    since = ""  # a date: look only at what was added or changed from then on; for sources that state such dates
    versions: frozenset[str] = frozenset()  # of the samples imported before

    def __init__(self, cache: Path | None = None) -> None:
        self.cache = cache

    def samples(self, known: set[str]) -> Iterator[Sample]:
        """Every sample of the source. Those whose path is in `known` were imported before: they need only
        `path` and `version`, and may be skipped if even the version costs a request. fetch() may fill in the rest.
        """
        raise NotImplementedError

    def fetch(self, sample: Sample, folder: Path) -> list[str] | None:
        """Put the files as received into the empty folder; zip files stay zipped. Called from several threads.

        Raise Blocked(reason) if there is nothing usable. May return paths to leave out of the anonymised copy, 'a.zip: path' for something inside a zip.
        """
        raise NotImplementedError


def load_source(name: str, cache: Path | None = None) -> Source:
    if name not in SOURCES:
        raise UsageError(f"unknown source {name}; known are {', '.join(sorted(SOURCES))}")
    module, _, cls = SOURCES[name].partition(":")
    return getattr(importlib.import_module(module), cls)(cache)
