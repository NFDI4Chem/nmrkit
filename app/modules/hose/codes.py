"""HOSE codes for all carbon atoms of a structure, 2D and 3D.

2D: the constitution only, from the CDK, as POST /chem/hosecode gives them.
3D: with double bond geometry and stereocentres, from nmrshiftdb2's generator (Kuhn and Johnson, ACS Omega 2019,
doi 10.1021/acsomega.9b00488), which Sherlock uses too. It works on the drawn structure, not on conformers.

Codes are made for six spheres and cut for fewer, as nmrshiftdb2 does. Mirror images have the same shifts
in the usual solvents but different 3D codes, so of the two codes the alphabetically first one is used.
"""

from __future__ import annotations

import multiprocessing
import os
import re
from collections.abc import Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor

from rdkit import Chem, RDLogger
from rdkit.Chem import rdDepictor

from app.modules.quickcheck.predictor import programs

RDLogger.DisableLog("rdApp.*")
SPHERES = 6
KINDS = ("3D", "2D")
MAX_ATOMS = 300  # heavy atoms; the generator gets very slow beyond
CHUNK = 20
DELIMITER = re.compile(r"[(/)]")
OPPOSITE = {Chem.ChiralType.CHI_TETRAHEDRAL_CW: Chem.ChiralType.CHI_TETRAHEDRAL_CCW,
            Chem.ChiralType.CHI_TETRAHEDRAL_CCW: Chem.ChiralType.CHI_TETRAHEDRAL_CW}

_java: dict = {}


def cut(code: str, spheres: int) -> str:
    """The code for fewer spheres. Spheres are written one after the other, so the rest is just left out."""
    centre, _, rest = code.partition(";")
    return centre + ";" + "/".join((DELIMITER.split(rest) + [""] * SPHERES)[:spheres])


def hybridisation(code: str) -> str:
    """sp3, sp2, aromatic or sp, of the carbon that the code is for.

    Every code shows it, however few its spheres are: it starts with the number of neighbours, and the first sphere
    marks aromatic bonds. So all shifts of a code belong to carbons of the same hybridisation.
    """
    centre, _, rest = code.partition(";")
    neighbours = int(centre.split("-")[1].rstrip("+"))
    if neighbours == 3 and "*" in DELIMITER.split(rest)[0]:
        return "aromatic"
    return {4: "sp3", 3: "sp2"}.get(neighbours, "sp")


def mirror(mol: Chem.Mol) -> Chem.Mol | None:
    """The mirror image, or None if there are no stereocentres."""
    new = Chem.Mol(mol)
    centres = [a for a in new.GetAtoms() if a.GetChiralTag() in OPPOSITE]
    for atom in centres:
        atom.SetChiralTag(OPPOSITE[atom.GetChiralTag()])
    return new if centres else None


def _start(files: list[str]) -> None:
    import jpype

    # the generator ranks the atoms of some molecules inconsistently, which the newer sorting of Java refuses
    jpype.startJVM("-Xmx1500m", "-XX:+UseSerialGC", "-Djava.util.Arrays.useLegacyMergeSort=true", "-Djava.awt.headless=true", classpath=files)
    jpype.java.lang.System.setErr(jpype.java.io.PrintStream(jpype.java.io.OutputStream.nullOutputStream()))
    cdk = "org.openscience.cdk."
    _java.update(
        reader=jpype.JClass(cdk + "io.MDLV2000Reader"), text=jpype.JClass("java.io.StringReader"),
        container=jpype.JClass(cdk + "AtomContainer"), hydrogens=jpype.JClass("org.openscience.nmrshiftdb.util.AtomUtils"),
        aromaticity=jpype.JClass(cdk + "aromaticity.CDKHueckelAromaticityDetector"),
        stereo=jpype.JClass("org.openscience.nmrshiftdb.util.ExtendedHOSECodeGenerator")(),
        smiles=jpype.JClass(cdk + "smiles.SmilesParser")(jpype.JClass(cdk + "silent.SilentChemObjectBuilder").getInstance()),
        flat=jpype.JClass(cdk + "tools.HOSECodeGenerator")())


def _with_stereo(mol: Chem.Mol, atoms: list[int]) -> list[str]:
    drawn = Chem.Mol(mol)
    rdDepictor.Compute2DCoords(drawn)
    container = _java["reader"](_java["text"](Chem.MolToMolBlock(drawn))).read(_java["container"]())
    _java["hydrogens"].addAndPlaceHydrogens(container)
    _java["aromaticity"].detectAromaticity(container)
    return [cut(str(_java["stereo"].getHOSECode(container, container.getAtom(n), SPHERES, True)), SPHERES) for n in atoms]


def flat_codes(smiles: str, atoms: list[int]) -> dict[int, str]:
    """The 2D codes alone."""
    container = _java["smiles"].parseSmiles(smiles)
    return {n: cut(str(_java["flat"].getHOSECode(container, container.getAtom(n), SPHERES, True)), SPHERES) for n in atoms}


def _codes(smiles: str) -> dict[int, tuple[str, str]]:
    mol = Chem.MolFromSmiles(smiles)
    atoms = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 6]
    stereo = _with_stereo(mol, atoms)
    if other := mirror(mol):
        stereo = [min(pair) for pair in zip(stereo, _with_stereo(other, atoms))]
    flat = flat_codes(smiles, atoms)
    return {n: (code, flat[n]) for n, code in zip(atoms, stereo)}


def _many(batch: list[tuple[str, str]]) -> list[tuple[str, dict]]:
    found = []
    for key, smiles in batch:
        try:
            found.append((key, _codes(smiles)))
        except Exception as e:  # Java exceptions cannot travel between processes
            found.append((key, {"error": f"{type(e).__name__}: {str(e)[:100]}"}))
    return found


def make_codes(structures: Iterable[tuple[str, str]], jobs: int) -> Iterator[tuple[str, dict]]:
    """(key, SMILES) to (key, {atom: (3D code, 2D code)}). Atoms count from 0 in the order of the SMILES.

    A structure without codes gives {"error": reason}.
    """
    structures = list(structures)
    batches = [structures[n:n + CHUNK] for n in range(0, len(structures), CHUNK)]
    files = [os.fspath(p) for p in programs("13C")]
    with ProcessPoolExecutor(max(1, jobs), mp_context=multiprocessing.get_context("spawn"),
                             initializer=_start, initargs=(files,)) as pool:
        for found in pool.map(_many, batches):
            yield from found
