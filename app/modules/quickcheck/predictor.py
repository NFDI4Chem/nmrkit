"""Predict shifts with the stand-alone predictor of nmrshiftdb2, on this computer.

nmrshiftdb2 publishes one program for 13C and one for 1H, each with the HOSE codes of its database.
Both use the same Java class and file names, so each runs in a process of its own.
"""

from __future__ import annotations

import hashlib
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

SOURCE = "https://sourceforge.net/projects/nmrshiftdb2/files/data/{}/download"
PROGRAMS = {"13C": "predictorc.jar", "1H": "predictorh.jar"}
CDK = "https://github.com/cdk/cdk/releases/download/cdk-2.8/cdk-2.8.jar"
ATOMIC_NUMBER = {"13C": 6, "1H": 1}
ANY_SOLVENT = "Unreported"

_tool = None
_nucleus = ""


def programs(nucleus: str) -> list[Path]:
    """The files that are needed, downloaded once."""
    import pystow

    name = PROGRAMS[nucleus]
    return [pystow.ensure("nmrshiftdb2", url=SOURCE.format(name), name=name), pystow.ensure("CDK", url=CDK)]


def version(nucleus: str) -> str:
    """nmrshiftdb2 replaces the files now and then without a version number."""
    return f"{PROGRAMS[nucleus]} sha256:{hashlib.sha256(programs(nucleus)[0].read_bytes()).hexdigest()[:12]}"


def _start(nucleus: str, files: list[str]) -> None:
    global _tool, _nucleus
    import jpype

    jpype.startJVM("-Xmx3g", "-Djava.awt.headless=true", classpath=files)
    _tool = jpype.JClass("org.openscience.nmrshiftdb.PredictionTool")()
    _nucleus = nucleus


def _predict(molblock: str) -> dict[int, dict]:
    from jpype import JClass, JException

    reader = JClass("org.openscience.cdk.io.MDLV2000Reader")(JClass("java.io.StringReader")(molblock))
    mol = reader.read(JClass("org.openscience.cdk.AtomContainer")())
    JClass("org.openscience.nmrshiftdb.util.AtomUtils").addAndPlaceHydrogens(mol)
    JClass("org.openscience.cdk.aromaticity.CDKHueckelAromaticityDetector").detectAromaticity(mol)
    found = {}
    for n in range(mol.getAtomCount()):
        atom = mol.getAtom(n)
        if atom.getAtomicNumber() != ATOMIC_NUMBER[_nucleus]:
            continue
        try:
            low, mean, high, _, spheres = list(_tool.predict(mol, atom, True, ANY_SOLVENT))[:5]
        except (JException, TypeError):
            continue
        if mean >= -50 and spheres >= 1:
            found[n] = {"shift": round(float(mean), 2), "low": round(float(low), 2), "high": round(float(high), 2),
                        "spheres": int(spheres)}
    return found


def _predict_safely(molblock: str) -> dict[int, dict]:
    try:
        return _predict(molblock)
    except Exception as e:  # Java exceptions cannot travel between processes
        print(f"no prediction: {type(e).__name__}: {str(e)[:100]}", flush=True)
        return {}


class Predictor:
    """Predicts for one nucleus: atom number in the molfile, from 0, to its shift."""

    def __init__(self, nucleus: str, jobs: int = 1):
        files = [os.fspath(p) for p in programs(nucleus)]
        self.version = version(nucleus)
        self._pool = ProcessPoolExecutor(jobs, mp_context=multiprocessing.get_context("spawn"),
                                         initializer=_start, initargs=(nucleus, files))

    def __call__(self, molblock: str) -> dict[int, dict]:
        return self._pool.submit(_predict_safely, molblock).result()

    def close(self) -> None:
        self._pool.shutdown()
