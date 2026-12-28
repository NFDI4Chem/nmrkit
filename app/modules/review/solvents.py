"""What each solvent looks like, and where it lies on scales that were never calibrated."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Solvent:
    carbon: float  # ppm on the TMS scale, Fulmer et al., Organometallics 2010, 29, 2176
    coupling: float  # Hz between the lines, from deuterium
    lines: tuple[int, ...]  # heights; of a septet only the five inner lines, the outer ones drown in noise
    lock: float  # 1H ppm of the residual signal, about the shift of the deuterium lock
    default: float  # ppm by which the 13C signal is off when TopSpin's scale is not calibrated (seen in this dataset)


TRIPLET, QUINTET, SEPTET = (1, 1, 1), (1, 2, 3, 2, 1), (3, 6, 7, 6, 3)
SOLVENTS = {
    "CDCl3": Solvent(77.16, 32.0, TRIPLET, 7.26, -0.12),
    "DMSO-d6": Solvent(39.52, 21.0, SEPTET, 2.50, 0.46),
    "CD3OD": Solvent(49.00, 21.4, SEPTET, 3.31, -1.40),
    "acetone-d6": Solvent(29.84, 19.4, SEPTET, 2.05, -0.89),
    "C6D6": Solvent(128.06, 24.3, TRIPLET, 7.16, -0.36),
    "CD2Cl2": Solvent(53.84, 27.2, QUINTET, 5.32, -0.41),
    "CD3CN": Solvent(1.32, 20.7, SEPTET, 1.94, -1.00),
    "THF-d8": Solvent(67.21, 22.2, QUINTET, 1.73, -0.78),
    "pyridine-d5": Solvent(123.44, 25.0, TRIPLET, 8.70, -0.15),
    "ethanol-d6": Solvent(17.30, 19.2, SEPTET, 1.10, -0.05),
    "toluene-d8": Solvent(20.43, 19.2, SEPTET, 2.09, 0.0),
}
WATER_LOCK = 4.75
OD_LINE = "the OD line of CD3OD"  # the spectrometer took it for CD3, so both nuclei lie 1.54 ppm too low
NAMES = [("CDCl3", r"cdcl3|chloroform"), ("DMSO-d6", r"dmso|dimethylsul"), ("CD3OD", r"cd3od|meod|methanol"),
         ("acetone-d6", r"aceton(?!it)"), ("C6D6", r"c6d6|benzene"), ("CD2Cl2", r"cd2cl2|dichloromethan|methylenechl"),
         ("CD3CN", r"cd3cn|acetonit"), ("THF-d8", r"thf|tetrahydrofuran"), ("pyridine-d5", r"pyr|c5d5n"),
         ("ethanol-d6", r"etod|ethanol"), ("toluene-d8", r"^tol"), ("D2O", r"d2o|deuteriumoxide|^water")]


def standard_name(label: str | None) -> str:
    """One name per solvent: MeOD and CD3OD are the same. Empty if the solvent is not known."""
    plain = re.sub(r"[\s_\-]", "", (label or "").lower())
    return next((name for name, pattern in NAMES if re.search(pattern, plain)), "")


def lock_shift(name: str) -> float | None:
    if name == OD_LINE:
        return SOLVENTS["CD3OD"].lock - 1.54
    return WATER_LOCK if name == "D2O" else SOLVENTS[name].lock if name in SOLVENTS else None
