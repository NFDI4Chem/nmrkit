import pytest

from app.routers.predict import (
    NmrdbPredictRequest,
    NmrshiftPredictRequest,
    restore_molfile_header,
)

# The structure editor writes an empty name line; the header is positional.
MOLFILE = (
    "\n"
    "OCL MolfileCreator  2D\n"
    "\n"
    "  2  1  0  0  0  0  0  0  0  0999 V2000\n"
    "    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0\n"
    "    1.5000    0.0000    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0\n"
    "  1  2  1  0  0  0  0\n"
    "M  END"
)


def test_complete_header_is_left_alone():
    assert restore_molfile_header(MOLFILE) == MOLFILE


def test_trimmed_name_line_is_restored():
    assert restore_molfile_header(MOLFILE.strip()) == MOLFILE


def test_missing_name_and_program_lines_are_restored():
    trimmed = MOLFILE[MOLFILE.index("  2  1"):]
    restored = restore_molfile_header(trimmed)

    assert restored.split("\n")[3].endswith("V2000")
    assert restored.endswith("M  END")


def test_v3000_counts_line_is_recognised():
    v3000 = "\nMrv\n\n  0  0  0     0  0            999 V3000\nM  END"

    assert restore_molfile_header(v3000.strip()) == v3000


def test_text_without_a_counts_line_is_left_alone():
    assert restore_molfile_header("CCO") == "CCO"


@pytest.mark.parametrize(
    "model, engine",
    [(NmrdbPredictRequest, "nmrdb.org"), (NmrshiftPredictRequest, "nmrshift")],
)
def test_requests_restore_a_trimmed_structure(model, engine):
    request = model(engine=engine, structure=MOLFILE.strip(), spectra=["proton"])

    assert request.structure == MOLFILE
