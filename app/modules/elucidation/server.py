"""The elucidation tools as a connector (MCP server) for Claude, ChatGPT and other assistants.

    python -m app.modules.elucidation.server --table cumulative.sqlt --samples folder

It only answers this computer. Before it goes online it needs a proxy with limits, see docs/src/modules/elucidation.md.
"""

from __future__ import annotations

import argparse
import logging
import threading
from pathlib import Path
from typing import Annotated

from mcp.server import MCPServer
from mcp.types import ToolAnnotations
from pydantic import Field

from app.modules.elucidation import solver, spectra, upload

AT_ONCE = 2  # LSD runs and readings of spectra; the others wait
WAIT = 60  # seconds in the queue
SECONDS = 60  # for LSD; an assistant gives up after about 4 minutes
MOST_SMILES = 300  # characters

GUIDE = """How a structure is found with these tools

1. read_spectra gives the carbons with their type, the protons on them, and the HMBC and COSY correlations.
2. Settle the carbons. The count must equal the formula: a tall line can be two equivalent carbons, a small extra line can be an
   impurity. CH or CH3 is decided by the integrals (H) of proton_signals. H left over sit on O or N.
3. Settle the double bonds. sp2: usually 100 to 220 ppm. 190 to 220 ppm: aldehyde or ketone; 155 to 185: acid, ester, amide, or
   aromatic C-O. Each C=O makes one O hyb 2. The number of atoms with hyb 2 is even.
4. solve_structure, first with the strong HMBC peaks (height 10 or more). HMBC shows carbons two or three bonds from the proton.
   In aromatic rings and at double bonds four bonds occur, mostly as weak peaks.
5. No structure: some peak is longer than three bonds, or an atom is wrong. Leave out the weakest peaks, then try
   long_range_allowed 1 or 2. Too many structures: add weaker peaks, COSY pairs or groups that are certain.
   Equal phenyl or other certain aromatic rings belong in aromatic_rings.
6. The structures are ranked by predicted 13C shifts. A low misfit and no carbon in `off` speak for a structure. If the second one
   is less than about 3 behind in misfit, the shifts do not decide between them: compare the correlations.
7. Look at what the first structure leaves unexplained: correlations left out, carbons in `off`, splitting of the protons.

What it cannot say: stereochemistry, and whether the formula is right. A result is a proposal. Name the other candidates, and say how
sure it is."""


def build(folder: Path, predictor, seconds: int = SECONDS, address: str = "") -> MCPServer:
    samples = upload.Samples(folder)
    samples.keep_clean()
    server = MCPServer("nmr-elucidation", title="NMR structure elucidation", instructions="Reads NMR spectra, generates all structures that fit "
                       "the correlations, and ranks them by predicted 13C shifts. The tool `guide` explains the steps.", log_level="WARNING")
    places = threading.BoundedSemaphore(AT_ONCE)
    computes = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False)

    def tool(name: str, title: str):
        return server.tool(name=name, title=title, annotations=computes.model_copy(update={"title": title}), structured_output=False)

    def limited(work) -> dict:
        if not places.acquire(timeout=WAIT):
            return {"status": "busy", "next": "Other calculations are running. Try again in a minute."}
        try:
            return work()
        finally:
            places.release()

    @tool("guide", "How to find a structure")
    def guide() -> str:
        """The steps from spectra to a structure with these tools, and what the results can and cannot say."""
        return GUIDE + (f"\n\nSpectra are uploaded at {address}, which gives the code of the sample." if address else "")

    @tool("read_spectra", "Read the spectra of a sample")
    def read_spectra(
        sample: Annotated[str, Field(pattern=r"^[A-Za-z0-9]{4,40}$", description="code of the sample")],
        formula: Annotated[str, Field(max_length=60, description="molecular formula, such as C8H10O2")],
    ) -> dict:
        """Peak picking of the 1D and 2D spectra of a sample: carbons with their type, protons, HMBC and COSY correlations."""
        folder = samples.folder(sample)
        if not folder:
            return {"problem": f"There is no sample with this code. Uploads are deleted after {upload.DAYS} days." + (f" New ones: {address}" if address else "")}
        try:
            return limited(lambda: spectra.read(folder, formula))
        except ValueError as e:
            return {"problem": str(e)}
        except Exception:  # damaged files; the message could name folders of the server
            logging.getLogger(__name__).exception("cannot read %s", sample)
            return {"problem": "The spectra of this sample cannot be read. A file may be damaged or missing, such as fid or ser."}

    @tool("solve_structure", "Generate and rank structures")
    def solve_structure(problem: solver.Problem) -> dict:
        """All structures that fit the atoms and correlations (structure generator LSD), ranked by predicted 13C shifts. Mistakes in the input come back in words."""
        try:
            return limited(lambda: solver.solve(problem, predictor, seconds))
        except ValueError as e:
            return {"status": "not run", "problems": [str(e)]}

    @tool("check_structure", "Predict 13C shifts of a structure")
    def check_structure(
        smiles: Annotated[str, Field(max_length=MOST_SMILES)],
        peaks: Annotated[list[Annotated[float, Field(ge=-20, le=250)]], Field(max_length=100, description="measured 13C shifts to compare with; empty for the prediction alone")] = [],
    ) -> dict:
        """Predicted 13C shifts of a structure from a table of measured shifts, with their usual error, and compared with measured peaks if given."""
        return solver.check(smiles, peaks, predictor)

    upload.add_routes(server, samples)
    return server


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--table", type=Path, required=True, help="the file cumulative.sqlt that `hose cumulative` writes")
    parser.add_argument("--samples", type=Path, required=True, help="folder with one folder of Bruker experiments for each sample code")
    parser.add_argument("--port", type=int, default=8790)
    args = parser.parse_args()
    args.samples.mkdir(parents=True, exist_ok=True)
    build(args.samples, solver.TablePredictor(args.table), address=f"http://127.0.0.1:{args.port}/").run("streamable-http", host="127.0.0.1", port=args.port, stateless_http=True, json_response=True)


if __name__ == "__main__":
    main()
