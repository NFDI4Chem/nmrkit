"""Structure search in the compound table (original/compounds.csv).

Everything is kept in memory and built from the table, so there is no database to keep in step
with it. A compound is identified by its full InChIKey, so stereoisomers are found separately.
"""
import re
from typing import Literal

from rdkit import Chem, RDLogger
from rdkit.Chem import DataStructs, rdFingerprintGenerator, rdSubstructLibrary

Mode = Literal["substructure", "similar", "exact", "any-stereo"]
SIMILAR = 0.4  # Tanimoto similarity of Morgan fingerprints from which compounds count as similar
ONLY_SMARTS = re.compile(r"\[#|[~!$&,;]")  # RDKit also reads [#8] as a SMILES, with another meaning
RDLogger.DisableLog("rdApp.*")  # structures that cannot be read are reported by the functions here


def structure(row: dict):
    """The molecule of a table row, or None.

    The SMILES keeps the hydrogens where a chemist draws them, but some sources give one with
    other stereochemistry than their InChI. The InChI decides then, as it does for the id.
    """
    mol = Chem.MolFromSmiles(row.get("smiles") or "")
    if mol and mol.GetNumAtoms() and Chem.MolToInchiKey(mol) == row["inchikey"]:
        return mol
    return Chem.MolFromInchi(row.get("inchi") or "") or None


class CompoundSearch:
    def __init__(self, rows: list[dict]):
        self.keys = {row["compound_id"]: row.get("inchikey") or "" for row in rows}
        self.ids = []
        self.fingerprints = []
        self.morgan = rdFingerprintGenerator.GetMorganGenerator(radius=2)
        self.library = rdSubstructLibrary.SubstructLibrary(
            rdSubstructLibrary.CachedTrustedSmilesMolHolder(), rdSubstructLibrary.PatternHolder())
        for row in rows:
            mol = structure(row)
            if mol:
                self.ids.append(row["compound_id"])
                self.fingerprints.append(self.morgan.GetFingerprint(mol))
                self.library.AddMol(mol)

    def find(self, query: str, mode: Mode) -> list[dict]:
        """Matching compounds, the most similar first. A query that cannot be read raises ValueError."""
        mol = Chem.MolFromSmiles(query)
        if mode == "substructure":
            pattern = Chem.MolFromSmarts(query) if not mol or ONLY_SMARTS.search(query) else mol
            if not pattern or not pattern.GetNumAtoms():
                raise ValueError("This is neither a SMILES nor a SMARTS")
            return [{"compound": self.ids[i]} for i in self.library.GetMatches(pattern, maxResults=len(self.ids) or 1)]
        if not mol or not mol.GetNumAtoms():
            raise ValueError("This SMILES cannot be read")
        if mode == "similar":
            scores = DataStructs.BulkTanimotoSimilarity(self.morgan.GetFingerprint(mol), self.fingerprints)
            found = [{"compound": i, "similarity": round(s, 2)} for i, s in zip(self.ids, scores) if s >= SIMILAR]
            return sorted(found, key=lambda f: -f["similarity"])
        key = Chem.MolToInchiKey(mol)
        if not key:
            raise ValueError("This structure has no InChI, so it cannot be compared exactly")
        wanted = key if mode == "exact" else key[:14]  # the first block leaves out the stereochemistry
        return [{"compound": i} for i, k in self.keys.items() if k.startswith(wanted)]
