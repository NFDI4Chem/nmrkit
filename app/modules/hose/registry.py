"""Register the compounds of the dataset with lwreg, the registration that nmrkit's /registration uses.

The registry is one SQLite file, so it needs no database server and can be built again from the compound table.
lwreg's standardisation is limited to "sanitize": its usual one joins tautomers and some stereoisomers, which are
separate compounds here. Where lwreg still sees one structure in two compounds, the compound id keeps them apart. Some isomers have
the same SMILES and InChIKey, and only the column `stereo` tells how they differ.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from app.modules.dataset.common import UsageError
from app.modules.hose.structures import Numbered

SCHEMA = """create table compounds (compound_id text primary key, molregno integer unique, inchikey text, skeleton text,
    stereo text, name text, smiles text, review text)"""


def configuration(path: Path) -> dict:
    try:
        import lwreg.utils
    except ImportError as e:
        raise UsageError("this needs lwreg: pip install git+https://github.com/rinikerlab/lightweight-registration") from e
    return {**lwreg.utils.defaultConfig(), "dbname": str(path), "dbtype": "sqlite3", "standardization": "sanitize",
            "cacheConnection": True}


def register(path: Path, compounds: list[tuple[dict, Numbered]]) -> tuple[sqlite3.Connection, dict[str, int], list[str]]:
    """Write a new registry. Returns its connection, compound id to registry number, and the compounds refused."""
    from lwreg import utils

    config = configuration(path)
    path.unlink(missing_ok=True)
    utils._clear_cached_connection()  # a connection to a file that was replaced
    utils._initdb(config=config, confirm=True)  # initdb asks on the terminal
    db = utils.connect(config)
    db.execute("pragma synchronous = off")  # lwreg commits after every compound; the file can be built again
    numbers, refused = {}, []
    for row, structure in compounds:
        try:
            number = utils.register(config=config, smiles=structure.smiles)
        except sqlite3.IntegrityError:
            number = utils.register(config=config, smiles=structure.smiles, escape=row["compound_id"])
        if isinstance(number, int):
            numbers[row["compound_id"]] = number
        else:
            refused.append(row["compound_id"])
    db.execute(SCHEMA)
    db.executemany("insert into compounds values (?, ?, ?, ?, ?, ?, ?, ?)",
                   [(r["compound_id"], numbers[r["compound_id"]], r["inchikey"], s.skeleton, r.get("stereo", ""), r["name"], s.smiles, r.get("review", ""))
                    for r, s in compounds if r["compound_id"] in numbers])
    db.commit()
    return db, numbers, refused
