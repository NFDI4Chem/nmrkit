"""List the compounds of the dataset, each with all its samples.

A compound is one structure, identified by its full InChIKey, so stereoisomers are separate compounds.
A sample with several compounds belongs to each of them. A sample without a structure is matched by its
CAS number, or stays without a compound.

Two tables are built from original/index.csv and replaced as a whole on every run:
  original/compounds.csv          one row per compound
  original/compound-samples.csv   one row per compound and sample; no compound id where none is known

Structures for CAS numbers that no sample has a structure for are kept in original/cas-structures.csv.
With --look-up, missing ones are asked from the Cheminformatics Microservice, which asks PubChem.

Compound ids are random and stay the same when the command is run again. All these tables name compounds.
"""

from __future__ import annotations

import datetime as dt
import json
import re
import secrets
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter

from app.modules.dataset.common import CAS_RE, UsageError, valid_cas
from app.modules.dataset.registry import ID_ALPHABET
from app.modules.dataset.storage import connect
from app.modules.dataset.tables import read_table, table_bytes

INDEX, COMPOUNDS, LINKS = "original/index.csv", "original/compounds.csv", "original/compound-samples.csv"
COMPOUND_COLUMNS = ["compound_id", "name", "other_names", "cas", "formula", "smiles", "inchi", "inchikey",
                    "skeleton", "same_skeleton", "samples", "sources", "sample_ids"]
LINK_COLUMNS = ["compound_id", "sample_id", "source", "matched_by", "compounds_in_sample", "note"]
LOOKED_UP = "original/cas-structures.csv"
LOOKED_UP_COLUMNS = ["cas", "smiles", "inchi", "inchikey", "formula", "pubchem_cids", "looked_up_with", "looked_up_on"]
SERVICE = "https://api.naturalproducts.net/latest"
INCHIKEY = re.compile(r"[A-Z]{14}-[A-Z]{8}[SNB][A-Z]-[A-Z]")
# Entered on nmrXiv for plant extracts and unknown fractions, because a sample there must have a compound
PLACEHOLDERS = {"OTMSDBZUPAUEDD-UHFFFAOYSA-N": "ethane", "ATUOYWHBWRKTHZ-UHFFFAOYSA-N": "propane"}
PROPERTIES = ("compound_name", "cas", "formula", "smiles", "inchi")


def parts(value: str | None) -> list[str]:
    return [p.strip() for p in (value or "").split("; ") if p.strip()]


def standard_key(key: str, smiles: str) -> str:
    """The standard InChIKey. Some sources give a non-standard one, which would split a compound in two."""
    if key[23] == "S" or not smiles:
        return key
    try:
        from rdkit import Chem, RDLogger
    except ImportError as e:
        raise UsageError("this table has non-standard InChIKeys; install RDKit to convert them") from e
    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles)
    new = Chem.MolToInchiKey(mol) if mol is not None else ""
    return new if new[:14] == key[:14] else key


def structures_of(row: dict) -> dict[str, dict]:
    """InChIKey to what the row says about that compound."""
    keys = parts(row.get("inchikey"))
    if not keys or not all(INCHIKEY.fullmatch(k) for k in keys):
        return {}
    values = {p: [(row.get(p) or "").strip()] if len(keys) == 1 else parts(row.get(p)) for p in PROPERTIES}
    found: dict[str, dict] = {}
    for n, key in enumerate(keys):
        # equal or missing values are listed once or not at all, and then nobody can tell whose they are
        facts = {p: v[n] if len(v) == len(keys) else "" for p, v in values.items()}
        facts["formula"] = facts["formula"] or (facts["inchi"].split("/") + ["", ""])[1]
        found.setdefault(standard_key(key, facts["smiles"]), facts)
    return found


def cas_numbers(value: str | None) -> list[str]:
    return [c for c in dict.fromkeys(parts(value)) if (m := CAS_RE.fullmatch(c)) and valid_cas(m)]


def best_name(names: Counter) -> str:
    """The most frequent name that has a real word in it, rather than a label such as 26li or a run name."""
    return min(names, key=lambda n: ("_" in n or not re.search(r"[^\W\d_]{4}", n), -names[n], len(n), n), default="")


def most_common(values: Counter) -> str:
    return min(values, key=lambda v: (-values[v], v), default="")


def new_id(taken: set[str]) -> str:
    while (cid := "C" + "".join(secrets.choice(ID_ALPHABET) for _ in range(8))) in taken:
        pass
    taken.add(cid)
    return cid


def ask(path: str) -> dict:
    request = urllib.request.Request(SERVICE + path, headers={"User-Agent": "nmrkit"})
    with urllib.request.urlopen(request, timeout=30) as answer:
        return json.load(answer)


def look_up(numbers: list[str], fetch=ask, pause: float = 0.5) -> list[dict]:
    """The structure behind each CAS number. Numbers that the service does not know are left out."""
    try:
        from rdkit import Chem
        from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    except ImportError as e:
        raise UsageError("--look-up needs RDKit") from e
    version = fetch("/openapi.json")["info"]["version"]
    rows = []
    for cas in numbers:
        time.sleep(pause)  # asked faster, PubChem refuses, and the service then answers as if it had found nothing
        try:
            answer = fetch("/chem/pubchem/smiles?" + urllib.parse.urlencode({"identifier": cas}))
        except (urllib.error.URLError, TimeoutError) as e:
            print(f"{cas}: {e}")
            continue
        mol = Chem.MolFromSmiles(answer.get("canonical_smiles") or "")
        if mol is None or not mol.GetNumAtoms():
            print(f"{cas}: no structure found")
            continue
        rows.append({"cas": cas, "smiles": Chem.MolToSmiles(mol), "inchi": Chem.MolToInchi(mol),
                     "inchikey": Chem.MolToInchiKey(mol), "formula": CalcMolFormula(mol),
                     "pubchem_cids": "; ".join(map(str, answer.get("cids") or [])),
                     "looked_up_with": f"Cheminformatics Microservice {version}, PubChem", "looked_up_on": dt.date.today().isoformat()})
    return rows


def group(index: list[dict], known: list[dict], looked_up: list[dict] = ()) -> tuple[list[dict], list[dict]]:
    """The rows of both tables. `known` is the compound table so far, which gives compounds their ids."""
    structures = {row["id"]: structures_of(row) for row in index}
    keys_of_cas: dict[str, set[str]] = {}
    for found in structures.values():
        for key, facts in found.items():
            for cas in cas_numbers(facts["cas"]):
                keys_of_cas.setdefault(cas, set()).add(key)

    # a structure that a sample states for the number wins over a looked-up one
    from_service = {x["cas"]: x for x in looked_up if x["cas"] not in keys_of_cas}
    for cas, x in from_service.items():
        keys_of_cas[cas] = {x["inchikey"]}

    compounds: dict[str, dict] = {}
    links = []
    for row in index:
        found = structures[row["id"]]
        stand_ins = [PLACEHOLDERS[key] for key in found if key in PLACEHOLDERS]
        note = f"the source also lists {' and '.join(stand_ins)}, a placeholder for something unknown" if stand_ins else ""
        members = [(key, facts, "structure", note) for key, facts in found.items() if key not in PLACEHOLDERS]
        if not members and not stand_ins:
            numbers = cas_numbers(row.get("cas"))
            for cas in numbers:
                keys = keys_of_cas.get(cas, set())
                facts = {**dict.fromkeys(PROPERTIES, ""), "cas": cas}
                if len(numbers) == 1:
                    facts.update(compound_name=row["compound_name"], formula=row["formula"])
                how = "CAS number"
                if cas in from_service:
                    how = "CAS number, structure looked up"
                    facts.update({p: from_service[cas][p] for p in ("formula", "smiles", "inchi")})
                members.append((next(iter(keys)) if len(keys) == 1 else cas, facts, how,
                                "several structures have this CAS number" if len(keys) > 1 else ""))
        for key, facts, how, note in members:
            compound = compounds.setdefault(key, {"values": {p: Counter() for p in PROPERTIES}, "samples": [], "sources": []})
            for p in PROPERTIES:
                compound["values"][p].update(cas_numbers(facts[p]) if p == "cas" else filter(None, [facts[p]]))
            compound["samples"].append(row["id"])
            compound["sources"].append(row["source"])
            links.append({"key": key, "sample_id": row["id"], "source": row["source"], "matched_by": how,
                          "compounds_in_sample": len(members) + len(stand_ins), "note": note})
        if not members:
            links.append({"key": "", "sample_id": row["id"], "source": row["source"], "matched_by": "",
                          "compounds_in_sample": "", "note": note.replace(" also", "") or "no structure or valid CAS number"})

    ids = {k["inchikey"] or k["cas"]: k["compound_id"] for k in known}
    taken = set(ids.values())
    given: dict[str, str] = {}
    for key, compound in compounds.items():
        # a compound known only by its CAS number keeps its id when a structure turns up
        before = [key, *sorted(c for c in compound["values"]["cas"] if keys_of_cas.get(c, {key}) == {key})]
        given[key] = next((ids[k] for k in before if k in ids and ids[k] not in given.values()), "") if ids else ""
        given[key] = given[key] or new_id(taken)

    skeletons: dict[str, list[str]] = {}
    for key in compounds:
        if INCHIKEY.fullmatch(key):
            skeletons.setdefault(key[:14], []).append(given[key])
    table = []
    for key, compound in compounds.items():
        values, structure = compound["values"], bool(INCHIKEY.fullmatch(key))
        name = best_name(values["compound_name"])
        table.append({
            "compound_id": given[key], "name": name,
            "other_names": "; ".join(sorted(set(values["compound_name"]) - {name})),
            "cas": "; ".join(sorted(values["cas"])),
            **{p: most_common(values[p]) for p in ("formula", "smiles", "inchi")},
            "inchikey": key if structure else "", "skeleton": key[:14] if structure else "",
            "same_skeleton": "; ".join(c for c in skeletons.get(key[:14], []) if c != given[key]),
            "samples": len(compound["samples"]), "sources": "; ".join(sorted(set(compound["sources"]))),
            "sample_ids": "; ".join(compound["samples"])})
    return table, [{**link, "compound_id": given.get(link["key"], "")} for link in links]


def run(a, rules, s3=None) -> int:
    """Build both tables again from the index in the bucket."""
    from botocore.exceptions import ClientError

    s3 = s3 or connect()
    index, _, _ = read_table(s3, a.bucket, INDEX)
    if not index:
        raise UsageError(f"{a.bucket} has no {INDEX}")
    known, _, etag = read_table(s3, a.bucket, COMPOUNDS)
    looked_up, _, _ = read_table(s3, a.bucket, LOOKED_UP)
    table, links = group(index, known, looked_up)
    if a.look_up and (missing := [c["cas"] for c in table if not c["inchikey"]]):
        looked_up += look_up(missing)
        s3.put_object(Bucket=a.bucket, Key=LOOKED_UP, Body=table_bytes(looked_up, LOOKED_UP_COLUMNS))
        table, links = group(index, known, looked_up)
    try:
        # two runs at once would give a new compound two ids, so the second one has to start again
        s3.put_object(Bucket=a.bucket, Key=COMPOUNDS, Body=table_bytes(table, COMPOUND_COLUMNS),
                      **({"IfMatch": etag} if etag else {"IfNoneMatch": "*"}))
    except ClientError as e:
        if e.response["ResponseMetadata"]["HTTPStatusCode"] not in {409, 412}:
            raise
        raise UsageError(f"{COMPOUNDS} was changed by someone else in the meantime; run this again") from e
    s3.put_object(Bucket=a.bucket, Key=LINKS, Body=table_bytes(links, LINK_COLUMNS))
    before, after = {k["compound_id"] for k in known}, {k["compound_id"] for k in table}
    print(f"{len(table)} compounds ({len(after - before)} new, {len(before - after)} gone) in {len(index)} samples")
    print(f"{sum(c['samples'] > 1 for c in table)} compounds have several samples, "
          f"{sum('; ' in c['sources'] for c in table)} occur in several sources, "
          f"{sum(bool(c['same_skeleton']) for c in table)} share their skeleton with another compound")
    print(f"{sum(not link['compound_id'] for link in links)} samples have no known compound")
    return 0
