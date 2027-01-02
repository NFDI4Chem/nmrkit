"""List the compounds of the dataset, each with all its samples.

A compound is one structure, identified by its full InChIKey, so stereoisomers are separate compounds.
Where samples with the same InChIKey are named as different stereoisomers, such as (Rp) and (Sp), and
the key leaves that open, each one is a compound of its own, told apart by the column stereo.
A sample with several compounds belongs to each of them. A sample without a structure is matched by its
CAS number, or stays without a compound.

Two tables are built from original/index.csv and replaced as a whole on every run:
  original/compounds.csv          one row per compound
  original/compound-samples.csv   one row per compound and sample; no compound id where none is known

Structures for CAS numbers that no sample has a structure for are kept in original/cas-structures.csv.
With --look-up, missing ones are asked from the Cheminformatics Microservice, which asks PubChem.

The column identified of compound-samples.csv is the day on which a sample that had no compound before got one.
The dataset browser shows such samples as newly identified. It is empty for samples that came with their compound.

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

from app.modules import history
from app.modules.dataset.common import CAS_RE, UsageError, valid_cas
from app.modules.dataset.registry import ID_ALPHABET
from app.modules.dataset.storage import connect
from app.modules.dataset.tables import read_table, table_bytes

INDEX, COMPOUNDS, LINKS = "original/index.csv", "original/compounds.csv", "original/compound-samples.csv"
COMPOUND_COLUMNS = ["compound_id", "name", "other_names", "cas", "formula", "smiles", "inchi", "inchikey", "stereo",
                    "skeleton", "same_skeleton", "samples", "sources", "sample_ids", "review"]
LINK_COLUMNS = ["compound_id", "sample_id", "source", "matched_by", "compounds_in_sample", "note", "identified"]
LOOKED_UP = "original/cas-structures.csv"
LOOKED_UP_COLUMNS = ["cas", "smiles", "inchi", "inchikey", "formula", "pubchem_cids", "looked_up_with", "looked_up_on"]
SERVICE = "https://api.naturalproducts.net/latest"
INCHIKEY = re.compile(r"[A-Z]{14}-[A-Z]{8}[SNB][A-Z]-[A-Z]")
# Entered on nmrXiv for plant extracts and unknown fractions, because a sample there must have a compound
PLACEHOLDERS = {"OTMSDBZUPAUEDD-UHFFFAOYSA-N": "ethane", "ATUOYWHBWRKTHZ-UHFFFAOYSA-N": "propane"}
# How names state the stereochemistry of the whole molecule. Descriptors with a position, such as (2R), are left
# out: the position depends on the name, so (2R) and (6R) can mean the same centre
RACEMIC = re.compile(r"\((?:rac|±|\+/[-−–])\)|(?<![A-Za-z])(?:rac|racemic|racemate)(?![A-Za-z])|(?<![\w-])DL-(?=[A-Za-z])", re.I)
ONE_ISOMER = re.compile(r"\(([RS]_?[pasPAS]|[RSMP]|[+−–-])\)|(?<![\w-])([DL])-(?=[A-Za-z]{3})")
OPPOSITE = [set("RS"), set("MP"), set("DL"), set("+-"), {"Rp", "Sp"}, {"Ra", "Sa"}, {"R_S", "S_S"}]
PROPERTIES = ("compound_name", "cas", "formula", "smiles", "inchi")


def parts(value: str | None) -> list[str]:
    return [p.strip() for p in (value or "").split("; ") if p.strip()]


def standard(key: str, smiles: str, inchi: str) -> tuple[str, str]:
    """The standard InChIKey and InChI. Some sources give non-standard ones, which would split a compound in two."""
    if key[23] == "S" or not smiles:
        return key, inchi
    try:
        from rdkit import Chem, RDLogger
    except ImportError as e:
        raise UsageError("this table has non-standard InChIKeys; install RDKit to convert them") from e
    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles)
    new = Chem.MolToInchi(mol) if mol is not None else ""
    new_key = Chem.InchiToInchiKey(new) if new else ""
    return (new_key, new) if new_key and new_key[:14] == key[:14] else (key, inchi)


def stereo_of(inchi: str) -> tuple[list[dict], str]:
    """Double bonds and centres with a stated geometry as (component, atoms) to sign, and the mirror layer."""
    layers = {}
    for layer in inchi.split("/")[2:]:
        if layer[0] in "fir":
            break
        layers.setdefault(layer[0], layer[1:])
    found = []
    for name in "bt":
        stated, component = {}, 0
        for block in layers.get(name, "").split(";"):
            times, block = re.fullmatch(r"(?:(\d+)\*)?(.*)", block).groups()
            for _ in range(int(times or 1)):
                stated |= {(component, x[:-1]): x[-1] for x in block.split(",") if x[-1:] in ("+", "-")}
                component += 1
        found.append(stated)
    return found, layers.get("m", "")


def disagreement(smiles: str, inchi: str, key: str) -> str:
    """What a person should look at because SMILES, InChI and InChIKey do not describe the same structure."""
    try:
        from rdkit import Chem, RDLogger
    except ImportError:
        return ""
    RDLogger.DisableLog("rdApp.*")
    if not smiles or not inchi:
        return ""
    if (own := Chem.InchiToInchiKey(inchi)) and own != key:
        return "InChI and InChIKey do not belong together"
    mol = Chem.MolFromSmiles(smiles)
    here, aux = Chem.MolToInchiAndAuxInfo(mol) if mol is not None else ("", "")
    if not here:
        return "RDKit cannot read the SMILES"
    if Chem.InchiToInchiKey(here) == key:
        return ""
    if Chem.InchiToInchiKey(here)[:14] != key[:14]:
        return "SMILES and InChI are different structures"
    (bonds, centres), mirror = stereo_of(here)
    (source_bonds, source_centres), source_mirror = stereo_of(inchi)
    if (bonds, centres) == (source_bonds, source_centres):
        return "SMILES is the mirror image of the InChI" if mirror != source_mirror else "SMILES and InChI differ in charge or isotopes"

    numbers = [part.split(",") for part in re.search(r"/N:([^/]*)", aux)[1].split(";")]

    def notation(place: tuple[int, str]) -> bool:
        component, atoms = place
        try:
            a, b = (int(numbers[component][int(n) - 1]) - 1 for n in atoms.split("-"))
        except (IndexError, ValueError):
            return False
        bond = mol.GetBondBetweenAtoms(a, b)
        return bond is not None and bond.GetBondType() != Chem.BondType.DOUBLE

    # InChI states a geometry for the bonds of large conjugated rings such as porphyrins. Where the SMILES has
    # an aromatic or single bond in that place, that is another way to write the ring and not another structure
    only_inchi = [p for p in source_bonds if p not in bonds and not notation(p)] + [p for p in source_centres if p not in centres]
    only_smiles = [p for p in bonds if p not in source_bonds] + [p for p in centres if p not in source_centres]
    opposite = [p for p in bonds if source_bonds.get(p, bonds[p]) != bonds[p]]
    opposite += [p for p in centres if source_centres.get(p, centres[p]) != centres[p]]
    said = []
    if opposite or (not only_inchi and not only_smiles and mirror != source_mirror):
        said.append("SMILES and InChI state opposite stereochemistry")
    if only_inchi:
        said.append("the SMILES leaves stereochemistry open that the InChI states")
    if only_smiles:
        said.append("the InChI leaves stereochemistry open that the SMILES states")
    return ", ".join(said)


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
        key, facts["inchi"] = standard(key, facts["smiles"], facts["inchi"])
        found.setdefault(key, facts)
    return found


def cas_numbers(value: str | None) -> list[str]:
    return [c for c in dict.fromkeys(parts(value)) if (m := CAS_RE.fullmatch(c)) and valid_cas(m)]


def best_name(names: Counter) -> str:
    """The most frequent name that has a real word in it, rather than a label such as 26li or a run name."""
    return min(names, key=lambda n: ("_" in n or not re.search(r"[^\W\d_]{4}", n), -names[n], len(n), n), default="")


def most_common(values: Counter, good=()) -> str:
    return min(values, key=lambda v: (v not in good, -values[v], v), default="")


def structure_columns(key: str, values: dict[str, Counter]) -> dict[str, str]:
    """The SMILES and InChI to show for a compound, preferably a pair that fits its InChIKey."""
    pairs = {(smiles, inchi): disagreement(smiles, inchi, key)
             for smiles in values["smiles"] or [""] for inchi in values["inchi"] or [""]}
    fitting = [pair for pair, doubt in pairs.items() if not doubt]
    inchi = most_common(values["inchi"], {i for _, i in fitting})
    smiles = most_common(values["smiles"], {s for s, i in fitting if i == inchi})
    return {"smiles": smiles, "inchi": inchi, "review": pairs[smiles, inchi]}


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


def stated_stereo(row: dict) -> str:
    """The stereoisomer that the names of a sample state: rac, or a descriptor such as Rp. Empty if none or several."""
    names = f"{row.get('compound_name') or ''}\n{row.get('original_name') or ''}"
    if RACEMIC.search(names):
        return "rac"
    found = set()
    for m in ONE_ISOMER.finditer(names):
        text = (m[1] or m[2]).replace("−", "-").replace("–", "-")
        found.add(text[0].upper() + text[1:].replace("_s", "_S").replace("P", "p").replace("A", "a"))
    return found.pop() if len(found) == 1 else ""


def leaves_stereo_open(inchi: str) -> bool:
    """Whether an InChI names no stereocentres, or some of them without saying which way round they are."""
    centres = re.search(r"/t([^/]*)", inchi)
    return centres is None or "?" in centres[1]


def isomers(samples: dict[str, str], inchi: str) -> tuple[bool, str]:
    """Whether samples with one InChIKey are different stereoisomers, and what to review if that is unclear.

    `samples` maps sample ids to the stereochemistry that their names state.
    """
    stated = sorted(set(samples.values()) - {""})
    conflict = len(stated) > 1 and ("rac" in stated or any(len(pair & set(stated)) > 1 for pair in OPPOSITE))
    if leaves_stereo_open(inchi):
        if conflict:
            return True, ""
        if len(stated) == 1 and stated != ["rac"] and "" in samples.values() and "/t" not in inchi:
            return False, f"a sample name states ({stated[0]}), the others leave it open"
    elif "rac" in stated and set(samples.values()) != {"rac"}:
        return False, "a sample name says racemic, but the InChIKey is one stereoisomer"
    elif conflict:
        return False, f"sample names state different stereochemistry: {', '.join(stated)}"
    return False, ""


def without_labels(row: dict) -> dict:
    """The row of a journal's sample without what is only a number in the paper: '3aa' is no name, and '10-25-3' in a file name no CAS number."""
    if not row["source"].startswith("acs-"):
        return row
    label = row["compound_name"] == row.get("original_name") and not re.search(r"[^\W\d_]{4}", row["compound_name"] or "")
    return {**row, "cas": "", "compound_name": "" if label else row["compound_name"]}


def group(index: list[dict], known: list[dict], looked_up: list[dict] = ()) -> tuple[list[dict], list[dict]]:
    """The rows of both tables. `known` is the compound table so far, which gives compounds their ids."""
    index = [without_labels(row) for row in index]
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

    entries, links = [], []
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
        # the name of a mixture does not say which of its compounds it describes
        stereo = stated_stereo(row) if len(members) + len(stand_ins) == 1 else ""
        for key, facts, how, note in members:
            entries.append((key, stereo, facts, row))
            links.append({"key": (key, stereo), "sample_id": row["id"], "source": row["source"], "matched_by": how,
                          "compounds_in_sample": len(members) + len(stand_ins), "note": note})
        if not members:
            links.append({"key": ("", ""), "sample_id": row["id"], "source": row["source"], "matched_by": "",
                          "compounds_in_sample": "", "note": note.replace(" also", "") or "no structure or valid CAS number"})

    same_key: dict[str, dict[str, str]] = {}
    inchis: dict[str, str] = {}
    for key, stereo, facts, row in entries:
        same_key.setdefault(key, {})[row["id"]] = stereo
        inchis[key] = inchis.get(key) or facts["inchi"]
    verdicts = {key: isomers(samples, inchis[key]) if INCHIKEY.fullmatch(key) else (False, "")
                for key, samples in same_key.items()}

    def compound_of(key: str, stereo: str) -> tuple[str, str]:
        return key, stereo if key and verdicts[key][0] else ""

    compounds: dict[tuple[str, str], dict] = {}
    for key, stereo, facts, row in entries:
        compound = compounds.setdefault(compound_of(key, stereo),
                                        {"values": {p: Counter() for p in PROPERTIES}, "samples": [], "sources": []})
        for p in PROPERTIES:
            compound["values"][p].update(cas_numbers(facts[p]) if p == "cas" else filter(None, [facts[p]]))
        compound["samples"].append(row["id"])
        compound["sources"].append(row["source"])

    ids = {(k["inchikey"] or k["cas"], k.get("stereo") or ""): k["compound_id"] for k in known}
    taken = set(ids.values())
    given = {compound: ids[compound] for compound in compounds if compound in ids}
    free = {k: cid for k, cid in ids.items() if k not in given}
    # an id whose compound was split or merged goes on with the part that says least, then the racemate
    for key, stereo in sorted(compounds, key=lambda c: (c[1] != "", c[1] != "rac", c[1])):
        if (key, stereo) not in given:
            # a compound known only by its CAS number keeps its id when a structure turns up
            numbers = [c for c in compounds[key, stereo]["values"]["cas"] if keys_of_cas.get(c, {key}) == {key}]
            before = [k for k in free if k[0] == key] + [k for k in free if k[0] in numbers]
            given[key, stereo] = free.pop(before[0]) if before else new_id(taken)

    skeletons: dict[str, list[str]] = {}
    for key, stereo in compounds:
        if INCHIKEY.fullmatch(key):
            skeletons.setdefault(key[:14], []).append(given[key, stereo])
    table = []
    for (key, stereo), compound in compounds.items():
        values, structure, cid = compound["values"], bool(INCHIKEY.fullmatch(key)), given[key, stereo]
        name = best_name(values["compound_name"])
        columns = structure_columns(key, values) if structure else {}
        split, doubt = verdicts[key]
        if split:
            others = ", ".join(f"({x})" if x else "one without" for k, x in compounds if k == key and x != stereo)
            doubt = (f"stereochemistry ({stereo}) comes only from the sample name" if stereo else
                     f"no stereochemistry stated, while other samples of this structure are {others}")
        table.append({
            "compound_id": cid, "name": name,
            "other_names": "; ".join(sorted(set(values["compound_name"]) - {name})),
            "cas": "; ".join(sorted(values["cas"])),
            "formula": most_common(values["formula"]), **columns,
            "inchikey": key if structure else "", "stereo": stereo, "skeleton": key[:14] if structure else "",
            "same_skeleton": "; ".join(c for c in skeletons.get(key[:14], []) if c != cid),
            "samples": len(compound["samples"]), "sources": "; ".join(sorted(set(compound["sources"]))),
            "sample_ids": "; ".join(compound["samples"]),
            "review": "; ".join(filter(None, [columns.get("review"), doubt]))})
    return table, [{**link, "compound_id": given.get(compound_of(*link["key"]), "")} for link in links]


def date_identified(links: list[dict], before: list[dict], today: str) -> None:
    """Note in `links` which samples had no compound `before`, and keep what was noted then."""
    dates: dict[str, str] = {}
    unnamed: dict[str, bool] = {}
    for link in before:
        sid = link["sample_id"]
        dates[sid] = max(dates.get(sid, ""), link.get("identified") or "")
        unnamed[sid] = unnamed.get(sid, True) and not link["compound_id"]
    for link in links:
        sid = link["sample_id"]
        link["identified"] = "" if not link["compound_id"] else today if unnamed.get(sid) else dates.get(sid, "")


def run(a, rules, s3=None) -> int:
    """Build both tables again from the index in the bucket."""
    from botocore.exceptions import ClientError

    s3 = s3 or connect()
    index = [r for r in read_table(s3, a.bucket, INDEX)[0] if r.get("anonymised") != "withheld"]  # taken out of the dataset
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
    linked = read_table(s3, a.bucket, LINKS)[0]
    date_identified(links, linked, dt.datetime.now(dt.timezone.utc).date().isoformat())
    s3.put_object(Bucket=a.bucket, Key=LINKS, Body=table_bytes(links, LINK_COLUMNS))
    history.record_rows(s3, a.bucket, LINKS, linked, read_table(s3, a.bucket, LINKS)[0])
    before, after = {k["compound_id"] for k in known}, {k["compound_id"] for k in table}
    print(f"{len(table)} compounds ({len(after - before)} new, {len(before - after)} gone) in {len(index)} samples")
    print(f"{sum(c['samples'] > 1 for c in table)} compounds have several samples, "
          f"{sum('; ' in c['sources'] for c in table)} occur in several sources, "
          f"{sum(bool(c['same_skeleton']) for c in table)} share their skeleton with another compound")
    print(f"{sum(bool(c.get('review')) for c in table)} compounds need a look, see the column review")
    print(f"{sum(not link['compound_id'] for link in links)} samples have no known compound")
    return 0
