"""Diversity analysis of the compounds in a corpus.sqlt that `hose build` wrote.

Results, all below --root, and in the bucket with --upload. They name compounds, so nothing of them belongs in anonymised/:
  hose/diversity.html                    the interactive page
  hose/diversity.json                    its numbers
  calculated/geometries/mmff94.sdf.gz    the calculated 3D structures, lowest energy first
"""

from __future__ import annotations

import gzip
import json
import random
import sqlite3
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

import numpy as np
from rdkit import Chem

from app.modules.dataset.common import UsageError
from app.modules.dataset.compounds import COMPOUNDS
from app.modules.dataset.storage import connect
from app.modules.dataset.tables import read_table
from app.modules.diversity import background, groups, page, shapes, space
from app.modules.diversity import surroundings as around
from app.modules.diversity.background import Compound
from app.modules.diversity.conformers import KEEP_WITHIN, Store
from app.modules.hose.build import CodeStore, number_all
from app.modules.hose.codes import SPHERES, cut
from app.modules.hose.table import Table

PAGE, NUMBERS, GEOMETRIES = "hose/diversity.html", "hose/diversity.json", "calculated/geometries/mmff94.sdf.gz"
SOURCES = {"chemotion": "Chemotion", "npmrd": "NP-MRD", "nmrxiv": "nmrXiv", "johannes": "Johannes", "bmrb": "BMRB", "zenodo": "Zenodo",
           "acs-orglett": "Org. Lett.", "acs-joc": "J. Org. Chem.", "acs-jacs": "JACS", "angewandte": "Angewandte"}
OTHER_JOURNALS, OTHER_SOURCES = "Other ACS journals", "Other sources"
CLASSES = [*groups.CLASSES, groups.OTHER]
ON_MAP = 5000  # compounds of each background on the map
TESTED = 20_000  # signals whose shift is predicted
RELIABLE = 4  # spheres
LARGEST = background.LARGEST
MISSING_SPHERES, MISSING = 3, 48
STEREO, FLAT = around.STEREO, around.FLAT


def source_names(value: str) -> list[str]:
    """The collections of a compound as the page names them, from the column `sources`."""
    names = [SOURCES.get(x, OTHER_JOURNALS if x.startswith("acs-") else OTHER_SOURCES) for x in value.split("; ") if x]
    return list(dict.fromkeys(names))


def load(database: Path) -> tuple[dict[str, dict], list[tuple]]:
    """The compounds that `hose build` saw, id to SMILES and codes, and the 13C shifts: (origin, skeleton, codes, ppm, reference, atom, compound).

    Shifts that `hose build` flagged as doubtful are left out, as in its lookup table.
    """
    if not database.exists():
        raise UsageError(f"{database} does not exist: run hose build, or unpack hose/corpus.sqlt.gz from the bucket")
    db = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    built = {cid: {"smiles": smiles, "codes": {}} for cid, smiles in db.execute("select compound_id, smiles from compounds")}
    for cid, atom, stereo, flat in db.execute("select compound_id, atom, code_3d, code_2d from atoms"):
        built[cid]["codes"][atom] = (stereo, flat)
    shifts = [(r["origin"], r["skeleton"], (r["code_3d"], r["code_2d"]), r["shift"], r["reference"], r["atom"], r["compound_id"])
              for r in db.execute("select * from shifts where nucleus = '13C'") if "flag" not in r.keys() or not r["flag"]]
    db.close()
    return built, shifts


def current(rows: list[dict], built: dict[str, dict], root: Path, jobs: int) -> list[Compound]:
    """All compounds of the compound table with their codes; those that `hose build` has not seen yet get them here."""
    numbered = number_all(rows, jobs)
    codes = {b["smiles"]: b["codes"] for b in built.values() if b["codes"]}
    small = [s.smiles for s in numbered.values() if s.smiles not in codes and s.mol.GetNumAtoms() <= LARGEST]
    codes.update(CodeStore(root / "codes.sqlt").get(small, jobs))
    return [Compound(cid, s.skeleton, s.smiles, codes.get(s.smiles, {}), s.mol) for cid, s in sorted(numbered.items())]


def atoms_of(compounds: list[Compound]) -> list[tuple[str, tuple[str, str]]]:
    return [(c.skeleton, pair) for c in compounds for pair in c.codes.values()]


def one_per_skeleton(compounds: list[Compound]) -> list[Compound]:
    return list({c.skeleton: c for c in reversed(compounds)}.values())


def shares(sets: dict[str, list[list[int]]], count: int) -> dict[str, list[float]]:
    """In percent, how many compounds of each set have each of `count` features."""
    result = {}
    for name, members in sets.items():
        found = Counter(n for one in members for n in one)
        result[name] = [round(100 * found[n] / max(len(members), 1), 2) for n in range(count)]
    return result


def together(members: list[list[int]], count: int) -> list[list[float]]:
    """In percent, how many compounds with the group of the row also have that of the column."""
    has = np.zeros((len(members), count), np.float32)
    for n, one in enumerate(members):
        has[n, one] = 1
    both = has.T @ has
    return np.round(100 * both / np.maximum(np.diag(both), 1)[:, None], 1).tolist()


def coverage(targets: dict[str, list[Compound]], known: dict[str, list[around.Known | None]], classes: dict[int, int]) -> list[dict]:
    """For each target, each set of known atoms and each kind of code: atoms by depth, per kind of carbon and per class."""
    rows = []
    for target, compounds in targets.items():
        kinds = [groups.carbons_of(c.mol) for c in compounds]
        for name, pair in known.items():
            for kind, one in enumerate(pair):
                if one is None:
                    continue
                by_carbon = np.zeros((len(groups.CARBONS), SPHERES + 1), int)
                by_class = np.zeros((len(CLASSES), SPHERES + 1), int)
                for c, places in zip(compounds, kinds):
                    for atom, codes in c.codes.items():
                        depth = one.depth(codes, c.skeleton)
                        by_class[classes[id(c)], depth] += 1
                        if atom in places:
                            by_carbon[places[atom], depth] += 1
                rows.append({"target": target, "known": name, "kind": kind, "carbons": by_carbon.tolist(), "classes": by_class.tolist()})
    return rows


def expected(rows: list[dict], errors: dict[int, list[dict]]) -> None:
    """Adds to each row the mean error to expect, if atoms with as many known spheres are predicted as well as those tested."""
    for row in rows:
        depths = np.sum(row["classes"], 0)
        by_depth = [e["mean"] for e in errors[row["kind"]]]
        by_depth = [by_depth[0], *by_depth]  # nothing known: at best as good as one sphere
        row["error"] = round(float(np.dot(depths, by_depth) / depths.sum()), 2)
        row["reliable"] = round(float(depths[RELIABLE:].sum() / depths.sum()), 4)


def missing(target: list[Compound], known: around.Known) -> list[dict]:
    """The commonest surroundings of the target that no known atom has, each with its simplest example."""
    holders: dict[str, dict[str, tuple[Compound, int]]] = defaultdict(dict)
    for c in target:
        for atom, pair in c.codes.items():
            code = cut(pair[FLAT], MISSING_SPHERES)
            if code not in known.codes[MISSING_SPHERES]:
                holders[code].setdefault(c.skeleton, (c, atom))
    ranked = sorted(holders.items(), key=lambda x: (-len(x[1]), x[0]))[:MISSING]
    result = []
    for code, found in ranked:
        example, atom = min(found.values(), key=lambda x: (x[0].mol.GetNumAtoms(), x[0].smiles))
        result.append({"code": code, "compounds": len(found), "carbon": groups.carbons_of(example.mol).get(atom, -1),
                       "class": CLASSES.index(groups.class_of(example.mol)), "drawing": space.drawing(example.mol, atom)})
    return result


def three_d(store: Store, compounds: list[Compound], shifts: list[tuple]) -> tuple[dict, dict[str, dict]]:
    """Shapes of the molecules, crowding around the carbons, and whether the geometry explains differences between shifts."""
    ppm: dict[tuple[str, int], list[float]] = defaultdict(list)
    for origin, _, _, value, _, atom, cid in shifts:
        if cid:
            ppm[cid, atom].append(value)
    per_compound, reasons, fields = {}, Counter(), Counter()
    crowding = np.zeros((len(groups.CARBONS), 6), int)
    assigned = []
    for c in compounds:
        found = store.get(c.smiles)
        if not found or "error" in found:
            reasons[(found or {}).get("error", "not calculated").split(":")[0]] += 1
            continue
        mol, originals = found["mol"], found["atoms"]
        fields[found["field"]] += 1
        npr = shapes.shape(mol)
        per_compound[c.key] = {"npr": npr, "conformers": mol.GetNumConformers(), "guessed": found["guessed"], "field": found["field"]}
        kinds = groups.carbons_of(c.mol)
        for atom, (description, crowd) in shapes.around(mol).items():
            original = originals[atom]
            if original in kinds:
                crowding[kinds[original], min(crowd, 5)] += 1
            if (c.key, original) in ppm and original in c.codes:
                assigned.append((c.codes[original], c.skeleton, float(np.median(ppm[c.key, original])), description))
    tests = [{"spheres": n, "groups": shapes.shift_against_geometry([(cut(pair[STEREO], n), s, p, d) for pair, s, p, d in assigned])} for n in (2, 3, 4)]
    return {"calculated": len(per_compound), "failed": dict(reasons.most_common()), "fields": dict(fields),
            "guessed": sum(p["guessed"] > 0 for p in per_compound.values()), "crowding": crowding.tolist(), "tests": tests}, per_compound


def geometries(path: Path, store: Store, compounds: list[Compound]) -> None:
    """All conformers as SD file. The heavy atoms are in the order of the record's own `smiles` (`atoms`, if only a part of it)."""
    part = path.with_suffix(".part")
    with gzip.open(part, "wt", encoding="utf-8", compresslevel=6) as f:
        for c in compounds:
            found = store.get(c.smiles)
            if not found or "error" in found:
                continue
            for n, energy in enumerate(found["energies"]):
                block = Chem.MolToMolBlock(found["mol"], confId=n, forceV3000=False)
                fields = {"compound_id": c.key, "smiles": c.smiles, "method": f"RDKit ETKDGv3, minimised with {found['field']}, in vacuum",
                          "calculated": "true", "conformer": n + 1, "energy_kcal_mol": energy, "guessed_stereo": str(found["guessed"] > 0).lower(),
                          "atoms": " ".join(map(str, found["atoms"]))}
                f.write(c.key + block[block.index("\n"):] + "".join(f">  <{k}>\n{v}\n\n" for k, v in fields.items()) + "$$$$\n")
    part.replace(path)


def analyse(a, s3=None) -> dict:
    root = Path(a.root)
    root.mkdir(parents=True, exist_ok=True)
    built, shifts = load(Path(a.database))
    listed = {r["compound_id"]: r for r in read_table(s3, a.bucket, COMPOUNDS)[0]}
    compounds = current(list(listed.values()), built, root, a.jobs)
    of_source = [source_names(listed[c.key]["sources"]) for c in compounds]
    sources = [n for n in dict.fromkeys([*SOURCES.values(), OTHER_JOURNALS, OTHER_SOURCES]) if any(n in there for there in of_source)]
    waiting = [n for n in sources if not any(c.key in built for c, there in zip(compounds, of_source) if there == [n])]

    print("reading the background", flush=True)
    entries = background.nmrshiftdb2(a.nmrshiftdb2, root)
    for origin, _, pair, _, reference, atom, _ in shifts:
        if origin == "nmrshiftdb2" and reference in entries:
            entries[reference].codes[atom] = pair
    reference = one_per_skeleton([c for c in entries.values() if c.codes])
    natural = background.coconut(a.coconut, root, a.coconut_sample, a.jobs) if a.coconut else []
    pick = random.Random(0).sample
    some_reference = pick(reference, min(len(reference), max(ON_MAP, a.coconut_sample)))

    print("groups and classes", flush=True)
    own_groups, own_classes = [groups.groups_of(c.mol) for c in compounds], [CLASSES.index(groups.class_of(c.mol)) for c in compounds]
    beside = {"nmrshiftdb2": some_reference, **({"COCONUT": natural} if natural else {})}
    beside_classes = {name: [CLASSES.index(groups.class_of(c.mol)) for c in there] for name, there in beside.items()}
    group_sets = {"This dataset": own_groups,
                  **{s: [g for g, there in zip(own_groups, of_source) if s in there] for s in sources},
                  **{name: [groups.groups_of(c.mol) for c in there] for name, there in beside.items()}}
    class_sets = {"This dataset": [[c] for c in own_classes],
                  **{s: [[c] for c, there in zip(own_classes, of_source) if s in there] for s in sources},
                  **{name: [[c] for c in found] for name, found in beside_classes.items()}}

    print("fingerprints and map", flush=True)
    prints = space.fingerprints([c.mol for c in compounds])
    skeletons = [c.skeleton for c in compounds]
    beside_prints = {name: space.fingerprints([c.mol for c in there]) for name, there in beside.items()}
    near = {"This dataset": space.closest(prints, prints, skeletons, skeletons),
            **{name: space.closest(p, prints, [c.skeleton for c in beside[name]], skeletons) for name, p in beside_prints.items()}}
    alike = space.between_classes(prints, skeletons, np.array(own_classes), len(CLASSES))
    placed = space.flat_map(np.concatenate([prints, *(p[:ON_MAP] for p in beside_prints.values())]))

    print("surroundings", flush=True)
    assigned = [(s, pair) for origin, s, pair, *_ in shifts if origin != "nmrshiftdb2"]
    measured = [(s, pair) for origin, s, pair, *_ in shifts if origin == "nmrshiftdb2"]
    known = {name: [around.Known(atoms, kind) for kind in (STEREO, FLAT)] for name, atoms in {
        "assigned": assigned, "structures": atoms_of(compounds), "nmrshiftdb2": measured, "both": assigned + measured,
        "all": atoms_of(compounds) + measured}.items()}
    targets = {"This dataset": compounds, **beside}
    today = "both"
    if a.nmrexp:  # only has 2D codes
        found = around.published(a.nmrexp, [atom for there in targets.values() for atom in atoms_of(there)])
        for name, atoms in {"nmrexp": [], "measured": assigned + measured, "everything": atoms_of(compounds) + measured}.items():
            known[name] = [None, around.Known(atoms, FLAT)]
            known[name][FLAT].learn(found)
        today = "measured"
    class_numbers = {id(c): n for there, found in [(compounds, own_classes), *((beside[n], beside_classes[n]) for n in beside)] for c, n in zip(there, found)}
    covered = coverage(targets, known, class_numbers)
    table = Table()
    for _, s, pair, value, *_ in shifts:
        table.add("13C", pair, s, value)
    table.close()
    tested = pick([(s, pair, value) for origin, s, pair, value, *_ in shifts if origin == "nmrshiftdb2"], min(TESTED, len(measured)))
    errors = {STEREO: around.error_by_depth(table, tested, "13C", "3D"), FLAT: around.error_by_depth(table, tested, "13C", "2D")}
    expected(covered, errors)
    del table
    own_unique = one_per_skeleton(compounds)
    # equivalent carbons count once, as nmrshiftdb2 lists them
    different = {name: [list(dict.fromkeys(c.codes.values())) for c in there] for name, there in {"This dataset": own_unique, **beside}.items()}
    size = min(sum(map(len, there)) for there in different.values())
    stops = sorted({round(size * n / 20) for n in range(1, 21)})
    kinds = {}
    for kind, name in ((FLAT, "2D"), (STEREO, "stereo")):
        kinds[name] = {"spread": around.spread(atoms_of(compounds), kind, known["nmrshiftdb2"][kind]), "stops": stops, "errors": errors[kind],
                       "growth": {n: {name_: around.growth(different[name_], kind, n, stops)
                                      for name_ in different} for n in (2, 3, 4)}}
    kinds["stereo"]["effect"] = [around.stereo_effect([(s, pair, value) for _, s, pair, value, *_ in shifts], n) for n in (2, 3, 4)]
    full = known[today][FLAT]
    familiar = [sum(full.depth(p, c.skeleton) >= RELIABLE for p in c.codes.values()) / len(c.codes) if c.codes else 0 for c in compounds]

    solid, per_compound = None, {}
    if a.geometries:
        print("3D structures", flush=True)
        store = Store(root / "conformers.sqlt")
        if a.geometries == "all":
            store.fill([c.smiles for c in compounds], a.jobs)
        solid, per_compound = three_d(store, compounds, shifts)
        solid["within"] = KEEP_WITHIN
        geometries(root / "mmff94.sdf.gz", store, compounds)

    at = iter(np.round(placed * 4000).astype(int).tolist())
    points = [next(at) for _ in compounds]
    return {
        "made": date.today().isoformat(), "sources": sources, "classes": CLASSES, "groups": list(groups.GROUPS),
        "carbons": list(groups.CARBONS), "properties": list(space.PROPERTIES),
        "totals": {"compounds": len(compounds), "constitutions": len(own_unique), "carbons": sum(len(c.codes) for c in compounds),
                   "listed": len(listed), "assigned_compounds": len({s for s, _ in assigned}),
                   "in_shifts": sum(c.key in built for c in compounds), "waiting": waiting, "sample": {n: len(t) for n, t in beside.items()}, "nmrshiftdb2": len(reference)},
        "compounds": [[c.key, listed[c.key]["name"], [sources.index(s) for s in there], cls, grp, *point, space.properties(c.mol), round(100 * float(sim)),
                       round(100 * fam), per_compound.get(c.key, {}).get("npr"), per_compound.get(c.key, {}).get("guessed", 0), space.drawing(c.mol)]
                      for c, there, cls, grp, point, sim, fam in zip(compounds, of_source, own_classes, own_groups, points, near["This dataset"], familiar)],
        "beside": {name: [next(at) for _ in p[:ON_MAP]] for name, p in beside_prints.items()},
        "group_shares": shares(group_sets, len(groups.GROUPS)), "group_pairs": together(own_groups, len(groups.GROUPS)),
        "class_shares": shares(class_sets, len(CLASSES)), "class_similarity": [[None if np.isnan(v) else round(float(v), 3) for v in row] for row in alike],
        "nearest": {name: np.histogram(v, np.linspace(0, 1.0001, 11))[0].tolist() for name, v in near.items()},
        "kinds": kinds, "coverage": covered,
        "missing": {"assigned": missing(natural or some_reference, known["assigned"][FLAT]), "all": missing(natural or some_reference, full)},
        "missing_from": "COCONUT" if natural else "nmrshiftdb2", "solid": solid,
    }


def diversity(a, rules, s3=None) -> int:
    s3 = s3 or connect()
    found = analyse(a, s3)
    root = Path(a.root)
    text = json.dumps(found, separators=(",", ":"), ensure_ascii=False)
    outputs = {NUMBERS: text.encode(), PAGE: page.page(text).encode()}
    for key, body in outputs.items():
        (root / Path(key).name).write_bytes(body)
    if a.upload:
        for key, body in outputs.items():
            s3.put_object(Bucket=a.bucket, Key=key, Body=body)
        if a.geometries:
            s3.upload_file(str(root / "mmff94.sdf.gz"), a.bucket, GEOMETRIES)
        print(f"uploaded to {a.bucket}/hose/", flush=True)
    return 0
