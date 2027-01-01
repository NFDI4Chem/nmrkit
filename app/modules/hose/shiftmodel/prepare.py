"""Write what is learned from and what is tested on. Everything is read from nmr-data; nothing is written there."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from multiprocessing import get_context
from pathlib import Path

from app.modules.dataset.storage import connect
from app.modules.dataset.tables import read_table
from app.modules.hose.scales import Scales
from app.modules.hose.shiftmodel.entries import NUCLEI, Entry, assigned_entries, from_paper, may_be_used, own_entries, signals, solvent_number, structures, watched
from app.modules.hose.shiftmodel.lists import is_tested, own_list
from app.modules.quickcheck.bucket_peaks import PEAKS, read_json

COLUMNS = [*Entry._fields]
LISTS_AT_ONCE = 64


def paper_of(row: dict) -> str:
    from app.modules.hose.testgroup import paper

    return paper(row).lower()


def prepare(root: Path, bucket: str, corpus: Path, nmrshiftdb2: Path, nmrexp: Path, papers: int, jobs: int, free: frozenset[str] = frozenset()) -> None:
    import pandas as pd

    from app.modules.hose.network.data import read_shifts
    from app.modules.hose.nmrexp import BLOCK, compounds, left_out

    csv.field_size_limit(10**9)
    root.mkdir(parents=True, exist_ok=True)
    s3, counts = connect(), Counter()
    index = {r["id"]: r for r in read_table(s3, bucket, "original/index.csv")[0]}
    of_compound = {r["compound_id"]: r for r in read_table(s3, bucket, "original/compounds.csv")[0]}
    checked = [r for r in read_table(s3, bucket, "quickcheck/samples.csv")[0] if r["compound_id"]]
    constitutions, test_papers = left_out(read_table(s3, bucket, "hose/test-group.csv")[0])
    scales = Scales.read(s3, bucket)
    reference = {entry: smiles for entry, (_, smiles) in json.loads(nmrshiftdb2.read_text(encoding="utf-8")).items()}
    known = {skeleton for skeleton, _ in json.loads(nmrshiftdb2.read_text(encoding="utf-8")).values()}

    shared = Counter(r["sample_id"] for r in checked)
    chosen = {}
    for r in checked:
        row, compound = index[r["sample_id"]], of_compound[r["compound_id"]]
        reason = ("licence" if not may_be_used(row, free) else "several compounds" if shared[r["sample_id"]] > 1
                  else "does not fit" if r["verdict"] == "does not fit" else "another compound" if r["sample_id"] in scales.left_out else "")
        if reason:
            counts[f"own samples left out: {reason}"] += 1
            if reason == "licence":
                counts[f"licence left out: {row['licence'].strip() or 'none stated'}"] += 1
        elif compound["smiles"]:
            chosen[r["sample_id"]] = (compound["smiles"], row)
    drawn = structures(smiles for smiles, _ in chosen.values())
    chosen = {sample: (drawn[smiles], row) for sample, (smiles, row) in chosen.items() if smiles in drawn}
    with ThreadPoolExecutor(LISTS_AT_ONCE) as pool:
        picked = dict(zip(chosen, pool.map(lambda sample: read_json(s3, bucket, f"{PEAKS}{sample}.json"), chosen)))
    samples = [(sample, structure, row, scales.apply(sample, picked[sample])) for sample, (structure, row) in chosen.items() if picked[sample].get("spectra")]
    in_test = [structure.skeleton in constitutions or paper_of(row) in test_papers for _, structure, row, _ in samples]
    counts["own samples of the test group"] = sum(in_test)

    entries = list(assigned_entries(read_shifts(corpus, reference), index, counts, free))
    entries += own_entries((s for s, held in zip(samples, in_test) if not held), counts)
    listed = compounds(nmrexp, test_papers)
    seen = in_nmrexp(nmrexp, {structure.smiles for (_, structure, _, _) in samples if structure.skeleton in constitutions}, jobs)
    with get_context("spawn").Pool(jobs) as pool:
        blocks = [listed[n:n + BLOCK] for n in range(0, min(papers, len(listed)), BLOCK)]
        for found, more in pool.imap(partial(from_paper, without=frozenset(constitutions)), blocks, chunksize=8):
            entries += found
            counts.update(more)
    table = pd.DataFrame(entries, columns=COLUMNS)
    if held := set(table.skeleton) & constitutions:
        raise RuntimeError(f"{len(held)} constitutions of the test group are among the entries")
    table.to_parquet(root / "entries.parquet", index=False)

    tested = []
    for sample, structure, row, spectra in samples:
        if structure.skeleton not in constitutions or structure.skeleton in known | seen:
            continue
        for nucleus in NUCLEI:
            peaks, solvent = own_list(spectra, nucleus)
            if is_tested(len(own := signals(structure, nucleus)), len(peaks), nucleus):
                tested.append(Entry("own", sample, row["licence"], structure.smiles, structure.skeleton, nucleus, solvent_number(solvent), False, own, peaks))
    tests = pd.DataFrame(tested, columns=COLUMNS)
    links = defaultdict(list)
    for r in checked:
        links[r["sample_id"]].append(r["compound_id"])
    tests["compound_id"] = [links[s][0] for s in tests.reference]
    tests.to_parquet(root / "test.parquet", index=False)
    summary = {"entries": {f"{o} {n}": {"lists or assignments": int(len(g)), "constitutions": int(g.skeleton.nunique()), "shifts": int(g.shifts.map(len).sum())}
                           for (o, n), g in table.groupby(["origin", "nucleus"])},
               "licences": Counter(table.licence).most_common(), "watched constitutions": len(watched(table.skeleton)),
               "tested": {n: {"lists": int(len(g)), "constitutions": int(g.skeleton.nunique())} for n, g in tests.groupby("nucleus")}, "counts": dict(counts)}
    (root / "prepared.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


MORE = "nmrexp-more"


def more(root: Path, full: Path, known: Path, test_group: Path, jobs: int) -> None:
    """entries-more.parquet: lists of the full NMRexp for structures that CSP5's copy lacks. Its authors left out those with several stereocentres."""
    import pandas as pd

    from app.modules.hose.nmrexp import BLOCK, compounds, left_out

    with open(test_group, encoding="utf-8-sig") as f:
        constitutions, papers = left_out(csv.DictReader(f))
    seen = set(pd.read_parquet(known, columns=["SMILES"]).SMILES.dropna())
    listed = [x for x in compounds(full, papers) if x[0] not in seen]
    counts, entries = Counter({"structures": len(listed)}), []
    with get_context("spawn").Pool(jobs) as pool:
        for found, what in pool.imap(partial(from_paper, without=frozenset(constitutions), origin=MORE), (listed[n:n + BLOCK] for n in range(0, len(listed), BLOCK)), chunksize=8):
            entries += found
            counts.update(what)
    pd.DataFrame(entries, columns=COLUMNS).to_parquet(root / "entries-more.parquet", index=False)
    print(json.dumps(counts, indent=1))


def _skeleton(smiles: str) -> str:
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles)
    return Chem.MolToInchiKey(mol)[:14] if mol else ""


def constitutions(files: list[Path], asked: set[str], jobs: int) -> set[str]:
    """Which of the constitutions asked for are in these files."""
    import pandas as pd
    from pyarrow.parquet import read_schema

    found, smiles = set(), set()
    for file in files:
        if "skeleton" in read_schema(file).names:
            found |= set(pd.read_parquet(file, columns=["skeleton"]).skeleton)
        else:
            smiles |= set(pd.read_parquet(file, columns=["SMILES"]).SMILES.dropna())
    with get_context("spawn").Pool(jobs) as pool:
        found |= set(pool.imap_unordered(_skeleton, sorted(smiles), chunksize=1000))
    return asked & found


def _skeletons(smiles: list[str], wanted: frozenset[tuple[int, ...]]) -> set[str]:
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    found = set()
    for s in smiles:
        if (mol := Chem.MolFromSmiles(s)) and _composition(mol) in wanted:
            found.add(Chem.MolToInchiKey(mol)[:14])
    return found


def _composition(mol) -> tuple[int, ...]:
    elements = Counter(a.GetAtomicNum() for a in mol.GetAtoms())
    return tuple(elements[n] for n in (6, 7, 8, 9, 15, 16, 17, 35))


def in_nmrexp(source: Path, tested: Iterable[str], jobs: int) -> set[str]:
    """Which of these structures' constitutions NMRexp has, in any of its lists: CSP5 may have learned from them."""
    import pandas as pd
    from rdkit import Chem

    wanted = frozenset(_composition(Chem.MolFromSmiles(s)) for s in tested)
    every = pd.read_parquet(source, columns=["SMILES"]).SMILES.dropna().unique().tolist()
    with get_context("spawn").Pool(jobs) as pool:
        return set().union(*pool.imap_unordered(partial(_skeletons, wanted=wanted), (every[n:n + 5000] for n in range(0, len(every), 5000))))
