"""The id reference table, and the evidence for each compound name and CAS number."""

from __future__ import annotations

import contextlib
import csv
import datetime as dt
import json
import os
import re
import secrets
import shutil
import sys
import tempfile
from pathlib import Path

from app.modules.dataset.common import (
    CAS_RE,
    JCAMP_EXT,
    STRUCTURE_EXT,
    UsageError,
    files_of,
    manifest_of,
    norm,
    read_text,
    title_lines,
    tree_digest,
    unpack,
    valid_cas,
)

ID_ALPHABET = "23456789ABCDEFGHJKMNPQRSTVWXYZ"  # no 0/O, 1/I/L, U
ID_RE = re.compile(rf"^N[{ID_ALPHABET}]{{8}}$")
INDEX_COLUMNS = [
    "id", "source", "source_path", "original_name", "compound_name", "cas", "formula", "smiles",
    "inchi", "inchikey", "extra_clues", "review", "licence", "split", "added", "content_sha256",
    "anonymised", "rules_version", "corrections", "anonymised_sha256", "findings", "note",
    "credit", "doi", "version", "sharing",
]
MAX_TITLE = 300
EVIDENCE_COLUMNS = ["id", "kind", "value", "check", "count", "found_in"]


@contextlib.contextmanager
def index_lock(root: Path):
    (root / "original").mkdir(parents=True, exist_ok=True)
    lock = root / "original" / ".index.lock"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL)
    except FileExistsError:
        raise UsageError(f"Another run is writing the index. If none is, delete {lock}")
    try:
        yield
    finally:
        os.close(fd)
        lock.unlink()


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    """Replace the file in one step. Columns added by hand are kept."""
    extra = [k for r in rows for k in r if k and k not in columns]
    columns = columns + list(dict.fromkeys(extra))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="", encoding="utf-8-sig") as f:  # the mark lets Excel read umlauts
        w = csv.DictWriter(f, columns, extrasaction="ignore", restval="")
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def update_row(root: Path, sid: str, **changes: str) -> None:
    """Change one row, reading the file afresh so that other rows are never lost."""
    path = root / "original" / "index.csv"
    with index_lock(root):
        rows = read_csv(path)
        for r in rows:
            if r["id"] == sid:
                r.update(changes)
        write_csv(path, rows, INDEX_COLUMNS)


def new_id(taken: set[str]) -> str:
    while True:
        sid = "N" + "".join(secrets.choice(ID_ALPHABET) for _ in range(8))
        if sid not in taken:
            return sid


def evidence(sid: str, folder: Path, trees: list[tuple[str, Path]], stated: dict | None = None) -> tuple[list[dict], str]:
    """Every compound name and CAS number found, with the files that say so, and what needs a look.

    `stated` is what the source itself says about the sample. The folder then has no meaningful name,
    and titles are free text, so they are recorded whole and not compared.
    """
    found: dict[tuple[str, str], list[str]] = {}

    def note(kind: str, value: str, where: str) -> None:
        if value.strip():
            found.setdefault((kind, value.strip()), []).append(where)

    def note_cas(text: str, where: str) -> None:
        for c in dict.fromkeys("-".join(m.groups()) for m in CAS_RE.finditer(text)):
            # file names of a stated sample are run numbers such as M26_21_1, not a CAS number with underscores
            if stated is None or c in text:
                note("cas", c, where)

    if stated is None:
        note("folder name", CAS_RE.sub("", folder.name).strip("_ "), "folder name")
        note_cas(folder.name, "folder name")
    else:
        note("name", stated.get("name") or "", "source metadata")
        for clue in (stated.get("clues") or "").split(";"):
            note("name", clue, "source metadata")
        note_cas(stated.get("cas") or "", "source metadata")
    for shown, tree in trees:
        for f in files_of(tree):
            where = shown + f.relative_to(tree).as_posix()
            if f.name in {"title", "orig"}:
                text = read_text(f)
            elif f.suffix.lower() in JCAMP_EXT:
                text = "\n".join(re.findall(r"^##TITLE=(.*(?:\n(?!##).*)*)", read_text(f), re.M))
            elif f.suffix.lower() in STRUCTURE_EXT | {".mnova", ".pdf"}:
                note("file name", CAS_RE.sub("", f.stem).strip("_ "), where)
                note_cas(f.stem, where)
                continue
            else:
                continue
            names = title_lines(text)
            if stated is not None and not names:
                names = [" ".join(text.split())[:MAX_TITLE]]
            for name in names:
                note("title", name, where)
            note_cas(text, where)

    rows, good, bad = [], [], []
    for (kind, value), places in sorted(found.items()):
        check = ""
        if kind == "cas":
            ok = valid_cas(CAS_RE.fullmatch(value))
            check = "valid" if ok else "check digit wrong"
            (good if ok else bad).append(value)
        rows.append(dict(zip(EVIDENCE_COLUMNS, [sid, kind, value, check, str(len(places)), "; ".join(places)])))
    review = []
    if len(good) > 1:
        review.append("several CAS numbers: " + ", ".join(good))
    if bad:
        review.append("CAS check digit wrong: " + ", ".join(bad))
    if stated is not None:
        return rows, "; ".join(review)
    if not good:
        review.append("no valid CAS number")
    main = norm(CAS_RE.sub("", folder.name))
    differ = [v for k, v in found if k == "title" and norm(v) not in main and main not in norm(v)]
    if differ:
        review.append("title differs from folder name: " + ", ".join(sorted(set(differ))[:5]))
    return rows, "; ".join(review)


def structure_columns(folders: list[Path]) -> tuple[dict, int]:
    """Formula, SMILES, InChI and InChIKey from the sample's own structure file, if RDKit is installed."""
    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    except ImportError:
        return {}, 0
    RDLogger.DisableLog("rdApp.*")
    found = {}
    for f in (p for folder in folders for p in files_of(folder) if p.suffix.lower() in {".mol", ".sdf"}):
        mol = Chem.MolFromMolBlock(read_text(f).split("M  END")[0] + "M  END\n")
        if mol is not None and mol.GetNumAtoms():
            found[Chem.MolToInchiKey(mol)] = {
                "formula": CalcMolFormula(mol), "smiles": Chem.MolToSmiles(mol),
                "inchi": Chem.MolToInchi(mol), "inchikey": Chem.MolToInchiKey(mol)}
    return (next(iter(found.values())) if len(found) == 1 else {}), len(found)


def register(root: Path, src: Path, source: str, source_path: str, facts: dict | None = None,
             stated: bool = False, sid: str = "", copy: bool = True, left_out: list[str] | None = None) -> tuple[str, str]:
    """Give one sample folder an id and store it. Returns the id and what happened: added, known or changed.

    `facts` are index columns known beforehand. With `stated`, they come from the source's own metadata
    and win over what is found in the files; otherwise the folder name names the compound. Paths in
    `left_out` are stored with the original, but never get into the anonymised copy.
    """
    facts = {k: v for k, v in (facts or {}).items() if v}
    index = root / "original" / "index.csv"
    evidence_csv = root / "original" / "evidence.csv"
    manifest = manifest_of(src)
    digest = tree_digest(manifest)
    with index_lock(root):
        rows = read_csv(index)
        old = next((r for r in rows if r["source"] == source and r["source_path"] == source_path), None)
        if old and old["content_sha256"] != digest:
            return old["id"], "changed"
        old = old or next((r for r in rows if r["content_sha256"] == digest), None)
        if old:
            return old["id"], "known"
        sid = sid or new_id({r["id"] for r in rows})
        metadata = {"name": facts.get("compound_name"), "clues": facts.get("extra_clues"), "cas": facts.get("cas")}
        with tempfile.TemporaryDirectory(prefix="nmr-") as work:
            trees = unpack(src, Path(work), [])
            proof, found = evidence(sid, src, trees, metadata if stated else None)
            structure, different = structure_columns([t for _, t in trees])
        review = [facts.pop("review", ""), found]
        if different > 1:
            review.append(f"{different} different structures in the folder")
        known = facts.get("inchikey")
        if stated and known and structure and structure["inchikey"][:14] not in known:
            review.append("the structure file shows another compound than the source's metadata")
        cas = [f for f in proof if f["kind"] == "cas" and f["check"] == "valid"]
        # the folder name wins; otherwise the number seen most often
        cas.sort(key=lambda f: ("folder name" not in f["found_in"], -int(f["count"]), f["value"]))
        row = dict.fromkeys(INDEX_COLUMNS, "")
        row.update(id=sid, source=source, source_path=source_path, original_name=src.name,
                   compound_name=CAS_RE.sub("", src.name).strip("_ "),
                   cas=cas[0]["value"] if cas else "", added=dt.date.today().isoformat(),
                   content_sha256=digest, review="; ".join(x for x in review if x))
        if not (stated and known):
            row.update(structure)
        row.update(facts)
        home = root / "original" / sid
        home.mkdir(parents=True)
        if copy:
            shutil.copytree(src, home / "files")
        (home / "source.json").write_text(json.dumps(
            {**{k: row[k] for k in ("id", "source", "source_path", "original_name", "compound_name", "cas", "added",
                                    "content_sha256")},
             **{k: row[k] for k in ("licence", "credit", "doi", "version") if row[k]},
             **({"left_out": left_out} if left_out else {}),
             "copied": copy, "evidence": proof, "sha256": manifest},
            indent=1, ensure_ascii=False), encoding="utf-8")
        write_csv(evidence_csv, read_csv(evidence_csv) + proof, EVIDENCE_COLUMNS)
        write_csv(index, rows + [row], INDEX_COLUMNS)
    return sid, "added, needs review" if row["review"] else "added"


def add(a, rules) -> int:
    messages = {"changed": "CHANGED: the files differ from those registered under this id; nothing was updated",
                "known": "same files are already registered", "added": "added", "added, needs review": "added  (needs review)"}
    code = 0
    for folder in a.folders:
        src = Path(folder).resolve()
        if not src.is_dir():
            print(f"not a folder: {folder}", file=sys.stderr)
            code = 2
            continue
        facts = {"compound_name": a.name, "cas": a.cas, "licence": a.licence, "extra_clues": a.clues}
        sid, result = register(Path(a.root), src, a.source, a.source_path or str(src), facts, copy=not a.no_copy)
        if result == "changed":
            code = code or 1
        print(f"{sid}  {messages[result]}")
    return code


def pick(rows: list[dict], a) -> list[dict]:
    if a.all:
        return rows
    known = {r["id"]: r for r in rows}
    missing = [i for i in a.ids if i not in known]
    if missing or not a.ids:
        raise UsageError(f"unknown id: {', '.join(missing)}" if missing else "give one or more ids, or --all")
    return [known[i] for i in a.ids]


def show(a, rules) -> int:
    for r in read_csv(Path(a.root) / "original" / "index.csv"):
        print(f"{r['id']}  {r['anonymised'] or 'not run':8}  {r['cas']:12}  {r['original_name']}")
    return 0
