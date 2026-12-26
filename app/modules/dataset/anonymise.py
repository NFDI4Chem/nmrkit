"""Build copies that do not reveal the compound, and prove it before publishing them."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
from pathlib import Path

from app.modules.dataset.bruker import build_bruker, clean_parameters, is_tuning_curve, parameter
from app.modules.dataset.common import (
    CAS_RE,
    JCAMP_EXT,
    RUN_PATTERN,
    STRUCTURE_EXT,
    Blocked,
    UsageError,
    is_junk,
    manifest_of,
    natural,
    norm,
    read_text,
    sha256,
    tree_digest,
    unpack,
    valid_cas,
)
from app.modules.dataset.corrections import Exclusions, correct_solvent, fingerprint, index_changes, load_corrections
from app.modules.dataset.jcamp import clean_jcamp
from app.modules.dataset.registry import ID_RE, pick, read_csv, update_row, write_csv
from app.modules.dataset.spectra import solvent_findings

PUBLIC_COLUMNS = ["id", "experiments", "nuclei", "pulse_programs", "solvent", "proton_mhz", "formats"]
NAMED_EXT = STRUCTURE_EXT | {".mnova", ".pdf", ".docx", ".pptx", ".jdx", ".dx", ".jcamp", ".zip", ".nmrium", ".rtf", ".txt"}
# Pulse program names such as hmbcgp or hsqcedetgpsisp23: an experiment followed by Bruker's suffixes only.
PULSE_NAME = re.compile(r"^(?:zg|zgpg|cosy|hsqc|hmqc|hmbc|noesy|roesy|tocsy|dipsi|mlev|dept|apt|inad)"
                        r"(?:gp|et|ed|ph|pr|qf|qn|nd|lp|pl|si|sp|dc|dq|mf|pp|ig|fq|fh|\d)*$")
STRUCTURE_RE = re.compile(r"InChI=|V[23]000|M  END|\b[A-Z]{14}-[A-Z]{10}-[A-Z]\b|10\.\d{4,9}/")


def name_variants(name: str) -> set[str]:
    """'(-)-menthol_2216-51-5' gives the whole name, 'menthol' and similar parts."""
    out = {name}
    bare = CAS_RE.sub("", name)
    out.add(bare)
    for part in [bare, *re.split(r"[_+;\s]+", bare)]:
        out.add(part)
        out.add(re.sub(r"^[\d,'()+\-\sRSrsEZ]*-", "", part))  # locants and stereo prefixes
    return out


def clues(folder: Path, row: dict, rules: dict) -> tuple[set[str], set[str]]:
    """Normalised names and CAS numbers known for this sample, from its own files and its index row."""
    raw: set[str] = set()
    for key in ("original_name", "compound_name"):
        raw |= name_variants(row.get(key) or "")
    raw |= {t for t in (row.get("extra_clues") or "").split(";")}
    raw |= {row.get(k) or "" for k in ("smiles", "inchi", "inchikey")}
    cas_text = [row.get("cas") or "", row.get("original_name") or "", row.get("extra_clues") or ""]
    for path in folder.rglob("*"):
        if is_junk(path.name):
            continue
        if path.is_dir():
            if not path.name.isdigit() and path.name != "pdata":
                raw |= name_variants(path.name)
                cas_text.append(path.name)
            continue
        if path.suffix.lower() in NAMED_EXT and path.name not in {"audita.txt", "auditp.txt", "auditc.txt"}:
            raw |= name_variants(path.stem)
            cas_text.append(path.name)
        if path.name in {"title", "orig"}:
            text = read_text(path)
            cas_text.append(text)
            for line in text.splitlines():
                if re.match(r"\s*(AK|Name|ca\.?)\b|.*\{.*\}", line, re.I):
                    continue  # group, person, amount, or the experiment line written by IconNMR
                raw |= name_variants(re.sub(r"^\s*(Code|Probe|Sample|Probennr\.?|CAS)\b[:\s]*", "", line, flags=re.I))
        elif path.name == "acqus":
            # the run folder on the spectrometer, e.g. AV600-0101X01
            m = re.search(r"^\$\$ .*[/\\]([^/\\]+)[/\\]\d+[/\\]acqus", read_text(path), re.M)
            if m:
                raw.add(m.group(1))
    names = {norm(t) for t in raw}
    names = {n for n in names if len(n) >= 4 and not n.isdigit() and n not in rules["_generic"] and not PULSE_NAME.match(n)}
    cas = {"-".join(m.groups()) for t in cas_text for m in CAS_RE.finditer(t)}
    return names, cas


def with_first_labels(root: Path, row: dict) -> dict:
    """The row, with the name and CAS number it was registered under as clues, in case they were corrected since."""
    path = root / "original" / row["id"] / "source.json"
    if not path.is_file():
        return row
    first = json.loads(path.read_text(encoding="utf-8"))
    parts = [row.get("extra_clues") or "", first.get("compound_name") or "", first.get("cas") or ""]
    return {**row, "extra_clues": ";".join(p for p in parts if p)}


def processed_data(exp: Path, rules: dict, excluded) -> set[str]:
    """Checksums of the processed spectra that build_bruker would keep."""
    return {sha256(p) for p in exp.glob("pdata/*/*") if p.name in rules["bruker_data_files"] and p.is_file()
            and p.stat().st_size and not excluded(p) and not is_tuning_curve(p.parent, rules)}


def build(sid: str, src: Path, dst: Path, work: Path, row: dict, rules: dict,
          fix: dict | None = None) -> tuple[dict, dict, set[str], set[str]]:
    fix = fix or {}
    notes: list[str] = []
    names: set[str] = set()
    cas: set[str] = set()
    seen: dict[str, set[str]] = {}  # processed spectra kept for each raw signal
    copies: dict[str, str] = {}  # where the kept copy of each raw signal came from
    findings: list[str] = []
    bruker_runs: set[str] = set()
    export_runs: list[tuple[str, set[str]]] = []
    exclusions = Exclusions(fix)
    mapping: dict[str, str] = {}
    other: set[str] = set()
    n_exp = n_jcamp = 0
    data_names = set(rules["bruker_data_files"])

    for shown, tree in unpack(src, work, notes):
        a, b = clues(tree, row, rules)
        names |= a
        cas |= b

        def excluded(path: Path, shown=shown, tree=tree) -> bool:
            return exclusions(shown + path.relative_to(tree).as_posix())

        # the clues above come from every file, also from those left out here
        files = [p for p in tree.rglob("*") if p.is_file() and not any(is_junk(x) for x in p.relative_to(tree).parts)
                 and not excluded(p)]
        for acqus in sorted((p for p in files if p.name == "acqus"), key=lambda p: natural(p.relative_to(tree))):
            exp = acqus.parent
            rel = shown + (exp.relative_to(tree).as_posix())
            digest = hashlib.sha256()
            # the same raw signal is one experiment, however often it was processed
            raw = [exp / n for n in ("fid", "ser") if (exp / n).is_file() and (exp / n).stat().st_size and not excluded(exp / n)]
            for f in raw or sorted(p for p in exp.rglob("*") if p.is_file() and p.name in data_names and not excluded(p)):
                digest.update(f"{f.name}{sha256(f)}".encode())
            bruker_runs |= set(re.findall(RUN_PATTERN, read_text(acqus)))
            processed = processed_data(exp, rules, excluded)
            key = digest.hexdigest()
            if key in seen:
                kept = copies.get(key)
                if processed and kept and not seen[key]:
                    # the first copy was never processed, so this one takes its place
                    shutil.rmtree(dst / mapping[kept])
                    build_bruker(exp, dst / mapping[kept], rules, notes, excluded)
                    mapping[rel], mapping[kept] = mapping[kept], "duplicate without a processed spectrum, left out"
                    seen[key], copies[key] = processed, rel
                    continue
                mapping[rel] = "duplicate, left out"
                if not processed <= seen[key]:
                    mapping[rel] += "; its processed spectrum is different"
                    findings.append("one raw signal has different processed spectra, only the first is kept")
                continue
            seen[key] = processed
            if build_bruker(exp, dst / str(n_exp + 1), rules, notes, excluded):
                n_exp += 1
                mapping[rel] = str(n_exp)
                copies[key] = rel
            else:
                mapping[rel] = "no spectrum in it, left out"
        for f in sorted((p for p in files if p.suffix.lower() in JCAMP_EXT), key=lambda p: natural(p.relative_to(tree))):
            made = []
            text = read_text(f)
            for doc in clean_jcamp(text, rules, notes):
                key = hashlib.sha256(doc.encode()).hexdigest()
                if key in seen:
                    continue
                seen[key] = set()
                n_jcamp += 1
                target = dst / "jcamp" / f"{n_jcamp}.jdx"
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(doc, encoding="utf-8")
                made.append(f"jcamp/{n_jcamp}.jdx")
            if made:
                export_runs.append((", ".join(made), set(re.findall(RUN_PATTERN, text))))
            mapping[shown + f.relative_to(tree).as_posix()] = ", ".join(made) or "no new spectrum in it, left out"
        other |= {"JEOL .jdf" for p in files if p.suffix.lower() == ".jdf"}
        other |= {"Varian/Agilent" for p in files if p.name == "procpar"}

    if exclusions.unused():
        raise Blocked(f"{exclusions.unused()} paths to exclude were not found")
    if other:
        raise Blocked(f"format not supported yet: {', '.join(sorted(other))}")
    if not n_exp and not n_jcamp:
        raise Blocked("no Bruker or JCAMP spectrum found")
    for made, runs in export_runs:
        if runs and bruker_runs and not runs & bruker_runs:
            findings.append(f"{made} comes from another run than the Bruker data")
    moved = correct_solvent(dst, fix, rules, notes)
    findings += solvent_findings(dst)
    report = {"rules_version": rules["version"], "experiments": mapping, "notes": sorted(set(notes)),
              "findings": list(dict.fromkeys(findings))}
    if fix:
        report["corrections"] = fix
    if moved:
        report["reference_moved_ppm"] = moved
    return report, describe(sid, dst, n_exp, n_jcamp), names, cas


def describe(sid: str, dst: Path, n_exp: int, n_jcamp: int) -> dict:
    nuclei, programs, solvents, mhz = [], [], [], set()
    for acqus in sorted(dst.glob("*/acqus"), key=natural):
        text = read_text(acqus)
        program = parameter(text, "PULPROG")
        twod = (acqus.parent / "acqu2s").exists()
        nuclei.append(parameter(text, "NUC1") + ("-" + parameter(read_text(acqus.parent / "acqu2s"), "NUC1") if twod else ""))
        programs.append(program)
        solvents.append(parameter(text, "SOLVENT"))
        try:  # every Bruker channel is stored in MHz; 1H frequency from the ratio of the observed nucleus
            ratio = {"1H": 1, "13C": 0.25145020, "15N": 0.10136767, "19F": 0.94094011, "31P": 0.40480742}[parameter(text, "NUC1")]
            mhz.add(str(round(float(parameter(text, "BF1")) / ratio)))
        except (KeyError, ValueError):
            pass
    for f in sorted(dst.glob("jcamp/*.jdx"), key=natural):
        head = f.read_text(encoding="utf-8")[:4000]
        for key, target in ((".OBSERVE NUCLEUS", nuclei), (".SOLVENT NAME", solvents), (".PULSE SEQUENCE", programs)):
            m = re.search(rf"^##{re.escape(key)}= *\^?(.*)$", head, re.M)
            if m and not n_exp:
                target.append(m.group(1))

    def join(values):
        return ";".join(dict.fromkeys(v for v in values if v))
    formats = (["bruker"] if n_exp else []) + (["jcamp"] if n_jcamp else [])
    return dict(zip(PUBLIC_COLUMNS, [sid, str(n_exp or n_jcamp), join(nuclei), join(programs), join(solvents),
                                     join(sorted(mhz)), ";".join(formats)]))


def leak_check(dst: Path, rules: dict, names: set[str], cas: set[str]) -> list[str]:
    """Every reason not to publish the folder. Never prints the clue itself, only where it is."""
    found: list[str] = []
    data = set(rules["bruker_data_files"])
    params = set(rules["bruker_parameter_files"])
    lists = set(rules["bruker_number_lists"])
    long_names = {n for n in names if len(n) >= 8}
    cas_spellings = {s for c in cas for s in (c, c.replace("-", "_"))}

    def scan(text: str, where: str) -> None:
        if any(valid_cas(m) for m in CAS_RE.finditer(text)):
            found.append(f"{where}: CAS number")
        if any(c in text for c in cas_spellings):
            found.append(f"{where}: CAS number of the sample")
        if STRUCTURE_RE.search(text):
            found.append(f"{where}: structure, InChI or DOI")
        for line in text.splitlines():
            flat = norm(line)
            if any(n in flat for n in names):
                found.append(f"{where}: name or run code of the sample")
                break

    for path in sorted(p for p in dst.rglob("*") if p.is_symlink() or not p.is_dir()):
        rel = path.relative_to(dst)
        where = rel.as_posix()
        if path.is_symlink():
            found.append(f"{where}: link")
            continue
        ok_place = re.fullmatch(r"\d+(/pdata/\d+)?/[^/]+", where) and path.name in data | params | lists
        ok_place = ok_place or re.fullmatch(r"jcamp/\d+\.jdx", where)
        if not ok_place:
            found.append(f"{where}: file that the rules do not allow")
            continue
        if path.name in data:
            blob = path.read_bytes().lower()
            for t in {n.encode() for n in long_names} | {c.encode() for c in cas_spellings}:
                if t in blob:
                    found.append(f"{where}: clue inside the signal data")
            continue
        text = path.read_text(encoding="utf-8")
        if path.name in params:
            if clean_parameters(text, rules, []) != text:
                found.append(f"{where}: line that the rules do not allow")
            scan("\n".join(text.splitlines()[5:]), where)
        elif path.name in lists:
            scan(text, where)
        else:
            if clean_jcamp(text, rules, []) != [text]:
                found.append(f"{where}: line that the rules do not allow")
            lines = text.splitlines()
            scan("\n".join(x for x in lines if x.startswith("##")), where)
            table = "\n".join(x for x in lines if not x.startswith("##")).lower()
            if any(n in table for n in long_names):
                found.append(f"{where}: clue inside the number table")
    return found


def run(a, rules) -> int:
    root = Path(a.root)
    public_index = root / "anonymised" / "index.csv"
    clean = blocked = current = withheld = 0
    rows = read_csv(root / "original" / "index.csv")
    corrections = load_corrections(root, {r["id"] for r in rows}, rules)
    for row in pick(rows, a):
        sid = row["id"]
        if not ID_RE.match(sid):
            raise UsageError(f"index.csv holds a malformed id: {sid!r}")
        final = root / "anonymised" / sid
        fix = corrections.get(sid, {})
        if "withhold" in fix:
            withhold(root, sid, fix, rules)
            withheld += 1
            continue
        if final.is_dir() and row["anonymised"] == "clean" and row["rules_version"] == rules["version"] \
                and (row.get("corrections") or "") == fingerprint(fix) and not a.force:
            current += 1
            continue
        row.update(index_changes(fix))
        update_row(root, sid, corrections=fingerprint(fix), **index_changes(fix))
        src = root / "original" / sid / "files"
        if not src.is_dir():
            src = Path(row["source_path"])
        (root / "anonymised").mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="nmr-") as work, \
                tempfile.TemporaryDirectory(prefix=".building-", dir=root / "anonymised") as staging:
            out = Path(staging) / sid
            report: dict = {"rules_version": rules["version"]}
            public = None
            try:
                if not src.is_dir():
                    raise Blocked("source folder not found")
                report, public, names, cas = build(sid, src, out, Path(work), with_first_labels(root, row), rules, fix)
                problems = leak_check(out, rules, names, cas)
                if any(n in norm(" ".join(public.values())) for n in names):
                    problems.append("index row: name of the sample")
            except Blocked as e:
                problems = [str(e)]
            except (OSError, ValueError) as e:
                problems = [f"could not be processed: {type(e).__name__}"]
            if final.is_dir():
                shutil.rmtree(final)  # made by an earlier run
            if not problems:
                os.replace(out, final)
        report["result"] = problems or "clean"
        output = "" if problems else tree_digest(manifest_of(final))
        report["anonymised_sha256"] = output
        home = root / "original" / sid
        home.mkdir(parents=True, exist_ok=True)
        (home / "anonymise-report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
        others = [r for r in read_csv(public_index) if r["id"] != sid]
        if a.with_formula and public:
            public["formula"] = row.get("formula", "")
        write_csv(public_index, sorted(others + ([public] if public and not problems else []), key=lambda r: r["id"]), PUBLIC_COLUMNS)
        update_row(root, sid, anonymised="blocked" if problems else "clean", rules_version=rules["version"],
                   anonymised_sha256=output, findings="; ".join(report.get("findings", [])))
        if problems:
            blocked += 1
            print(f"{sid}  BLOCKED  " + "; ".join(problems[:5]))
        else:
            clean += 1
            print(f"{sid}  clean    {public['experiments']} experiments" + (f"  ({'; '.join(report['notes'])})" if report["notes"] else ""))
        if report.get("findings"):
            print(f"{sid}  LOOK AT  " + "; ".join(report["findings"]))
    print(f"{clean} clean, {blocked} blocked, {current} already up to date, {withheld} withheld (rules version {rules['version']})")
    return 1 if blocked else 0


def withhold(root: Path, sid: str, fix: dict, rules: dict) -> None:
    """Take a sample out of anonymised/. Its original stays."""
    public_index = root / "anonymised" / "index.csv"
    if (root / "anonymised" / sid).is_dir():
        shutil.rmtree(root / "anonymised" / sid)
    write_csv(public_index, [r for r in read_csv(public_index) if r["id"] != sid], PUBLIC_COLUMNS)
    (root / "original" / sid / "anonymise-report.json").write_text(json.dumps(
        {"rules_version": rules["version"], "corrections": fix, "result": "withheld", "anonymised_sha256": ""},
        indent=1, ensure_ascii=False), encoding="utf-8")
    update_row(root, sid, **{**index_changes(fix), "anonymised": "withheld", "rules_version": rules["version"],
                             "corrections": fingerprint(fix), "anonymised_sha256": "", "findings": ""})
    print(f"{sid}  withheld")


def check(a, rules) -> int:
    root = Path(a.root)
    bad = checked = 0
    rows = read_csv(root / "original" / "index.csv")
    if a.all:
        rows = [r for r in rows if r["anonymised"] == "clean"]
        listed = {r["id"] for r in rows}
        for p in (root / "anonymised").iterdir() if (root / "anonymised").is_dir() else []:
            if p.name != "index.csv" and p.name not in listed:
                bad += 1
                print(f"anonymised/{p.name}  LEAK  not listed as clean in original/index.csv")
    for row in pick(rows, a):
        folder = root / "anonymised" / row["id"]
        src = root / "original" / row["id"] / "files"
        src = src if src.is_dir() else Path(row["source_path"])
        if not folder.is_dir() or not src.is_dir():
            problems = ["anonymised copy or original folder is missing"]
        else:
            with tempfile.TemporaryDirectory(prefix="nmr-") as work:
                names, cas = set(), set()
                for _, tree in unpack(src, Path(work), []):
                    n, c = clues(tree, with_first_labels(root, row), rules)
                    names |= n
                    cas |= c
            problems = leak_check(folder, rules, names, cas)
            if tree_digest(manifest_of(folder)) != row["anonymised_sha256"]:
                problems.append("files differ from those that were checked when it was built")
        checked += 1
        if problems:
            bad += 1
            print(f"{row['id']}  LEAK  " + "; ".join(problems[:5]))
    print(f"{checked} checked, {bad} with problems")
    return 1 if bad else 0
