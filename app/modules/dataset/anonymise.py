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
from app.modules.dataset import jeol, varian
from app.modules.dataset.common import (
    CAS_RE,
    JCAMP_EXT,
    RUN_PATTERN,
    STRUCTURE_EXT,
    Blocked,
    UsageError,
    is_junk,
    label,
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

PUBLIC_COLUMNS = ["id", "experiments", "nuclei", "pulse_programs", "solvent", "proton_mhz", "formats", "sharing"]
NAMED_EXT = STRUCTURE_EXT | {".mnova", ".pdf", ".docx", ".pptx", ".jdx", ".dx", ".jcamp", ".zip", ".nmrium", ".rtf", ".txt", ".jdf", ".fid"}
# Pulse program names such as hmbcgp, hsqcedetgpsisp23 or gHSQCAD: an experiment with the vendors' suffixes only.
PULSE_NAME = re.compile(r"^g?(?:zg|zgpg|cosy|hsqc|hmqc|hmbc|noesy|roesy|tocsy|dipsi|mlev|dept|apt|inad)"
                        r"(?:gp|ad|et|ed|ph|pr|qf|qn|nd|lp|pl|si|sp|dc|dq|mf|pp|ig|fq|fh|\d)*$")
SETTING = re.compile(r"^(?:ns|td|s)\d+$")  # '1H_ns16' in a title is the number of scans, S16.zip a file of nmrXiv
EXPERIMENT_WORD = re.compile(r"zg|noah|crapt|selno|hetero|hetcor|jres|jmod|trosy|inept|rpdlf|h2bc|qmbc|hqqc|dipsi|presat|t1rho|esgp|cosy|hsqc|hmqc|hmbc|noesy|roesy|tocsy|dept|inad|nmr|1h|13c")
# Files that say they hold no measured spectrum; the dataset takes measured ones only.
NOT_MEASURED = re.compile(r"simulated|predicted|calculated", re.I)
# Words of JEOL and Varian experiment names such as single_pulse.ex2 or dqf_cosy_pfg.ex2, which exports carry in their file names.
VENDOR_PULSE = re.compile(r"^(?:1d|g)?(?:single|pulse|singlepulse|singlepulsedec|proton|carbon|auto|pfgz{0,2}|phase|edit|dec|pn|club|"
                          r"dpfgse|difference|acquisition|gradient|shifted|dqf|cosy|hsqc|hmqc|hmbc|noesy|roesy|troesy|tocsy|dept|dipsi|s2pul)"
                          r"(?:ad)?\d*(?:ex2|ex|jxp|j)?$")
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
    names = {n for n in names if len(n) >= 4 and not n.isdigit() and n not in rules["_generic"]
             and not any(p.match(n) for p in (PULSE_NAME, VENDOR_PULSE, SETTING))}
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


def without_programs(names: set[str], programs: str) -> set[str]:
    """The clues without those that only repeat a pulse program, as in titles that name the experiment.

    A file called 'menthol_hsqc' gives the clue 'menthol' too, so a compound in a program's name is still found.
    """
    used = [norm(p) for p in programs.split(";")]
    return {n for n in names if not (EXPERIMENT_WORD.search(n) and any(n in p for p in used))}


def left_out(root: Path, sid: str) -> list[str]:
    """Paths that the import marked as not for the anonymised copy, such as further exports of the same spectrum."""
    path = root / "original" / sid / "source.json"
    return json.loads(path.read_text(encoding="utf-8")).get("left_out", []) if path.is_file() else []


def processed_data(exp: Path, rules: dict, excluded) -> set[str]:
    """Checksums of the processed spectra that build_bruker would keep."""
    return {sha256(p) for p in exp.glob("pdata/*/*") if p.name in rules["bruker_data_files"] and p.is_file()
            and p.stat().st_size and not excluded(p) and not is_tuning_curve(p.parent, rules)}


def build(sid: str, src: Path, dst: Path, work: Path, row: dict, rules: dict,
          fix: dict | None = None, skip: list[str] | None = None) -> tuple[dict, dict, set[str], set[str]]:
    fix = fix or {}
    notes: list[str] = []
    names: set[str] = set()
    cas: set[str] = set()
    seen: dict[str, set[str]] = {}  # processed spectra kept for each raw signal
    copies: dict[str, str] = {}  # where the kept copy of each raw signal came from
    findings: list[str] = []
    bruker_runs: set[str] = set()
    export_runs: list[tuple[str, set[str]]] = []
    exclusions = Exclusions({"exclude": [*fix.get("exclude", []), *(skip or [])]})
    mapping: dict[str, str] = {}
    n_exp = n_jcamp = n_jeol = 0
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
        invented = {p for p in files if NOT_MEASURED.search(p.relative_to(tree).as_posix())}
        mapping |= {shown + p.relative_to(tree).as_posix(): "not a measured spectrum, left out" for p in invented}
        files = [p for p in files if p not in invented]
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
        for procpar in sorted((p for p in files if p.name == "procpar"), key=lambda p: natural(p.relative_to(tree))):
            exp = procpar.parent
            rel = shown + exp.relative_to(tree).as_posix()
            fid = exp / "fid"
            key = sha256(fid) if fid.is_file() and not excluded(fid) else ""
            if key and key in seen:
                mapping[rel] = "duplicate, left out"
            elif key and varian.build_varian(exp, dst / str(n_exp + 1), rules, notes):
                n_exp += 1
                seen[key] = set()
                mapping[rel] = str(n_exp)
            else:
                mapping[rel] = "no raw signal in it, left out"
        for f in sorted((p for p in files if p.suffix.lower() == ".jdf"), key=lambda p: natural(p.relative_to(tree))):
            rel = shown + f.relative_to(tree).as_posix()
            blob = f.read_bytes()
            key = hashlib.sha256(jeol.signal(blob)).hexdigest()
            if key in seen:
                mapping[rel] = "duplicate, left out"
                continue
            seen[key] = set()
            n_jeol += 1
            target = dst / "jeol" / f"{n_jeol}.jdf"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(jeol.clean_jdf(blob, rules, notes))
            mapping[rel] = f"jeol/{n_jeol}.jdf"

    if exclusions.unused():
        raise Blocked(f"{exclusions.unused()} paths to exclude were not found")
    if not n_exp and not n_jcamp and not n_jeol:
        raise Blocked("no Bruker, Varian, JEOL or JCAMP spectrum found")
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
    return report, describe(sid, dst, n_exp, n_jcamp, n_jeol), names, cas


def proton_mhz(nucleus: str, observed: str) -> str:
    """1H frequency of the magnet, from the frequency of the observed nucleus in MHz."""
    ratio = {"1H": 1, "13C": 0.25145020, "15N": 0.10136767, "19F": 0.94094011, "31P": 0.40480742}.get(nucleus)
    try:
        return str(round(float(observed) / ratio)) if ratio else ""
    except ValueError:
        return ""


def describe(sid: str, dst: Path, n_exp: int, n_jcamp: int, n_jeol: int = 0) -> dict:
    nuclei, programs, solvents, mhz = [], [], [], set()
    for acqus in sorted(dst.glob("*/acqus"), key=natural):
        text = read_text(acqus)
        program = parameter(text, "PULPROG")
        twod = (acqus.parent / "acqu2s").exists()
        nuclei.append(parameter(text, "NUC1") + ("-" + parameter(read_text(acqus.parent / "acqu2s"), "NUC1") if twod else ""))
        programs.append(program)
        solvents.append(parameter(text, "SOLVENT"))
        mhz.add(proton_mhz(parameter(text, "NUC1"), parameter(text, "BF1")))
    vendor = [varian.facts(read_text(p)) for p in sorted(dst.glob("*/procpar"), key=natural)]
    n_varian = len(vendor)
    vendor += [jeol.facts(p.read_bytes()) for p in sorted(dst.glob("jeol/*.jdf"), key=natural)]
    for facts in vendor:
        nuclei.append(facts["nuclei"])
        programs.append(facts["program"])
        solvents.append(facts["solvent"])
        mhz |= {facts["mhz"]} - {""}
    for f in sorted(dst.glob("jcamp/*.jdx"), key=natural):
        # labels are compared without spaces, because some programs write .OBSERVENUCLEUS
        head = {label(k): v.strip(" ^") for k, v in re.findall(r"^##([^=\n]+)=(.*)$", f.read_text(encoding="utf-8")[:4000], re.M)}
        for key, target in ((".OBSERVE NUCLEUS", nuclei), (".SOLVENT NAME", solvents), (".PULSE SEQUENCE", programs)):
            target.append(head.get(label(key), ""))
        mhz.add(proton_mhz(head.get(label(".OBSERVE NUCLEUS"), ""), head.get(label(".OBSERVE FREQUENCY"), "")))
    mhz.discard("")

    def join(values):
        return ";".join(dict.fromkeys(v for v in values if v))
    formats = [name for name, count in (("bruker", n_exp - n_varian), ("varian", n_varian), ("jeol", n_jeol), ("jcamp", n_jcamp)) if count]
    return dict(zip(PUBLIC_COLUMNS, [sid, str(n_exp + n_jeol or n_jcamp), join(nuclei), join(programs), join(solvents),
                                     join(sorted(mhz)), ";".join(formats)]))


def values_only(text: str) -> str:
    """The text without parameter names: those come from rules.json, but may look like a compound (ALPHA, DELTAX).

    The rows of a 2D JCAMP file go too: "##PAGE= F1=2162.75" is a frequency, not the sample code F12-16.
    The probe head is left out too. The spectrometer writes it, and some titles name the probe (CPQCI).
    """
    text = re.sub(r"(?m)^##PAGE= *F\d *= *[-+\d.eE]+ *$", "", text)
    text = re.sub(r"(?m)^##\$PROBHD=.*$", "", text)
    return re.sub(r"(?m)^##[^=\n]*=", "", text)


def spectra_in(folder: Path) -> tuple[int, int, int]:
    """How many numbered experiments, JCAMP and JEOL files a clean copy has."""
    return (len(list(folder.glob("*/acqus"))) + len(list(folder.glob("*/procpar"))), len(list(folder.glob("jcamp/*.jdx"))),
            len(list(folder.glob("jeol/*.jdf"))))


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
        ok_place = ok_place or re.fullmatch(r"jcamp/\d+\.jdx|jeol/\d+\.jdf|\d+/(?:fid|procpar)", where)
        if not ok_place:
            found.append(f"{where}: file that the rules do not allow")
            continue
        if path.name in data:
            blob = path.read_bytes().lower()
            for t in {n.encode() for n in long_names} | {c.encode() for c in cas_spellings}:
                if t in blob:
                    found.append(f"{where}: clue inside the signal data")
            continue
        if path.suffix == ".jdf":
            blob = path.read_bytes()
            if jeol.clean_jdf(blob, rules, []) != blob:
                found.append(f"{where}: content that the rules do not allow")
            scan(jeol.text_of(blob), where)
            signal = jeol.signal(blob).lower()
            if any(t in signal for t in {n.encode() for n in long_names} | {c.encode() for c in cas_spellings}):
                found.append(f"{where}: clue inside the signal data")
            continue
        text = path.read_text(encoding="utf-8")
        if path.name == "procpar":
            if varian.clean_procpar(text, rules, []) != text:
                found.append(f"{where}: line that the rules do not allow")
            scan("\n".join(v for _, _, values in varian.parse_procpar(text) for v in values), where)
        elif path.name in params:
            if clean_parameters(text, rules, []) != text:
                found.append(f"{where}: line that the rules do not allow")
            scan(values_only("\n".join(text.splitlines()[5:])), where)
        elif path.name in lists:
            scan(text, where)
        else:
            if clean_jcamp(text, rules, []) != [text]:
                found.append(f"{where}: line that the rules do not allow")
            lines = text.splitlines()
            scan(values_only("\n".join(x for x in lines if x.startswith("##"))), where)
            table = "\n".join(x for x in lines if not x.startswith("##")).lower()
            if any(n in table for n in long_names):
                found.append(f"{where}: clue inside the number table")
    return found


def run(a, rules) -> int:
    root = Path(a.root)
    public_index = root / "anonymised" / "index.csv"
    clean = blocked = current = withheld = held = 0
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
        if a.all and row["anonymised"] == "held":
            held += 1  # there is a reason against a copy; name the id to build one anyway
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
                report, public, names, cas = build(sid, src, out, Path(work), with_first_labels(root, row), rules, fix,
                                                   left_out(root, sid))
                public["sharing"] = row.get("sharing") or ""
                names = without_programs(names, public["pulse_programs"])
                problems = leak_check(out, rules, names, cas)
                if any(n in norm(p) for p in public["pulse_programs"].split(";") for n in names):  # the other columns have fixed words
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
    print(f"{clean} clean, {blocked} blocked, {current} already up to date, {withheld} withheld, {held} on hold (rules version {rules['version']})")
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
            names = without_programs(names, describe(row["id"], folder, *spectra_in(folder))["pulse_programs"])
            problems = leak_check(folder, rules, names, cas)
            if tree_digest(manifest_of(folder)) != row["anonymised_sha256"]:
                problems.append("files differ from those that were checked when it was built")
        checked += 1
        if problems:
            bad += 1
            print(f"{row['id']}  LEAK  " + "; ".join(problems[:5]))
    print(f"{checked} checked, {bad} with problems")
    return 1 if bad else 0
