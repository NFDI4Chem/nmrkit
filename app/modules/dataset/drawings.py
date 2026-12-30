"""Name samples by the structures that authors draw next to the spectra in their supporting information.

Many supporting information files show a page for each spectrum with the compound's number and its structure, but no
name. DECIMER reads these drawings. It makes mistakes, mostly with abbreviations such as Ph, and a page may show another
compound, so a structure is only taken if all of this holds:

- the page names no other compound number, and shows one structure;
- DECIMER reads the same structure from the drawing at two sizes;
- the molecular formula printed with the number fits and the spectra do not speak against it; or, where no formula is
  printed, DECIMER's confidence is at least 0.8 and the spectra fit;
- no other number of the paper has the same structure.

  read    picks the pages, reads the drawings and keeps the answers in the cache; a stopped run goes on
  accept  applies the rules, compares with the spectra and writes the structures to the bucket

`accept --suggested TABLE` applies the same rules to structures from elsewhere, such as MestReNova documents.

--known reads samples whose structure is known already, and `accept --known` then says how many are right.
Reading needs decimer and decimer-segmentation, and pdftotext and pdftoppm (poppler-utils). Comparing with the spectra
needs the module quickcheck and Java.
"""

from __future__ import annotations

import collections
import csv
import dataclasses
import hashlib
import json
import random
import re
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from app.modules.dataset import labels
from app.modules.dataset.common import UsageError
from app.modules.dataset.importer import EVIDENCE, ORIGINAL, PUBLIC
from app.modules.dataset.match import suited, update
from app.modules.dataset.registry import EVIDENCE_COLUMNS, INDEX_COLUMNS, write_csv
from app.modules.dataset.sources import load_source
from app.modules.dataset.sources.acs import Acs, download, label_of
from app.modules.dataset.storage import connect
from app.modules.dataset.tables import merge_table, read_table

READ_FROM_DRAWING = "structure read from a drawing in the supporting information"
READ_FROM_DOCUMENT = "structure read from a MestReNova document of the sample"
SIZES = (170, 250)  # dots per inch at which a page is read
SMALLEST_DRAWING = 35  # dots
MOST_DRAWINGS = 5  # on a page; more are schemes
LONGEST = 300  # characters; DECIMER repeats itself where it sees no structure
MOST_WORDS = 120  # on a page; more is text and not a spectrum
SURE = 0.8
MARGIN = 6
ORGANIC = {1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 34, 35, 53}
# DECIMER takes these abbreviations for metals. The rules above still have to confirm what is put in
MISREAD = {"[Pb]": "C8=CC=CC=C8", "[Tl]": "S(=O)(=O)C8=CC=C(C)C=C8"}
LETTERED = re.compile(r"(?<![\w.,-])S?-?\d{1,3}[a-z]{1,3}(?![\w-])")
PLAIN = re.compile(r"(?:[Cc]ompound|\bof|\() ?(S?\d{1,3})(?![\w.])")
NO_NUMBER_OF_COMPOUND = re.compile(r"\d+(?:[dstmh]|ppm|mm|cm|nm|ms|min|sec|mg|ml)")  # multiplets and units


@dataclasses.dataclass
class Reading:
    """What DECIMER saw on the page of a sample."""

    id: str
    label: str
    file: str  # Figshare's number of the PDF file
    page: int
    drawings: list[tuple[str, str, float]]  # SMILES at both sizes and the lower confidence; the second is empty where it could not help
    formulas: list[str]  # printed on the page or with the number


# --- pages --------------------------------------------------------------------------------------------------------

def own_pages(pages: list[str], wanted: set[str]) -> dict[str, int]:
    """Number to the page that shows a spectrum and names no other compound. `pages` holds the text of each."""
    found: dict[str, list[tuple[bool, int, int]]] = {}
    for n, text in enumerate(pages):
        words = len(re.findall(r"[a-z]{4,}", text))
        if words > MOST_WORDS or not re.search(r"NMR|MHz|ppm|f1", text):
            continue
        named = {x for x in LETTERED.findall(text) if x in wanted or not NO_NUMBER_OF_COMPOUND.fullmatch(x)}
        named |= set(PLAIN.findall(text)) if not named else set(PLAIN.findall(text)) & wanted
        if len(named) == 1 and (number := named.pop()) in wanted:
            axis = len(re.findall(r"(?<![\d.])-?\d{1,3}(?:\.\d)?(?![\d.])", text)) >= 12
            found.setdefault(number, []).append((not axis, words, n))
    return {number: min(places)[2] for number, places in found.items()}


def page_texts(pdf: Path) -> list[str]:
    done = subprocess.run(["pdftotext", "-enc", "UTF-8", str(pdf), "-"], capture_output=True, timeout=300, check=False)
    return labels.plain(done.stdout.decode("utf-8", "replace")).split("\f")


def picture(pdf: Path, page: int, dots: int, folder: Path) -> Path:
    target = folder / f"{pdf.stem}-{page}-{dots}"
    subprocess.run(["pdftoppm", "-r", str(dots), "-f", str(page + 1), "-l", str(page + 1), "-singlefile", "-png", str(pdf), str(target)],
                   capture_output=True, timeout=120, check=True)
    return target.with_suffix(".png")


# --- reading ------------------------------------------------------------------------------------------------------

def molecule(smiles: str):
    """The molecule in an answer of DECIMER; None if there is no structure, False if it cannot be right."""
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    for wrong, right in MISREAD.items():
        smiles = smiles.replace(wrong, right)
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumHeavyAtoms() < labels.SMALLEST + 2:
        return None
    odd = any(a.GetAtomicNum() not in ORGANIC or a.GetIsotope() or a.GetNumRadicalElectrons() for a in mol.GetAtoms())
    return False if odd or "." in smiles else mol


def skeletons(answers: list[str]) -> set[str]:
    """The different structures among answers, without stereochemistry. An impossible one counts as different."""
    from rdkit import Chem

    mols = [m for m in map(molecule, answers) if m is not None]
    return {Chem.MolToInchiKey(m)[:14] if m else "odd" for m in mols}


def promising(smiles: str, confidence: float, formulas: list[str]) -> str:
    """Why a structure cannot be accepted, or nothing."""
    structure = labels.facts(molecule(smiles) or None)
    if not structure:
        return "the drawing cannot be read"
    if formulas:
        return "" if labels.fits(structure["formula"], formulas) else "does not fit the formula"
    return "" if confidence >= SURE else "not sure enough"


def read_page(pdf: Path, page: int, folder: Path, formulas: list[str]) -> list[tuple[str, str, float]]:
    """The drawings on a page. The second size is only read if the first shows one structure, which may be accepted."""
    try:
        import cv2
        from DECIMER import predict_SMILES
        from decimer_segmentation import segment_chemical_structures
    except ImportError as e:
        raise UsageError("reading drawings needs DECIMER: pip install decimer decimer-segmentation") from e

    def read(image) -> tuple[str, float]:
        smiles, parts = predict_SMILES(image, confidence=True)
        return smiles, float(min((c for _, c in parts), default=0))

    small = cv2.imread(str(picture(pdf, page, SIZES[0], folder)))
    drawings, boxes = segment_chemical_structures(small, expand=True, return_bboxes=True)
    found, seen = [], set()
    for image, box in list(zip(drawings, boxes))[:MOST_DRAWINGS]:
        if min(image.shape[:2]) < SMALLEST_DRAWING:
            continue
        smiles, confidence = read(image)
        if len(smiles) <= LONGEST and molecule(smiles) is not None:
            found.append((smiles, confidence, box))
        # another drawing cannot save a page with an impossible structure, or one that does not fit the formula
        seen = skeletons([s for s, _, _ in found])
        if len(seen) > 1 or "odd" in seen or seen and formulas and promising(*found[-1][:2], formulas):
            break
    answer = [(s, "", c) for s, c, _ in found]
    n = max(range(len(found)), key=lambda i: found[i][1], default=0)
    if len(seen) == 1 and not promising(*found[n][:2], formulas):
        large = cv2.imread(str(picture(pdf, page, SIZES[1], folder)))
        top, left, bottom, right = (int(v) for v in found[n][2])
        scale = SIZES[1] / SIZES[0]
        again = large[max(0, int((top - MARGIN) * scale)):int((bottom + MARGIN) * scale), max(0, int((left - MARGIN) * scale)):int((right + MARGIN) * scale)]
        smiles, confidence = read(again)
        answer[n] = (found[n][0], smiles, min(found[n][1], confidence))
    return answer


def number_of(row: dict, known: bool) -> str:
    """The compound number to look for, or nothing."""
    label = label_of(row, known)
    return label if re.fullmatch(r"S?-?\d{1,3}[a-z]{0,3}", label) else ""


def samples_of(s3, a, source: Acs) -> dict[str, list[dict]]:
    """Paper to its samples that are to be read."""
    papers: dict[str, list[dict]] = {}
    for row in read_table(s3, a.bucket, ORIGINAL)[0]:
        if row["source"] != source.name or a.papers and row["doi"] not in a.papers or not number_of(row, a.known):
            continue
        sure = row["inchikey"] and labels.NO_FORMULA not in row["review"] and READ_FROM_DRAWING not in row["review"]
        if sure if a.known else not row["inchikey"]:
            papers.setdefault(row["doi"], []).append(row)
    if a.known:
        chosen = random.Random(1).sample(sorted(papers), len(papers))
        papers = {doi: random.Random(doi).sample(papers[doi], min(3, len(papers[doi]))) for doi in chosen}
    return papers


def place(source: Acs, a, doi: str) -> Path:
    folder = source.notes / ("drawings-known" if a.known else "drawings")
    folder.mkdir(exist_ok=True)
    return folder / (re.sub(r"[^\w.-]", "_", doi) + ".json")


def fetch(source: Acs, doi: str, folder: Path) -> list[Path]:
    """The PDF files of a paper's supporting information."""
    files = [f for i in source.search(f":resource_doi: {doi}") for f in source.item(i)["files"] if f["name"].lower().endswith(".pdf")]
    return [download(f, folder / f"{f['id']}.pdf") for f in files]


def keep(target: Path, readings: list[Reading]) -> None:
    waiting = target.with_suffix(".tmp")
    waiting.write_text(json.dumps([dataclasses.asdict(r) for r in readings]), encoding="utf-8")
    waiting.rename(target)


def read(a, rules, s3=None, source: Acs | None = None, reader=read_page) -> int:
    s3 = s3 or connect()
    source = source or load_source(a.source, a.cache)
    part, parts = (int(x) for x in a.part.split("/"))
    todo = [(doi, rows) for doi, rows in samples_of(s3, a, source).items() if not place(source, a, doi).is_file()
            and int(hashlib.md5(doi.encode()).hexdigest(), 16) % parts == part - 1][:a.limit]
    print(f"{len(todo)} papers to read", flush=True)
    end = time.monotonic() + 60 * a.minutes if a.minutes else float("inf")
    failed = 0
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(1) as ahead:
        def prepare(n: int):
            folder = Path(work) / str(n)
            folder.mkdir()
            return folder, [(pdf, page_texts(pdf)) for pdf in fetch(source, todo[n][0], folder)]

        waiting = ahead.submit(prepare, 0) if todo else None
        for n, (doi, rows) in enumerate(todo):
            job, waiting = waiting, ahead.submit(prepare, n + 1) if n + 1 < len(todo) else None
            try:
                folder, files = job.result()
                numbers: dict[str, list[str]] = {}
                for row in rows:
                    numbers.setdefault(number_of(row, a.known), []).append(row["id"])
                pages = {x: (pdf, p, labels.formulas_in(texts[p])) for pdf, texts in reversed(files) for x, p in own_pages(texts, set(numbers)).items()}
                keys = {x: labels.number_key(x) for x in pages}
                printed = labels.mentions("\f\n".join(t for _, texts in files for t in texts), set(keys.values()))
                target = place(source, a, doi)
                begun = target.with_suffix(".begun")  # what an earlier run read before it stopped
                readings = [Reading(**r) for r in json.loads(begun.read_text(encoding="utf-8"))] if begun.is_file() else []
                before = {r.label for r in readings}
                for x, (pdf, page, formulas) in pages.items():
                    if x in before:
                        continue
                    if time.monotonic() > end:
                        print(f"{doi}  time is up after {len(readings)} samples", flush=True)
                        return 1 if failed else 0
                    formulas = list(dict.fromkeys(formulas + [f for m in printed.get(keys[x], []) for f in labels.own_formulas(m.formulas)]))
                    seen = reader(pdf, page, folder, formulas)
                    readings += [Reading(sid, x, pdf.stem, page + 1, seen, formulas) for sid in numbers[x]]
                    keep(begun, readings)
            except (OSError, ValueError, subprocess.SubprocessError) as e:
                failed += 1
                print(f"FAILED  {doi}: {type(e).__name__}: {str(e)[:200]}", flush=True)
                continue
            keep(target, readings)
            begun.unlink(missing_ok=True)
            for file in folder.iterdir():
                file.unlink()
            print(f"{doi}  {len(readings)} of {len(rows)} samples have a page of their own", flush=True)
    return 1 if failed else 0


# --- rules --------------------------------------------------------------------------------------------------------

def without_chairs(mol):
    """The structure without the stereochemistry of sugars drawn as a chair.

    DECIMER cannot read a chair, and takes its thick lines for wedges. That leaves some centres of the ring open.
    """
    from rdkit import Chem
    if mol is None:
        return None
    mol = Chem.Mol(mol)
    centres = dict(Chem.FindMolChiralCenters(mol, includeUnassigned=True, useLegacyImplementation=False))
    for ring in mol.GetRingInfo().AtomRings():
        atoms = [mol.GetAtomWithIdx(i) for i in ring]
        stated = [centres[i] for i in ring if i in centres]
        if len(ring) in {5, 6} and any(a.GetSymbol() == "O" and not a.GetIsAromatic() for a in atoms) and 2 <= stated.count("?") < len(stated):
            for a in atoms:
                a.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    return mol


def structure_of(r: Reading) -> tuple[dict | None, str, bool]:
    """(structure, why not, whether the printed formula confirms it) by the rules that need no spectra."""
    seen = skeletons([s for s, _, _ in r.drawings])
    if not seen:
        return None, "no structure on the page", False
    if len(seen) > 1:
        return None, "several structures on the page", False
    first, second, confidence = max(r.drawings, key=lambda d: (bool(d[1]), d[2]))
    if reason := promising(first, confidence, r.formulas):
        return None, reason, False
    structure, other = labels.facts(without_chairs(molecule(first))), labels.facts(without_chairs(molecule(second) or None))
    if not other or structure["inchikey"] != other["inchikey"]:
        return None, "read differently at another size", False
    return structure, "", bool(r.formulas)


def fits_spectra(s3, bucket: str, found: dict[str, dict]) -> dict[str, str]:
    """Sample to the verdict of the quick check on the structure found for it."""
    try:
        from app.modules.quickcheck.bag_peaks import bag_peaks
        from app.modules.quickcheck.predictor import Predictor
        from app.modules.quickcheck.review import Review
        from app.modules.quickcheck.run import BAGS, check_sample, drop_doubtful
        from app.modules.quickcheck.structure import read_structure
    except ImportError as e:
        raise UsageError("comparing with the spectra needs the module quickcheck and jpype1") from e
    bags = {r["id"]: r for r in read_table(s3, bucket, BAGS)[0]}
    review = Review.read(s3, bucket)
    predictors = {n: Predictor(n, 2) for n in ("13C", "1H")}

    def check(sid: str) -> str:
        if sid not in bags or not (peaks := bag_peaks(s3, bucket, bags[sid])):
            return "no bag"
        peaks = review.apply(sid, drop_doubtful(peaks, bags[sid].get("doubtful_phase") or "", sid))
        structure = read_structure(*(found[sid][k] for k in ("smiles", "inchi", "inchikey")))
        shifts = {n: p(structure.molblock) if structure else {} for n, p in predictors.items()}
        row = {"sample_id": sid, "source": "", "compounds_in_sample": "1"}
        return check_sample(row, peaks, (structure, shifts), [], "clean")["verdict"]

    try:
        with ThreadPoolExecutor(12) as pool:
            return dict(zip(found, pool.map(check, found)))
    finally:
        for p in predictors.values():
            p.close()


def repeated(found: dict[str, dict], rows: dict[str, dict]) -> set[str]:
    """Samples whose structure another number of their paper has, too."""
    numbers = collections.defaultdict(set)
    for sid, row in rows.items():
        if key := found[sid]["inchikey"] if sid in found else row["inchikey"]:
            numbers[row["doi"], key].add(label_of(row, True))
    return {sid for sid in found if len(numbers[rows[sid]["doi"], found[sid]["inchikey"]]) > 1}


def suggested(path: Path, rows: dict[str, dict], source: Acs) -> list[Reading]:
    """Structures from a table with the columns sample_id and smiles, with the formulas that the paper prints with the numbers."""
    papers: dict[str, list[tuple[str, str]]] = {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if r["sample_id"] in rows and not rows[r["sample_id"]]["inchikey"]:
                papers.setdefault(rows[r["sample_id"]]["doi"], []).append((r["sample_id"], r["smiles"]))

    def paper(doi: str) -> list[Reading]:
        numbers = {sid: number_of(rows[sid], False) for sid, _ in papers[doi]}
        with tempfile.TemporaryDirectory() as work:
            text = "\f\n".join(t for pdf in fetch(source, doi, Path(work)) for t in page_texts(pdf))
        printed = labels.mentions(text, {labels.number_key(x) for x in numbers.values() if x})
        return [Reading(sid, numbers[sid], "", 0, [(smiles, smiles, 1.0)],
                        [f for m in printed.get(labels.number_key(numbers[sid]), []) for f in labels.own_formulas(m.formulas)]) for sid, smiles in papers[doi]]

    with ThreadPoolExecutor(8) as pool:
        return [r for found in pool.map(paper, papers) for r in found]


def accept(a, rules, s3=None, source: Acs | None = None, checker=fits_spectra) -> int:
    s3 = s3 or connect()
    source = source or load_source(a.source, a.cache)
    rows = {r["id"]: r for r in read_table(s3, a.bucket, ORIGINAL)[0] if r["source"] == source.name}
    nuclei = {r["id"]: r.get("nuclei", "") for r in read_table(s3, a.bucket, PUBLIC)[0]}
    remark = READ_FROM_DOCUMENT if a.suggested else READ_FROM_DRAWING
    readings = suggested(a.suggested, rows, source) if a.suggested else [Reading(**r) for path in sorted(place(source, a, "x").parent.glob("*.json")) for r in json.loads(path.read_text(encoding="utf-8"))]
    left_out = set(Path(a.leave_out).read_text(encoding="utf-8").split()) if a.leave_out else set()
    readings = [r for r in readings if r.id in rows and r.id not in left_out and (a.known or not rows[r.id]["inchikey"])]
    why: collections.Counter = collections.Counter()
    found, confirmed = {}, set()
    for r in readings:
        structure, reason, by_formula = structure_of(r)
        if structure and not suited({**structure, "name": "", "review": ""}, nuclei.get(r.id, ""))["inchikey"]:
            structure, reason = None, "lacks the element of a spectrum"
        if structure:
            found[r.id] = structure
            confirmed |= {r.id} if by_formula else set()
        else:
            why[reason] += 1
    if not a.known:
        for sid in repeated(found, rows):
            del found[sid]
            why["another number has the same structure"] += 1
    for sid, verdict in checker(s3, a.bucket, found).items():
        if verdict == "does not fit" or sid not in confirmed and verdict != "fits":
            del found[sid]
            why["not confirmed by the spectra"] += 1
    print(f"{len(readings)} samples read, {len(found)} structures accepted; " + ", ".join(f"{n} {w}" for w, n in why.most_common()))
    if a.known:
        same = [sid for sid in found if found[sid]["inchikey"][:14] == rows[sid]["inchikey"][:14]]
        print(f"{len(same)} of {len(found)} have the connectivity of the known structure")
        for sid in set(found) - set(same):
            print(f"{sid}  {rows[sid]['original_name']}  drawn {found[sid]['smiles']}  known {rows[sid]['smiles']}")
        return 0
    place_of = {r.id: "" if a.suggested else f": file {r.file}, page {r.page}, by DECIMER" for r in readings}
    changed = [update(rows[sid], label_of(rows[sid]), {**s, "name": "", "review": remark}) for sid, s in found.items()]
    if a.dry_run:
        write_csv(a.dry_run, changed, INDEX_COLUMNS)
        return 0
    if changed:
        proofs = [dict(zip(EVIDENCE_COLUMNS, [sid, "name", s["inchikey"], "", "1", remark + place_of[sid]])) for sid, s in found.items()]
        old = [p for p in read_table(s3, a.bucket, EVIDENCE)[0] if p["id"] in found]
        merge_table(s3, a.bucket, EVIDENCE, old + proofs, set(found), EVIDENCE_COLUMNS)
        merge_table(s3, a.bucket, ORIGINAL, changed, set(found), INDEX_COLUMNS)
        print(f"{len(found)} samples written to the tables of {a.bucket}")
    return 0
