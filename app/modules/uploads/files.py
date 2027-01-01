"""Sorts the files that a person sends into samples and experiments, and unpacks them.

A sample is a folder with experiments in it, as spectrometers write them. An experiment is a Bruker or Varian folder, or a single JEOL or JCAMP-DX file.
"""

from __future__ import annotations

import errno
import itertools
import json
import re
import shutil
import zipfile
import zlib
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import IO

from app.modules.dataset.bags import jcamp_info, jeol_info, own_info, short_name
from app.modules.dataset.common import JCAMP_EXT, is_junk, natural, read_text

MB = 2**20
MOST_SAMPLE = 200 * MB  # bytes of one sample
MOST_BATCH = 2048 * MB  # bytes of one upload, packed and unpacked
MOST_SAMPLES = 50
MOST_EXPERIMENTS = 60  # in one sample
MOST_FILES = 60_000
MOST_LIST = 50 * MB  # bytes of the list at the start of a bundle
MOST_NOTE = 5 * MB  # bytes of a table or a structure file
MOST_EXTRA = 50 * MB  # bytes of the other files of one sample
MOST_EXTRAS = 200  # other files of one sample
HEAD = 16  # digits that say how long the list at the start of a bundle is
STRUCTURES = {".mol", ".sdf", ".sd"}
TABLES = {".csv", ".tsv"}
LONGEST = 60  # letters in the name of a folder for one experiment
OF_ONE = re.compile(r"(\d+[ _.-]+)?(1h|2h|11b|13c|15n|19f|29si|31p|77se|proton|carbon|fluorine|phosphorus|apt|(jmod|dept|hsqc|hmbc|hmqc|[a-z]*cosy|[a-z]*tocsy|[a-z]*noesy|[a-z]*roesy|inadequate|jres)[a-z\d]*|(?<=\d_)(2d|nmr))\d*([ _.-]*(nmr|spectrum)\d*|[ _.-]+\d+)*$", re.I)  # a folder named like an experiment, as in the bags of nmrXiv
FRAGMENTS = re.compile(r"fragments?(editor)?\.(mol|sdf?)$", re.I)  # loose pieces that the spectrometer's software keeps beside the spectra
UNSAFE = re.compile(r'[\x00-\x1f\\:*?"<>|]')


class Refused(ValueError):
    """The upload cannot be used; the text is for the person."""


@dataclass
class Found:
    """A folder with experiments. `experiments` has for each its name and its files: name in the upload to path below the experiment's place."""
    folder: PurePosixPath
    name: str
    experiments: dict[str, dict[str, str]] = field(default_factory=dict)


def path_of(name: str) -> PurePosixPath | None:
    """The place of a file as the sender names it. None for one that leads out of the folder, or that a system added."""
    parts = [p for p in name.replace("\\", "/").split("/") if p not in {"", "."}]
    if not parts or ".." in parts or any(is_junk(p) for p in parts) or "__MACOSX" in parts:
        return None
    return PurePosixPath(*(UNSAFE.sub("_", p)[:150] for p in parts))


def is_of_one(folder: str) -> bool:
    """Whether a folder is named like an experiment. People choose the names, so long ones are not tried."""
    return len(folder) <= LONGEST and bool(OF_ONE.match(folder))


def sort(names: list[str]) -> tuple[list[Found], dict[str, PurePosixPath]]:
    """The samples, and the other files with their places, among them tables and structures."""
    paths = {name: path for name in names if (path := path_of(name))}
    in_folder: dict[PurePosixPath, set[str]] = {}
    for path in paths.values():
        in_folder.setdefault(path.parent, set()).add(path.name)
    with_spectrum = {p.parent.parent for p in paths.values() if p.name in {"1r", "2rr"} and p.parent.parent.name == "pdata"}
    folders = {f for f, inside in in_folder.items() if "acqus" in inside and (inside & {"fid", "ser"} or f / "pdata" in with_spectrum)
               or {"procpar", "fid"} <= inside}
    single = Counter(p.parent for p in paths.values() if p.suffix.lower() in {*JCAMP_EXT, ".jdf"})  # files that are a spectrum each, by folder
    found: dict[PurePosixPath, Found] = {}
    others = {}
    for name, path in paths.items():
        experiment = next((p for p in reversed(path.parents) if p in folders), None)  # the outermost one
        if experiment is None:
            if path.suffix.lower() not in {*JCAMP_EXT, ".jdf"}:
                others[name] = path
                continue
            home = path.parent.parent if single[path.parent] == 1 and is_of_one(path.parent.name) else path.parent
            sample = found.setdefault(home, Found(home, home.name or path.stem))
            title = path.name
            while title in sample.experiments:
                title = f"{path.parent.name}_{title}"
            sample.experiments[title] = {name: title}
            continue
        sample = found.setdefault(experiment.parent, Found(experiment.parent, experiment.parent.name or experiment.name))
        sample.experiments.setdefault(experiment.name, {})[name] = path.relative_to(experiment).as_posix()
    return sorted(found.values(), key=lambda s: natural(s.folder)), others


@contextmanager
def bundle(file: Path) -> Iterator[tuple[dict[str, int], Callable[[str], IO[bytes]]]]:
    """The files in what the page sends for folders: the length of the list in HEAD digits, the list as JSON [[path, size], ...], then the contents."""
    with file.open("rb") as f:
        try:
            length = int(f.read(HEAD))
            if not 0 <= length <= MOST_LIST:
                raise ValueError(length)
            listed = json.loads(f.read(length))
            sizes = {str(name): int(size) for name, size in listed}
        except (ValueError, TypeError) as e:
            raise Refused("The upload did not arrive completely. Please send it again.") from e
        start, places = f.tell(), {}
        for name, size in listed:
            places[name] = start
            start += size
        if len(sizes) != len(listed) or min(sizes.values(), default=0) < 0 or start != file.stat().st_size:
            raise Refused("The upload did not arrive completely. Please send it again.")

        class Part:
            def __init__(self, name: str):
                self.at, self.left = places[name], sizes[name]

            def read(self, size: int) -> bytes:
                f.seek(self.at)
                data = f.read(min(size, self.left))
                self.at += len(data)
                self.left -= len(data)
                return data

            def __enter__(self):
                return self

            def __exit__(self, *_):
                pass

        yield sizes, Part


@contextmanager
def zipped(file: Path) -> Iterator[tuple[dict[str, int], Callable[[str], IO[bytes]]]]:
    try:
        with zipfile.ZipFile(file) as archive:
            yield {e.filename: e.file_size for e in archive.infolist() if not e.is_dir()}, archive.open
    except (zipfile.BadZipFile, NotImplementedError, RuntimeError, EOFError, zlib.error) as e:
        raise Refused("This zip file cannot be read. It may be damaged or locked with a password.") from e


def is_zip(file: Path) -> bool:
    with file.open("rb") as f:
        return f.read(4) in {b"PK\x03\x04", b"PK\x05\x06"}


def copy(source: IO[bytes], target: Path, most: int) -> int:
    """Writes a file and gives its size. What a zip says about sizes may be false, so the bytes are counted."""
    size = 0
    target.parent.mkdir(parents=True, exist_ok=True)
    with source, target.open("xb") as out:
        while block := source.read(MB):
            size += len(block)
            if size > most:
                raise Refused("The spectra are too large.")
            out.write(block)
    return size


def title_of(place: Path) -> str:
    """What the person typed at the spectrometer, if there is such a line."""
    try:
        if place.is_dir():
            lines = next((read_text(p).splitlines() for p in sorted(place.glob("pdata/*/title"))), [])
        elif place.suffix.lower() in JCAMP_EXT:
            with place.open(encoding="utf-8", errors="replace") as f:
                lines = [m[1] for line in itertools.islice(f, 20) if (m := re.match(r"##TITLE=(.*)", line))]
        else:
            lines = []
    except OSError:
        lines = []
    return next((line.strip() for line in lines if line.strip()), "")[:120]


def about(place: Path) -> dict:
    """What an experiment is, from its parameter files."""
    suffix = place.suffix.lower()
    try:
        info = own_info(place) if place.is_dir() else jeol_info(place) if suffix == ".jdf" else jcamp_info(place)
    except Exception:  # a damaged file; many readers, many kinds of errors
        info = {}
    form = ("varian" if (place / "procpar").is_file() else "bruker") if place.is_dir() else "jeol" if suffix == ".jdf" else "jcamp"
    nuclei = info.get("nucleus") or []
    nuclei = [str(n).strip(" \t^") for n in (nuclei if isinstance(nuclei, list) else [nuclei])]  # JCAMP-DX writes ^1H, MestReNova with a tab before it
    info = {**{k: v.strip() if isinstance(v, str) else v for k, v in info.items()}, "nucleus": nuclei} if info else info
    return {"title": title_of(place), "form": form, "nuclei": nuclei, "dimension": info.get("dimension") or 0, "kind": short_name(info) if info else "",
            "pulse": str(info.get("pulseSequence") or ""), "solvent": str(info.get("solvent") or "")}


def by_folder(found: list[Found], others: dict[str, PurePosixPath]) -> dict[PurePosixPath, list[str]]:
    """Which of the other files lie in the folder of each sample. A file belongs to the one that it lies closest to."""
    lying: dict[PurePosixPath, list[str]] = {sample.folder: [] for sample in found}
    for source, path in others.items():
        if nearest := next((parent for parent in path.parents if parent in lying), None):
            lying[nearest].append(source)
    return lying


def keep_extras(sample: Found, own: list[str], others: dict[str, PurePosixPath], read: Callable, target: Path, room: int) -> list[dict]:
    """Writes the other files of a sample's folder (`own`), for example a report or a MestReNova document, as long as there is room. Takes them out of `others`."""
    kept, used = [], 0
    for source in own:
        if source not in others:
            continue
        if len(kept) >= MOST_EXTRAS:
            break
        path = others[source]
        name = path.relative_to(sample.folder).as_posix()
        if any(x["name"].lower() == name.lower() for x in kept):
            continue
        try:
            size = copy(read(source), target / name, min(MOST_EXTRA, room) - used)
        except (Refused, zipfile.BadZipFile, zlib.error, EOFError, NotImplementedError, RuntimeError, OSError) as e:
            if isinstance(e, OSError) and e.errno == errno.ENOSPC:
                raise
            if (target / name).is_file() and not any(x["name"] == name for x in kept):
                (target / name).unlink()  # too large, or damaged: the spectra matter more
            continue
        used += size
        kept.append({"name": name, "bytes": size})
        del others[source]
    return sorted(kept, key=lambda x: natural(PurePosixPath(x["name"])))


def unpack(file: Path, work: Path, room: int, samples_left: int) -> tuple[list[dict], dict[str, bytes], list[str], list[str]]:
    """Writes the experiments to work/<number>/<experiment>. Gives the samples, the tables and structure files by their place, the names of zip files inside,
    which stay closed, and those of other files that were not kept."""
    with (zipped if is_zip(file) else bundle)(file) as (sizes, read):
        if len(sizes) > MOST_FILES:
            raise Refused("These are too many files. Please send fewer samples at once.")
        found, others = sort(list(sizes))
        if not found and not any(p.suffix.lower() in TABLES for p in others.values()):
            raise Refused("No spectra were found. Each sample needs a folder with Bruker or Varian experiments, or with JEOL or JCAMP-DX files.")
        if len(found) > samples_left:
            raise Refused(f"There are {len(found)} samples in this upload. At most {MOST_SAMPLES} can be checked at once.")
        samples = []
        for number, sample in enumerate(found, 1):
            if len(sample.experiments) > MOST_EXPERIMENTS:
                raise Refused(f"{sample.name} has {len(sample.experiments)} experiments, more than {MOST_EXPERIMENTS}. Is every sample in a folder of its own?")
            experiments, used = [], 0
            for name in sorted(sample.experiments, key=lambda n: natural(PurePosixPath(n))):
                place, before = work / str(number) / name, used
                for source, inside in sample.experiments[name].items():
                    size = copy(read(source), place if place.name == inside and len(sample.experiments[name]) == 1 else place / inside, min(MOST_SAMPLE - used, room))
                    used, room = used + size, room - size
                experiments.append({"name": name, "bytes": used - before, **about(place)})
            samples.append({"folder": str(sample.folder) if sample.name == sample.folder.name else "", "name": sample.name, "experiments": experiments, "place": str(number)})
        notes = {}
        for source, path in others.items():
            if path.suffix.lower() in STRUCTURES | TABLES and sizes[source] <= MOST_NOTE and not FRAGMENTS.match(path.name):
                with read(source) as f:
                    notes[path.as_posix()] = f.read(MOST_NOTE)
        closed = [path.name for path in others.values() if path.suffix.lower() == ".zip"]
        rest = {source: path for source, path in others.items() if path.suffix.lower() != ".zip"}
        lying = by_folder(found, rest)
        for made, sample in zip(samples, found):
            made["extras"] = keep_extras(sample, lying[sample.folder], rest, read, work / f"{made['place']}.extras", room)
            room -= sum(x["bytes"] for x in made["extras"])
        return samples, notes, closed, [path.as_posix() for path in rest.values() if path.suffix.lower() not in STRUCTURES | TABLES]


def move(experiment: str, source: Path, target: Path) -> str:
    """Moves an experiment to another sample, under another name if the name is taken there."""
    target.mkdir(parents=True, exist_ok=True)
    path, name, n = PurePosixPath(experiment), experiment, 1
    while (target / name).exists():
        n += 1
        name = f"{path.stem}_{n}{path.suffix}"
    shutil.move(source / experiment, target / name)
    return name
