"""What a person does with the folders of an upload: new ones, moving experiments between them, names, and removing with a way back.

The measured files themselves are never changed. What is removed stays in the upload, and counts for its size, until the person empties it.
"""

from __future__ import annotations

import secrets
import shutil
import zipfile
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path, PurePosixPath

from app.modules.dataset.common import natural
from app.modules.uploads import assigned, files
from app.modules.uploads.common import Changed, Gone, new_sample, now
from app.modules.uploads.files import MOST_EXPERIMENTS, MOST_SAMPLE, MOST_SAMPLES


def experiment_of(sample: dict, name: str) -> dict:
    found = next((e for e in sample["experiments"] if e["name"] == name), None)
    if not found:
        raise Changed(f"{sample['name']} has no experiment {name} any more")
    return found


def in_order(experiments: list[dict]) -> list[dict]:
    return sorted(experiments, key=lambda e: natural(PurePosixPath(e["name"])))


def check_room(sample: dict, more: Iterable[dict]) -> None:
    there = [*sample["experiments"], *more]
    if len(there) > MOST_EXPERIMENTS:
        raise Changed(f"At most {MOST_EXPERIMENTS} experiments can be in one sample")
    if sum(e["bytes"] for e in there) > MOST_SAMPLE:
        raise Changed(f"At most {MOST_SAMPLE // 2**20} MB can be in one sample")


class Folders:
    """A part of batches.Uploads, which has the lock, the files and the rules for changing a sample."""

    def add_folder(self, person: str, batch: str, name: str) -> str:
        """An empty folder, for experiments to be moved into. Gives its id."""
        folder = self.folder(person, batch)
        with self.lock:
            b = self._load(folder)
            if any(s["name"] == name for s in b["samples"]):
                raise Changed("Another sample has this name")
            if len(b["samples"]) >= MOST_SAMPLES:
                raise Changed(f"At most {MOST_SAMPLES} samples can be checked at once")
            made = new_sample(b["next"], {"folder": "", "name": name, "experiments": []})
            b["next"] += 1
            b["samples"].append(made)
            (folder / "samples" / made["id"]).mkdir(parents=True, exist_ok=True)
            self._save(folder, b)
        return made["id"]

    def relocate(self, person: str, batch: str, items: list[tuple[str, str]], to: str) -> list[dict]:
        """Moves experiments, each given as (sample, name), to another sample. Gives where each is now, so that the page can move them back."""
        folder = self.folder(person, batch)
        with self.lock:
            b = self._load(folder)
            target = self._open(b, to)
            items = [(sid, name) for sid, name in dict.fromkeys(items) if sid != to]
            sources = {sid: self._open(b, sid) for sid, _ in items}
            chosen = [(sources[sid], experiment_of(sources[sid], name)) for sid, name in items]
            if not chosen:
                raise Changed(f"These experiments are in {target['name']} already")
            check_room(target, [e for _, e in chosen])
            moved = []
            for source, e in chosen:
                was = e["name"]
                source["experiments"].remove(e)
                name = self._carry(folder, source, e, target)
                moved.append({"sample": to, "experiment": name, "from": source["id"], "was": was})
            target["experiments"] = in_order(target["experiments"])
            for s in [target, *sources.values()]:
                self._unchecked(folder, s, peaks=True)
            self._save(folder, b)
        self.wake.set()
        return moved

    @staticmethod
    def _carry(folder: Path, source: dict, e: dict, target: dict) -> str:
        """Moves the files of an experiment, and what is assigned in it, to another sample. Gives its name there."""
        assigned.pack_up(folder, source["id"], e)
        e["name"] = files.move(e["name"], folder / "samples" / source["id"], folder / "samples" / target["id"])
        target["experiments"].append(e)
        assigned.settle(folder, target, e)
        return e["name"]

    def rename_experiment(self, person: str, batch: str, sid: str, old: str, new: str) -> None:
        folder = self.folder(person, batch)
        with self.lock:
            b = self._load(folder)
            s = self._open(b, sid)
            e = experiment_of(s, old)
            if old == new:
                return
            place = folder / "samples" / sid
            if (place / old).is_file() and PurePosixPath(old).suffix != PurePosixPath(new).suffix:
                raise Changed(f"The name has to end with {PurePosixPath(old).suffix}")
            if any(o is not e and o["name"].lower() == new.lower() for o in s["experiments"]):
                raise Changed("Another experiment of this sample has this name")
            (place / old).rename(place / new)
            e["name"] = new
            s["experiments"] = in_order(s["experiments"])
            assigned.renamed(folder, sid, old, new)
            reason = s["reason"]
            self._unchecked(folder, s, peaks=True)
            s["reason"] = reason  # the spectra are the same
            self._save(folder, b)
        self.wake.set()

    def remove(self, person: str, batch: str, items: list[tuple[str, str]]) -> list[str]:
        """Puts away samples, given as (sample, ""), and experiments. Gives the ids to bring them back with."""
        folder = self.folder(person, batch)
        with self.lock:
            b = self._load(folder)
            whole = {sid for sid, name in items if not name}
            items = [(sid, name) for sid, name in dict.fromkeys(items) if not name or sid not in whole]
            samples = {sid: self._open(b, sid) for sid, _ in items}
            for sid, name in items:
                if name:
                    experiment_of(samples[sid], name)
            made = []
            for sid, name in items:
                s, key = samples[sid], secrets.token_hex(8)
                entry = {"id": key, "at": now(), "sample": sid, "in": s["name"], "experiment": name}
                if name:
                    e = experiment_of(s, name)
                    place = folder / "removed" / key
                    place.mkdir(parents=True)
                    shutil.move(folder / "samples" / sid / name, place / name)
                    s["experiments"].remove(e)
                    assigned.pack_up(folder, sid, e)
                    entry["kept"] = e
                    self._unchecked(folder, s, peaks=True)
                else:  # its files stay where they are, because no other sample ever gets its id
                    entry.update(kept=s, index=b["samples"].index(s))
                    b["samples"].remove(s)
                made.append(entry)
            b["removed"] = [*b.get("removed", []), *made]
            self._save(folder, b)
        self.wake.set()
        return [entry["id"] for entry in made]

    def restore(self, person: str, batch: str, ids: list[str]) -> None:
        folder = self.folder(person, batch)
        with self.lock:
            b = self._load(folder)
            there = {entry["id"]: entry for entry in b.get("removed", [])}
            if any(key not in there for key in ids):
                raise Changed("This was deleted for good, or is back already")
            # Samples first, because an experiment can only go back into one that is there; and from the top, so that each finds its place.
            changed: dict[str, dict] = {}
            try:
                for entry in sorted((there[key] for key in dict.fromkeys(ids)), key=lambda r: (bool(r["experiment"]), r.get("index", 0))):
                    if entry["experiment"]:
                        s = self._restore_experiment(folder, b, entry)
                        changed[s["id"]] = s
                    else:
                        if len(b["samples"]) >= MOST_SAMPLES:
                            raise Changed(f"At most {MOST_SAMPLES} samples can be checked at once")
                        b["samples"].insert(entry["index"], entry["kept"])
                        self._name_apart(b["samples"])
                    b["removed"].remove(entry)
            finally:  # the files of those that are back have moved, also if the next one cannot
                for s in changed.values():
                    s["experiments"] = in_order(s["experiments"])
                    self._unchecked(folder, s, peaks=True)
                self._save(folder, b)
        self.wake.set()

    def _restore_experiment(self, folder: Path, b: dict, entry: dict) -> dict:
        """Gives the sample that has it again."""
        if all(s["id"] != entry["sample"] for s in b["samples"]):
            raise Changed(f"{entry['in']} is not there any more. Restore it first.")
        s = self._open(b, entry["sample"])
        check_room(s, [entry["kept"]])
        place = folder / "removed" / entry["id"]
        e = {**entry["kept"], "name": files.move(entry["experiment"], place, folder / "samples" / s["id"])}
        shutil.rmtree(place, ignore_errors=True)
        s["experiments"].append(e)
        assigned.settle(folder, s, e)
        return s

    def empty(self, person: str, batch: str) -> None:
        """Deletes for good what was removed."""
        folder = self.folder(person, batch)
        with self.lock:
            b = self._load(folder)
            gone = b.pop("removed", [])
            for entry in gone:
                kept, sid = entry["kept"], entry["sample"]
                b["bytes"] -= kept["bytes"] if entry["experiment"] else sum(e["bytes"] for e in [*kept["experiments"], *kept.get("extras", [])])
                if not entry["experiment"]:
                    for place in ("samples", "extras"):
                        shutil.rmtree(folder / place / sid, ignore_errors=True)
                    for left in [*(folder / "results").glob(f"{sid}.*"), *(folder / "assigned").glob(f"{sid}.*")]:
                        left.unlink(missing_ok=True)
            b["bytes"] = max(b["bytes"], 0)
            self._save(folder, b)
            shutil.rmtree(folder / "removed", ignore_errors=True)

    def extra(self, person: str, batch: str, sid: str, name: str) -> Path:
        folder = self.folder(person, batch)
        s = self._sample(self._load(folder), sid)
        if all(x["name"] != name for x in s.get("extras", [])):
            raise Gone(name)
        return folder / "extras" / sid / name

    def download(self, person: str, batch: str, items: list[tuple[str, str]]) -> tuple[str, Iterator[bytes]]:
        """A zip of samples and experiments: its name, and its bytes while they are made."""
        folder = self.folder(person, batch)
        b = self._load(folder)
        wanted: list[tuple[Path, str]] = []
        tops = apart(b["samples"])
        for sid, name in dict.fromkeys(items):
            s = self._sample(b, sid)
            top = tops[sid]
            chosen = [experiment_of(s, name)] if name else s["experiments"]
            wanted += [(folder / "samples" / sid / e["name"], f"{top}/{e['name']}") for e in chosen]
            if not name:
                wanted += [(folder / "extras" / sid / x["name"], f"{top}/{x['name']}") for x in s.get("extras", [])]
        first = self._sample(b, items[0][0])["name"]
        name = f"{first} {items[0][1]}".strip() if len(items) == 1 else first if len({sid for sid, _ in items}) == 1 else "samples"
        return f"{name}.zip", zipped(wanted)


def apart(samples: list[dict]) -> dict[str, str]:
    """A folder in the zip for each sample, by id. What no folder can be called is replaced, and different names stay different, also where capitals don't count."""
    found: dict[str, str] = {}
    taken: set[str] = set()
    for s in samples:
        name = files.UNSAFE.sub("_", s["name"]).replace("/", "_").strip().rstrip(". ")
        name = first = name or "_"
        n = 1
        while name.lower() in taken:
            n += 1
            name = f"{first} ({n})"
        taken.add(name.lower())
        found[s["id"]] = name
    return found


class _Sink:
    """What a zip writes, until it is sent on."""

    def __init__(self):
        self.parts: list[bytes] = []

    def write(self, data: bytes) -> int:
        self.parts.append(bytes(data))
        return len(data)

    def flush(self) -> None:
        pass

    def taken(self) -> bytes:
        data, self.parts = b"".join(self.parts), []
        return data


def zipped(wanted: list[tuple[Path, str]], opened: Callable = Path.open) -> Iterator[bytes]:
    """Folders and files as a zip, without a copy on the disk. They are packed loosely, which is quick."""
    sink = _Sink()
    with zipfile.ZipFile(sink, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for place, inside in wanted:
            for file in sorted(p for p in place.rglob("*") if p.is_file()) if place.is_dir() else [place]:
                name = inside if file == place else f"{inside}/{file.relative_to(place).as_posix()}"
                with opened(file, "rb") as source, z.open(zipfile.ZipInfo.from_file(file, name, strict_timestamps=False), "w", force_zip64=True) as out:
                    while block := source.read(1 << 20):
                        out.write(block)
                        yield sink.taken()
    yield sink.taken()
