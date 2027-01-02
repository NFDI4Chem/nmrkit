"""What is kept of each upload, and the work on it.

    <root>/<person>/<batch>/batch.json              the samples and what is known of them
                           /arriving/<part>         what the browser is still sending, or what waits to be unpacked
                           /samples/<id>/<experiment>/...
                           /results/<id>.peaks.json, <id>.report.json

Everything that has to outlive a restart is in these files. The connected nmrXiv accounts are beside them, encrypted, see accounts.py.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import logging
import re
import secrets
import shutil
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path
from urllib.parse import quote, urlsplit

from app.modules.dataset.bags import folder_name
from app.modules.dataset.common import sha256
from app.modules.people import is_newcomer, is_orcid
from app.modules.quickcheck.compare import FITS, LOOK, MISMATCH, UNCLEAR
from app.modules.uploads import accounts, assigned, checking, files, neighbours, nmrxiv, structures
from app.modules.uploads.common import Changed, Gone, new_sample, now
from app.modules.uploads.files import MOST_BATCH, MOST_SAMPLES, Refused
from app.modules.uploads.folders import Folders, check_room, in_order

DAYS = 14
MOST_STORED = 20 * 2**30  # bytes of all uploads
MOST_NEWCOMER = 2 * 2**30  # of one newcomer
MOST_NEWCOMERS = 10 * 2**30  # of all of them, so that the others always have room
ABANDONED = 6 * 3600  # a part that got nothing for so many seconds does not come any more
MOST_BATCHES = 20  # of one person
MOST_TRIES = 2  # a sample that stopped the server twice is not tried again
ID = r"[0-9a-f]{16}"
SAMPLE = r"S\d{3}"
QUEUED, SENT, PUBLISHED, EMBARGO, FAILED = "queued", "sent", "published", "embargo", "failed"  # of a submission
SUMMARY = 20  # letters that nmrXiv wants in the description of a publication
WAIT = 20  # seconds between questions to nmrXiv
PATIENCE = 900  # seconds that nmrXiv has to find the sample, or to try again after a failure
MOST_WAIT = 6 * 3600  # after that the person has to look in nmrXiv
WORTH_A_REASON = {LOOK, UNCLEAR}
log = logging.getLogger(__name__)


def since(at: str) -> float:
    return (dt.datetime.now(dt.timezone.utc) - dt.datetime.fromisoformat(at)).total_seconds()


def obstacle(sample: dict) -> str:
    """Why a sample may not be submitted. Empty if it may."""
    if sample["left_out"]:
        return "Left out"
    if sample.get("submission") and sample["submission"]["state"] != FAILED:
        return "Submitted already"
    if not sample["experiments"]:
        return "No spectra in this folder"
    if sample["error"]:
        return sample["error"]
    if not sample["structure"]:
        return "Choose one structure" if sample["structures"] else "Structure missing"
    if not sample["verdict"]:
        return "Not checked yet"
    if sample["verdict"] == MISMATCH:
        return "Does not fit its structure"
    if sample["unreadable"]:
        return sample["unreadable"]
    if sample.get("not_compared"):
        return "Could not be compared with the dataset yet. This is tried again."
    if sample["verdict"] in WORTH_A_REASON and not sample["reason"]:
        return "Look at it and say why it is right"
    return "" if sample["verdict"] in WORTH_A_REASON | {FITS} else "Not checked yet"


def is_waiting(sample: dict) -> bool:
    """Whether it still has to be read or checked."""
    return bool(sample["experiments"]) and not sample["error"] and not sample["left_out"] and (not sample["has_peaks"] or bool(sample["structure"]) and not sample["verdict"])


def comparable(batch: dict) -> str:
    """What the comparison of the samples with each other depends on. Empty while samples wait for their check."""
    if any(p["state"] == "waiting" for p in batch["parts"].values()) or any(map(is_waiting, batch["samples"])):
        return ""
    checked = [[s["id"], s["name"], s["structure"]["inchikey"], [e["name"] for e in s["experiments"]]] for s in batch["samples"] if s["structure"] and s["verdict"]]
    return hashlib.sha256(json.dumps([batch.get("doi", ""), checked]).encode()).hexdigest()


class Uploads(Folders, assigned.Assigning):
    """`predict(smiles, solvent)` gives expected shifts, `known(sample, folder)` what the dataset has of the same compound, `record(person, line)` keeps what
    was submitted, `of_paper(doi)` the checked samples that the dataset has from a paper. Without `nmrxiv` and `outbox` nothing can be submitted."""

    def __init__(self, root: Path, predict: Callable, command: list[str], known: Callable = lambda *_: [], record: Callable = lambda *_: None,
                 to: nmrxiv.NmrXiv | None = None, outbox: nmrxiv.Outbox | None = None, of_paper: Callable = lambda doi: [], key: Path | None = None):
        # `key` is the file with the key for the connected nmrXiv accounts. Without it they are forgotten at a restart.
        self.of_paper = of_paper
        self.root, self.predict, self.command, self.known, self.record, self.to, self.outbox = root, predict, command, known, record, to, outbox
        self.lock = threading.RLock()  # for batch.json
        self.wake, self.wake_sender, self.wake_comparison = threading.Event(), threading.Event(), threading.Event()
        self.accounts = accounts.Accounts(to.address if to else "", root / "accounts", key)
        self.trouble: dict[str, str] = {}  # by person: why their account was not connected
        self.asked: dict[str, float] = {}  # when nmrXiv was asked about a submission
        root.mkdir(parents=True, exist_ok=True)
        for left in root.glob("*/*/.work-*"):
            shutil.rmtree(left, ignore_errors=True)

    @property
    def can_submit(self) -> bool:
        return bool(self.to and self.outbox)

    def _obstacle(self, sample: dict) -> str:
        """Also what nmrXiv has already: it would get a second DOI there. A test site of nmrXiv may have it."""
        public = self.to and urlsplit(self.to.address).hostname in {"nmrxiv.org", "www.nmrxiv.org"}
        if public and not sample["submission"] and any(k["same"] and k["collection"] == "nmrxiv" for k in sample["in_dataset"]):
            return "This measurement is in nmrXiv already"
        if public and not sample["submission"] and any(k["same"] is None and k["collection"] == "nmrxiv" for k in sample["in_dataset"]):
            return "nmrXiv has this compound, and it is not known whether from the same measurement"
        return obstacle(sample)

    # Reading and writing

    def _home(self, person: str) -> Path:
        return self.root / f"u-{quote(person, safe='')}"

    def folder(self, person: str, batch: str) -> Path:
        folder = self._home(person) / batch
        if not re.fullmatch(ID, batch) or not (folder / "batch.json").is_file():
            raise Gone(batch)
        return folder

    @staticmethod
    def _load(folder: Path) -> dict:
        try:
            return json.loads((folder / "batch.json").read_text(encoding="utf-8"))
        except FileNotFoundError as e:
            raise Gone(folder.name) from e

    @staticmethod
    def _save(folder: Path, batch: dict) -> None:
        unfinished = folder / "batch.json.part"
        unfinished.write_text(json.dumps(batch, ensure_ascii=False), encoding="utf-8")
        unfinished.replace(folder / "batch.json")

    def _folders(self) -> list[Path]:
        return [p.parent for p in self.root.glob("u-*/*/batch.json")]

    def get(self, person: str, batch: str) -> dict:
        found = self._load(self.folder(person, batch))
        compared = found.pop("compared", None)
        if not compared or compared["of"] != comparable(found):
            compared = {"ours": None, "exchanges": {}}  # not yet, or not any more
        return {**found, "doi": found.get("doi", ""), "ours": compared["ours"], "not_compared": compared.get("failed", False),
                "removed": [{k: r[k] for k in ("id", "at", "sample", "in", "experiment")} for r in found.get("removed", [])], "not_kept": found.get("not_kept", []),
                "samples": [{"extras": [], "assigned": {}, **s, "experiments": [{k: v for k, v in e.items() if k != "peaks"} for e in s["experiments"]], "obstacle": self._obstacle(s), "exchanges": compared["exchanges"].get(s["id"])} for s in found["samples"]]}

    def all(self, person: str) -> list[dict]:
        found = [self._load(p.parent) for p in self._home(person).glob("*/batch.json")]
        return sorted(({"id": b["id"], "created": b["created"], "samples": len(b["samples"]), "published": sum((s["submission"] or {}).get("state") == PUBLISHED for s in b["samples"])}
                       for b in found), key=lambda b: b["created"], reverse=True)

    def sample_folder(self, person: str, batch: str, sid: str) -> Path:
        folder = self.folder(person, batch)
        self._sample(self._load(folder), sid)
        return folder / "samples" / sid

    def report(self, person: str, batch: str, sid: str) -> bytes | None:
        folder = self.folder(person, batch)
        self._sample(self._load(folder), sid)
        file = folder / "results" / f"{sid}.report.json"
        return file.read_bytes() if file.exists() else None

    @staticmethod
    def _sample(batch: dict, sid: str) -> dict:
        found = next((s for s in batch["samples"] if s["id"] == sid), None)
        if not found:
            raise Gone(sid)
        return found

    # Sending files

    def create(self, person: str) -> str:
        with self.lock:
            self.clean()
            if len(self.all(person)) >= MOST_BATCHES:
                raise Refused(f"You have {MOST_BATCHES} uploads here. Please delete one first.")
            folder = self._home(person) / secrets.token_hex(8)
            (folder / "arriving").mkdir(parents=True)
            self._save(folder, {"format": 1, "id": folder.name, "person": person, "created": now(), "next": 1, "bytes": 0, "parts": {}, "problems": [], "samples": [], "details": {}})
        return folder.name

    def begin(self, person: str, batch: str, name: str, size: int) -> int:
        """Announces a part, which is a zip or a bundle of folders. Gives its number."""
        with self.lock:
            self.clean()
            folder = self.folder(person, batch)
            b = self._load(folder)
            if self._reserved(b) + size > MOST_BATCH:
                raise Refused(f"At most {MOST_BATCH // 2**30} GB can be uploaded at once.")
            if is_newcomer(person):
                if self._stored(lambda who: who == person) + size > MOST_NEWCOMER:
                    raise Refused(f"You can have {MOST_NEWCOMER // 2**30} GB here. Please delete an upload first.")
                if self._stored(is_newcomer) + size > MOST_NEWCOMERS:
                    raise Refused("The server is full at the moment. Please try again tomorrow.")
            if self._stored() + size > MOST_STORED:
                raise Refused("The server is full at the moment. Please try again tomorrow.")
            number = max(map(int, b["parts"]), default=0) + 1
            b["parts"][str(number)] = {"name": name, "size": size, "state": "sending", "error": ""}
            (folder / "arriving" / str(number)).touch()
            self._save(folder, b)
        return number

    @staticmethod
    def _reserved(b: dict) -> int:
        """The bytes of an upload that are there, and those that were announced."""
        return b["bytes"] + sum(p["size"] for p in b["parts"].values() if p["state"] in {"sending", "waiting"})

    def _stored(self, of: Callable[[str], bool] = lambda who: True) -> int:
        return sum(self._reserved(b) for b in map(self._load, self._folders()) if of(b["person"]))

    def arriving(self, person: str, batch: str, part: int) -> tuple[Path, int]:
        """The file for a part, and the size that it will have."""
        folder = self.folder(person, batch)
        found = self._load(folder)["parts"].get(str(part))
        if not found or found["state"] != "sending":
            raise Gone(part)
        return folder / "arriving" / str(part), found["size"]

    def finish(self, person: str, batch: str, part: int) -> None:
        file, size = self.arriving(person, batch, part)
        if file.stat().st_size != size:
            raise Refused("The upload did not arrive completely. Please send it again.")
        with self.lock:
            folder = self.folder(person, batch)
            b = self._load(folder)
            b["parts"][str(part)]["state"] = "waiting"
            self._save(folder, b)
        self.wake.set()

    def cancel(self, person: str, batch: str, part: int) -> None:
        folder = self.folder(person, batch)
        with self.lock:
            b = self._load(folder)
            if b["parts"].get(str(part), {}).get("state") == "sending":
                del b["parts"][str(part)]
                (folder / "arriving" / str(part)).unlink(missing_ok=True)
                self._save(folder, b)

    def _unpack(self, folder: Path, part: str) -> None:
        file, b = folder / "arriving" / part, self._load(folder)
        work = Path(tempfile.mkdtemp(prefix=".work-", dir=folder))
        error = ""
        try:
            found, notes, closed, not_kept = files.unpack(file, work, MOST_BATCH - b["bytes"], MOST_SAMPLES - len(b["samples"]))
            given = {f["place"]: assigned.in_files(work / f"{f['place']}.extras", f["extras"]) for f in found}
            with self.lock:
                b = self._load(folder)
                for f in found:
                    sample = new_sample(b["next"], f)
                    b["next"] += 1
                    target = folder / "samples" / sample["id"]
                    target.parent.mkdir(exist_ok=True)
                    shutil.move(work / f["place"], target)
                    if f["extras"]:
                        (folder / "extras").mkdir(exist_ok=True)
                        shutil.move(work / f"{f['place']}.extras", folder / "extras" / sample["id"])
                    b["samples"].append(sample)
                    b["bytes"] += sum(e["bytes"] for e in [*sample["experiments"], *sample["extras"]])
                self._name_apart(b["samples"])
                b["not_kept"] = [*b.get("not_kept", []), *not_kept][:100]
                b["problems"] += structures.assign(b["samples"], notes) + [f"{name}: this zip file inside the upload was left out." for name in closed[:5]]
                if len(closed) > 5:
                    b["problems"].append(f"{len(closed) - 5} more zip files inside the upload were left out.")
                for f, s in zip(found, b["samples"][len(b["samples"]) - len(found):]):
                    any(assigned.take_in(folder, s, name, those) for name, those in given[f["place"]])  # the first that fits
                    s["assigned"] = assigned.summary(folder, s)
                b["parts"][part] = {**b["parts"][part], "state": "done"}
                self._save(folder, b)
        except Gone:  # deleted meanwhile
            return
        except Refused as e:
            error = str(e)
        except Exception:
            log.exception("cannot unpack an upload")
            error = "The upload could not be read."
        finally:
            shutil.rmtree(work, ignore_errors=True)
            file.unlink(missing_ok=True)
        if error:
            self._change(folder, lambda b: b["parts"][part].update(state="failed", error=error))

    @staticmethod
    def _name_apart(samples: list[dict]) -> None:
        """Folders of the same name get the one above in front, or a number."""
        seen: set[str] = set()
        for s in samples:
            name, n = s["name"], 1
            if name in seen and "/" in s["folder"]:
                name = " ".join(s["folder"].split("/")[-2:])
            first = name
            while name in seen:
                n += 1
                name = f"{first} ({n})"
            s["name"] = name
            seen.add(name)

    def _change(self, folder: Path, change: Callable[[dict], None]) -> None:
        with self.lock:
            try:
                b = self._load(folder)
            except Gone:
                return
            change(b)
            self._save(folder, b)

    # What a person changes

    def edit(self, person: str, batch: str, sid: str, change: dict) -> None:
        """Name, structure (SMILES or InChI), reason, or whether it is left out."""
        made = None
        if change.get("structure"):
            made = structures.structure(change["structure"], origin="you")
            if not made:
                raise Changed("This structure cannot be read")
        folder = self.folder(person, batch)
        with self.lock:
            b = self._load(folder)
            s = self._open(b, sid)
            if change.get("name"):
                if any(o["name"] == change["name"] and o is not s for o in b["samples"]):
                    raise Changed("Another sample has this name")
                s["name"] = change["name"]
            for key in ("left_out", "compound"):
                if change.get(key) is not None:
                    s[key] = change[key]
            if change.get("reason") is not None:
                if change["reason"] and s["verdict"] not in WORTH_A_REASON:
                    raise Changed("This sample needs no reason")
                s["reason"] = change["reason"]
            if made and made["inchikey"] != (s["structure"] or {}).get("inchikey"):
                known = next((k for k in s["structures"] if k["inchikey"] == made["inchikey"]), None)
                s["structures"] = s["structures"] if known else [*s["structures"], made]
                s["structure"] = known or made
                self._unchecked(folder, s)
            self._save(folder, b)
        self.wake.set()

    def table(self, person: str, batch: str, text: str) -> list[str]:
        """Structures for many samples from a pasted table. They replace those that a sample has."""
        rows, problems = structures.of_table(text)
        folder = self.folder(person, batch)
        with self.lock:
            b = self._load(folder)
            for row in rows:
                those = [s for s in b["samples"] if structures.meant(s, row["folder"])]
                if len(those) != 1:
                    problems += structures.use(b["samples"], [row])  # says why
                    continue
                s = those[0]
                if s.get("submission") and s["submission"]["state"] != FAILED:
                    problems.append(f"{row['folder']}: submitted already.")
                    continue
                if (s["structure"] or {}).get("inchikey") != row["structure"]["inchikey"]:
                    s["structures"], s["structure"] = [row["structure"]], row["structure"]
                    self._unchecked(folder, s)
                s["compound"] = row["name"] or s["compound"]
            self._save(folder, b)
        self.wake.set()
        return problems

    def merge(self, person: str, batch: str, into: str, others: list[str]) -> None:
        """Puts the experiments of several samples into one."""
        folder = self.folder(person, batch)
        with self.lock:
            b = self._load(folder)
            target, rest = self._open(b, into), [self._open(b, sid) for sid in dict.fromkeys(others) if sid != into]
            if not rest:
                raise Changed("Choose another sample")
            check_room(target, [e for s in rest for e in s["experiments"]])
            for s in rest:
                source = folder / "samples" / s["id"]
                for made in s["structures"]:
                    structures.add(target, made)
                for e in s["experiments"]:
                    self._carry(folder, s, e, target)
                target["compound"] = target["compound"] or s["compound"]
                for x in s.get("extras", []):
                    name = files.move(x["name"], folder / "extras" / s["id"], folder / "extras" / into)
                    target.setdefault("extras", []).append({**x, "name": name})
                for entry in b.get("removed", []):
                    if entry["sample"] == s["id"]:  # what was removed from it can come back into the sample where the rest is now
                        entry.update({"sample": into, "in": target["name"]})
                shutil.rmtree(source, ignore_errors=True)
                b["samples"].remove(s)
                self._unchecked(folder, s, peaks=True)
            target["experiments"] = in_order(target["experiments"])
            self._unchecked(folder, target, peaks=True)
            self._save(folder, b)
        self.wake.set()

    def split(self, person: str, batch: str, sid: str) -> None:
        """Makes a sample of each experiment, for a folder that holds single files of many samples."""
        folder = self.folder(person, batch)
        with self.lock:
            b = self._load(folder)
            s = self._open(b, sid)
            if len(s["experiments"]) < 2:
                raise Changed("This sample has only one experiment")
            if len(b["samples"]) + len(s["experiments"]) - 1 > MOST_SAMPLES:
                raise Changed(f"At most {MOST_SAMPLES} samples can be checked at once")
            at = b["samples"].index(s)
            for n, e in enumerate(s["experiments"][1:], 1):
                stem = Path(e["name"]).stem
                new = new_sample(b["next"], {"folder": f"{s['folder']}/{stem}".strip("/"), "name": f"{s['name']} {stem}" if stem.isdigit() else stem, "experiments": [e]})
                b["next"] += 1
                new["experiments"] = []
                self._carry(folder, s, e, new)
                b["samples"].insert(at + n, new)
            s["experiments"] = s["experiments"][:1]
            first = Path(s["experiments"][0]["name"]).stem
            s["name"] = s["name"] if first.isdigit() else first
            self._name_apart(b["samples"])
            self._unchecked(folder, s, peaks=True)
            self._save(folder, b)
        self.wake.set()

    def delete(self, person: str, batch: str) -> None:
        folder = self.folder(person, batch)
        with self.lock:
            if any((s["submission"] or {}).get("state") in {QUEUED, SENT} for s in self._load(folder)["samples"]):
                raise Changed("Samples of this upload are on their way to nmrXiv. Please wait until they are published.")
            shutil.rmtree(folder)

    def _open(self, b: dict, sid: str) -> dict:
        s = self._sample(b, sid)
        if s["submission"] and s["submission"]["state"] != FAILED:
            raise Changed("This sample was submitted and cannot be changed any more")
        return s

    @staticmethod
    def _unchecked(folder: Path, s: dict, peaks: bool = False) -> None:
        s.update(verdict="", scores={}, notes=[], reason="", tries=0, error="", in_dataset=[], not_compared=False)
        (folder / "results" / f"{s['id']}.report.json").unlink(missing_ok=True)
        if peaks:
            s["has_peaks"] = False
            (folder / "results" / f"{s['id']}.peaks.json").unlink(missing_ok=True)
        s["assigned"] = assigned.summary(folder, s)

    # Checking

    def _next(self) -> tuple[Path, str, str] | None:
        """The next thing to do: a part to unpack first, then samples, the oldest upload first."""
        with self.lock:
            batches = sorted(((f, self._load(f)) for f in self._folders()), key=lambda x: x[1]["created"])
        for f, b in batches:
            for part, p in b["parts"].items():
                if p["state"] == "waiting":
                    return f, "unpack", part
        for f, b in batches:
            for s in b["samples"]:
                if is_waiting(s):
                    return f, "check", s["id"]
        return None

    def work(self) -> bool:
        """Does one thing. False if there was nothing to do."""
        if not (todo := self._next()):
            return False
        folder, what, name = todo
        if what == "unpack":
            self._unpack(folder, name)
        else:
            self._check(folder, name)
        self.wake_comparison.set()
        return True

    def _check(self, folder: Path, sid: str) -> None:
        results = folder / "results"
        results.mkdir(exist_ok=True)
        with self.lock:
            b = self._load(folder)
            s = self._sample(b, sid)
            s["tries"] += 1
            if s["tries"] > MOST_TRIES + 1:  # it reads and checks in one or two steps
                s["error"] = "This sample could not be read"
            self._save(folder, b)
        if s["error"]:
            return
        kept, made = results / f"{sid}.peaks.json", None
        error = ""
        try:
            if s["has_peaks"]:
                peaks = json.loads(kept.read_text(encoding="utf-8"))
            else:
                peaks = checking.peaks_of(folder / "samples" / sid, s["experiments"], self.command)
            if s["structure"]:
                made = checking.check(s, peaks, self.predict)
                compared = self._known(s, folder)  # reads the storage, so not while others wait for the lock
        except Exception:
            log.exception("cannot check an uploaded sample")
            error = "This sample could not be checked"
        with self.lock:
            try:
                b = self._load(folder)
                fresh = self._sample(b, sid)
            except Gone:
                return
            if fresh["experiments"] != s["experiments"]:
                return  # merged or split meanwhile: again
            if error:
                fresh["error"] = error
            else:
                kept.write_text(json.dumps(peaks), encoding="utf-8")
                fresh.update(has_peaks=True, unreadable=nmrxiv.problem_with(folder / "samples" / sid, fresh["experiments"]))
                if made and (fresh["structure"] or {}).get("inchikey") == s["structure"]["inchikey"]:
                    (results / f"{sid}.report.json").write_text(json.dumps(made, ensure_ascii=False), encoding="utf-8")
                    fresh.update(verdict=made["verdict"], scores=checking.scores(made), notes=made["samples"][0]["notes"], tries=0, **compared)
            self._save(folder, b)

    def _known(self, sample: dict, folder: Path) -> dict:
        """What the dataset has of this compound. If nobody can tell, the sample is held back."""
        try:
            return {"in_dataset": self.known(sample, folder / "samples" / sample["id"]), "not_compared": False}
        except Exception:
            log.exception("cannot compare an upload with the dataset")
            return {"in_dataset": [], "not_compared": True}

    def set_paper(self, person: str, batch: str, doi: str) -> None:
        """The paper that the samples are from. Only the comparison of the samples with each other is made again."""
        self._change(self.folder(person, batch), lambda b: b.update(doi=doi))
        self.wake_comparison.set()

    def compare_samples(self) -> bool:
        """Looks for exchanged spectra in one upload. False if there was nothing to do. It has a thread of its own, so that no check waits for it."""
        for folder in self._folders():
            try:
                b = self._load(folder)
                state = comparable(b)
                before = b.get("compared", {})
                if not state or state == before.get("of") and not before.get("failed"):
                    continue
                reports = {s["id"]: json.loads((folder / "results" / f"{s['id']}.report.json").read_text(encoding="utf-8")) for s in b["samples"] if s["structure"] and s["verdict"]}
                uploaded = [r for s in b["samples"] if s["id"] in reports and (r := neighbours.of_upload(s, reports[s["id"]]))]
                ours = self.of_paper(b["doi"]) if b.get("doi") and uploaded else []
                found = {"of": state, "ours": len(ours), "exchanges": neighbours.exchanges(uploaded, ours)}
            except (Gone, FileNotFoundError):  # deleted or changed meanwhile
                continue
            except Exception:
                log.exception("cannot compare the samples of an upload")
                found = {"of": state, "ours": None, "exchanges": {}, "failed": True}  # tried again after the next check, or after the pause

            def change(b: dict, found: dict = found) -> None:
                if comparable(b) == found["of"]:
                    b["compared"] = found

            self._change(folder, change)
            if not found.get("failed"):
                return True
        return False

    def compare_again(self) -> None:
        for folder in self._folders():
            try:
                waiting = [s for s in self._load(folder)["samples"] if s.get("not_compared")]
            except Gone:
                continue
            for s in waiting:
                found = self._known(s, folder)

                def change(b: dict, s: dict = s, found: dict = found) -> None:
                    fresh = next((x for x in b["samples"] if x["id"] == s["id"]), None)
                    if fresh and fresh.get("not_compared") and fresh["structure"] == s["structure"] and fresh["experiments"] == s["experiments"]:
                        fresh.update(found)

                self._change(folder, change)

    def clean(self) -> None:
        """Deletes uploads of more than DAYS days, except those on their way to nmrXiv, and parts that stopped arriving."""
        oldest = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=DAYS)).isoformat(timespec="seconds")
        with self.lock:
            for folder in self._folders():
                b = self._load(folder)
                if b["created"] < oldest and not any((s["submission"] or {}).get("state") in {QUEUED, SENT} for s in b["samples"]):
                    shutil.rmtree(folder, ignore_errors=True)
                    continue
                left = [part for part, p in b["parts"].items() if p["state"] == "sending" and self._is_abandoned(folder / "arriving" / part)]
                for part in left:
                    del b["parts"][part]
                    (folder / "arriving" / part).unlink(missing_ok=True)
                if left:
                    self._save(folder, b)

    @staticmethod
    def _is_abandoned(file: Path) -> bool:
        return not file.exists() or time.time() - file.stat().st_mtime > ABANDONED

    # Submitting

    def sign_in(self, person: str, token: str) -> str:
        if not self.can_submit:
            raise Changed("Submitting to nmrXiv is not switched on")
        name = self.to.who(token)
        self.accounts.put(person, token, name)
        self.wake_sender.set()
        return name

    def leave(self, person: str, back: str) -> str:
        """The page of nmrXiv where the person agrees to connect their account."""
        if not self.can_submit or not self.to.features().get("connect"):
            raise Changed("This nmrXiv cannot connect accounts yet. Please use an API token.")
        return self.to.door(*self.accounts.leave(person, back), is_orcid(person))

    def come_back(self, person: str, state: str, code: str) -> str:
        """Connects the account, and gives the page where the person was. Why it did not work is told there."""
        verifier, back = self.accounts.come_back(person, state)
        try:
            if not verifier or not code:
                raise nmrxiv.Problem("The account was not connected. Please try again.")
            self.sign_in(person, self.to.exchange(code, verifier))
            self.trouble.pop(person, None)
        except (nmrxiv.Problem, Changed) as e:
            self.trouble[person] = str(e)
        return back

    def sign_out(self, person: str) -> None:
        token, _ = self.accounts.get(person)
        self.accounts.remove(person)
        if token and self.to:
            try:
                self.to.revoke(token)
            except nmrxiv.Problem:
                pass  # the person can remove it in nmrXiv too

    def signed_in(self, person: str) -> str:
        return self.accounts.get(person)[1]

    def submit(self, person: str, batch: str, sids: list[str], details: dict) -> None:
        """After the person has confirmed exactly these samples. The rules are checked here again, whatever the page showed."""
        if not self.can_submit:
            raise Changed("Submitting to nmrXiv is not switched on")
        if not self.signed_in(person):
            raise Changed("Connect your nmrXiv account first")
        together = details.get("publish_as") == "project"
        if together and not self.to.features().get("publications"):
            raise Changed("This nmrXiv takes only single samples")
        folder = self.folder(person, batch)
        with self.lock:
            b = self._load(folder)
            chosen = [self._sample(b, sid) for sid in dict.fromkeys(sids)]
            if wrong := next((f"{s['name']}: {why}" for s in chosen if (why := self._obstacle(s))), ""):
                raise Changed(wrong)
            if together and len({folder_name(s["name"]).lower() for s in chosen}) < len(chosen):
                raise Changed("Two of the samples have the same name. Please rename one")
            b["details"] = details
            # The same id at every attempt: nmrXiv then updates what it has, and refuses what it has published, so nothing appears twice.
            # Other samples make another publication.
            group = "p" + hashlib.sha256(" ".join(sorted(s["id"] for s in chosen)).encode()).hexdigest()[:10]
            for s in chosen:
                s["submission"] = {"state": QUEUED, "id": f"{nmrxiv.SENDER}-{batch}-{group if together else s['id'].lower()}", "details": details, "confirmed": now(), "sent": "", "failing": "", "file": "",
                                   "status": "", "error": "", "url": "", "doi": "", "identifier": "", "project": None}
            self._save(folder, b)
        self.wake_sender.set()

    def submissions(self) -> list[tuple[Path, str, list[dict]]]:
        """What is under way, each with its samples: one, or all of a publication."""
        with self.lock:
            found = {}
            for folder in self._folders():
                b = self._load(folder)
                for s in b["samples"]:
                    if (s["submission"] or {}).get("state") in {QUEUED, SENT}:
                        found.setdefault(s["submission"]["id"], (folder, b["person"], []))[2].append(s)
            return list(found.values())

    def deliver(self) -> None:
        """One round: sends what is waiting and asks how the rest is doing."""
        for folder, person, samples in self.submissions():
            token = self.accounts.get(person)[0]
            if not token:
                continue
            sub = samples[0]["submission"]
            if sub["state"] == QUEUED:
                self._send(folder, person, samples, token)
            elif time.monotonic() - self.asked.get(sub["id"], -WAIT) >= WAIT:
                self.asked[sub["id"]] = time.monotonic()
                self._ask(folder, person, samples, token)

    def _update(self, folder: Path, samples: list[dict], **new) -> None:
        def change(b: dict) -> None:
            for s in samples:
                self._sample(b, s["id"])["submission"].update(new)

        self._change(folder, change)
        for s in samples:
            s["submission"].update(new)

    def _note(self, folder: Path, person: str, samples: list[dict], **new) -> None:
        self._update(folder, samples, **new)
        for s in samples:
            sub = s["submission"]
            together = sub["details"].get("publish_as") == "project"
            project = sub.get("project") or {}
            try:
                self.record(person, {"id": f"{sub['id']}-{s['id'].lower()}" if together else sub["id"], "state": sub["state"], "at": now(), "confirmed": sub["confirmed"], "name": s["name"],
                                     "inchikey": s["structure"]["inchikey"], "verdict": s["verdict"], "scores": s["scores"], "reason": s["reason"], "licence": sub["details"]["licence"],
                                     **({"publication": project.get("doi") or sub["id"]} if together else {}), **({"release_date": sub["details"]["release_date"]} if sub["details"].get("release_date") else {}),
                                     **{k: sub[k] for k in ("error", "url", "doi", "identifier") if sub[k]}})
            except Exception:
                log.exception("a submission was not recorded")

    def _send(self, folder: Path, person: str, samples: list[dict], token: str) -> None:
        sub = samples[0]["submission"]
        name = sub["file"] or nmrxiv.new_name()
        packed = folder / f".work-{samples[0]['id']}.zip"
        try:
            nmrxiv.pack([(folder / "samples" / s["id"], s, assigned.current(folder, s), folder / "extras" / s["id"]) for s in samples], sub["details"], packed)
            self._update(folder, samples, file=name)
            link = self.outbox.put(name, packed)
            try:
                self.to.send(sub["id"], link, token, sub["details"])
            except nmrxiv.Unclear:
                pass  # sent, perhaps: the next question to nmrXiv will tell
            self._note(folder, person, samples, state=SENT, sent=now())
        except nmrxiv.Problem as e:
            self._end(folder, person, samples, state=FAILED, error=str(e))
        except Exception:
            log.exception("cannot send a sample to nmrXiv")
            self._end(folder, person, samples, state=FAILED, error="The sample could not be handed over")
        finally:
            packed.unlink(missing_ok=True)

    def _ask(self, folder: Path, person: str, samples: list[dict], token: str) -> None:
        sub = samples[0]["submission"]
        waited = since(sub["sent"])
        try:
            found = self.to.state(sub["id"], token)
        except nmrxiv.Unclear:
            return
        except nmrxiv.Problem:
            self.accounts.remove(person)  # the page asks them to connect again
            return
        status = found["status"]
        if status in {"PUBLISHED", "EMBARGO"}:
            by_name = {f["name"]: f for f in found["samples"]}
            for s in samples:
                there = by_name.get(folder_name(s["name"])) or (found["samples"][0] if len(samples) == 1 and found["samples"] else {})
                self._update(folder, [s], status=status, project=found["project"], url=there.get("url", "") if status == "PUBLISHED" else "", **{k: there.get(k, "") for k in ("doi", "identifier")})
            self._end(folder, person, samples, state=PUBLISHED if status == "PUBLISHED" else EMBARGO)
        elif status == "FAILED" and sub["failing"] and since(sub["failing"]) > PATIENCE:
            self._end(folder, person, samples, state=FAILED, status=status, error="nmrXiv could not process the sample")
        elif status == "UNKNOWN" and waited > PATIENCE:
            self._end(folder, person, samples, state=FAILED, status=status, error="nmrXiv did not receive the sample")
        elif waited > MOST_WAIT:
            self._end(folder, person, samples, state=FAILED, status=status, error="nmrXiv has not published it. Its validation may have found something: see your drafts in nmrXiv. Delete the draft there before you submit again, or it could be published twice")
        elif status != sub["status"]:
            self._update(folder, samples, status=status, failing=now() if status == "FAILED" else "")

    def _end(self, folder: Path, person: str, samples: list[dict], **new) -> None:
        self._note(folder, person, samples, **new)
        if name := samples[0]["submission"]["file"]:
            try:
                self.outbox.remove(name)
            except Exception:
                log.exception("a file for nmrXiv was not removed")

    # Threads

    def start(self) -> None:
        def forever(step: Callable[[], bool | None], wake: threading.Event, pause: float) -> None:
            while True:
                wake.clear()
                try:
                    if step():
                        continue
                except Exception:
                    log.exception("uploads")
                wake.wait(pause)

        def tidy() -> bool:
            if self.work():
                return True
            self.compare_again()
            self.clean()
            return False

        threading.Thread(target=forever, args=[tidy, self.wake, 600], daemon=True, name="uploads").start()
        threading.Thread(target=forever, args=[self.compare_samples, self.wake_comparison, 600], daemon=True, name="comparison").start()
        if self.can_submit:
            threading.Thread(target=forever, args=[self.deliver, self.wake_sender, WAIT / 2], daemon=True, name="nmrxiv").start()


def of_signals(checksums: dict[str, str]) -> set[str]:
    """Those of the measured signals, by which the same measurement is recognised, and of processed spectra. Empty files are all alike."""
    signal = re.compile(r"(^|/)(fid|ser|1r|2rr|[^/]+\.(jdf|jdx|dx|jcamp))$", re.I)
    return {checksum.lower() for name, checksum in checksums.items() if signal.search(name)} - {hashlib.sha256().hexdigest()}


def raw_checksums(folder: Path) -> set[str]:
    return of_signals({p.relative_to(folder).as_posix(): sha256(p) for p in folder.rglob("*") if p.is_file()})
