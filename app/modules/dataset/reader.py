"""Open the anonymised copies with nmr-cli, the reader behind NMRium."""

from __future__ import annotations

import contextlib
import json
import os
import queue
import re
import shlex
import subprocess
import tempfile
import threading
import urllib.request
from pathlib import Path

from app.modules.dataset.common import UsageError, natural
from app.modules.dataset.registry import pick, read_csv

TIMEOUT_SECONDS = 600
FOLDERS_PER_READER = 20  # a new process then, so that memory it did not give back does not add up
MISSING = "{} not found. Install app/scripts/nmr-cli, or set NMR_CLI to the command that starts it"


def find_spectra(value) -> list | None:
    """The list of spectra, wherever the NMRium version puts it."""
    if not isinstance(value, dict):
        return None
    if isinstance(value.get("spectra"), list):
        return value["spectra"]
    return next((s for s in map(find_spectra, value.values()) if s is not None), None)


def experiments_in(folder: Path) -> list[str]:
    """The experiments of an anonymised copy: '1', '2', 'jcamp/1.jdx', 'jeol/1.jdf'."""
    found = [p.parent for name in ("acqus", "procpar") for p in folder.glob(f"*/{name}")]
    found += [*folder.glob("jcamp/*.jdx"), *folder.glob("jeol/*.jdf")]
    return [p.as_posix() for p in sorted((p.relative_to(folder) for p in found), key=natural)]


def reader_command() -> list[str]:
    return shlex.split(os.environ.get("NMR_CLI", "nmr-cli"))


def check_viewer() -> None:
    """Stop before a long run if the NMRium page that draws the pictures does not answer."""
    if not (url := os.environ.get("BASE_NMRIUM_URL")):
        return
    try:
        urllib.request.urlopen(url, timeout=30).close()
    except (OSError, ValueError) as e:
        raise UsageError(f"no pictures possible: BASE_NMRIUM_URL {url} does not answer ({e})")


class Reader:
    """One nmr-cli that reads folder after folder. Starting it and its browser takes longer than reading most samples."""

    def __init__(self, command: list[str]):
        self.command, self.process, self.read = command, None, 0

    def start(self) -> None:
        self.errors = tempfile.TemporaryFile()
        try:
            self.process = subprocess.Popen([*self.command, "serve-spectra"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.errors)
        except FileNotFoundError:
            raise UsageError(MISSING.format(self.command[0]))
        self.read = 0

    def stop(self, kill: bool = False) -> None:
        process, self.process = self.process, None
        if process is None:
            return
        if kill:
            process.kill()
        with contextlib.suppress(OSError):  # it is gone already
            process.stdin.close()
        try:
            process.wait(30)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        process.stdout.close()
        self.errors.close()

    def parse(self, folder: Path, options: dict, hints: dict) -> tuple[dict, list[str]]:
        """Like parse() below. `hints` is what nmr-cli should know about the sample, see its --hints."""
        if self.process is None or self.read >= FOLDERS_PER_READER:
            self.stop()
            self.start()
        self.read += 1
        with tempfile.TemporaryDirectory(prefix="read-") as work:
            answer_file, hints_file = Path(work) / "nmrium.json", Path(work) / "hints.json"
            hints_file.write_text(json.dumps(hints), encoding="utf-8")
            wanted = {"dir": str(folder.absolute()), "o": str(answer_file), "hints": str(hints_file), **options}
            late = threading.Event()
            alarm = threading.Timer(TIMEOUT_SECONDS, lambda process: (late.set(), process.kill()), [self.process])
            alarm.start()
            try:
                self.process.stdin.write(json.dumps(wanted).encode() + b"\n")
                self.process.stdin.flush()
                line = self.process.stdout.readline()
            except OSError:
                line = b""
            finally:
                alarm.cancel()
            if not line:
                code = self.process.wait()
                self.errors.seek(0)
                said = self.errors.read()
                self.stop(kill=True)
                return {}, ["nmr-cli timed out" if late.is_set() else failure(said, code)]
            answer = json.loads(line)
            if "error" in answer:
                return {}, [f"nmr-cli failed: {answer['error'][:200]}"]
            return result_of(answer_file.read_bytes())


class Readers:
    """As many readers as there are samples being read at the same time. Close it to stop them."""

    def __init__(self, command: list[str]):
        self.command, self.idle = command, queue.SimpleQueue()

    def __enter__(self) -> Readers:
        return self

    def __exit__(self, *_) -> None:
        while not self.idle.empty():
            self.idle.get().stop()

    def parse(self, folder: Path, options: dict, hints: dict) -> tuple[dict, list[str]]:
        try:
            reader = self.idle.get_nowait()
        except queue.Empty:
            reader = Reader(self.command)
        try:
            return reader.parse(folder, options, hints)
        finally:
            self.idle.put(reader)


def failure(stderr: bytes, code: int) -> str:
    reason = re.search(r"^\w*Error: .*", stderr.decode("utf-8", "replace"), re.M)
    return f"nmr-cli failed: {reason.group(0)[:200] if reason else f'exit code {code}'}"


def result_of(raw: bytes) -> tuple[dict, list[str]]:
    try:
        output = json.loads(raw)
    except ValueError:
        return {}, ["nmr-cli gave no result"]
    logs = output.get("logs") or []
    return output, [str(log.get("message", ""))[:200] for log in logs if log.get("levelLabel") in {"error", "fatal"}]


def parse(folder: Path, command: list[str]) -> tuple[dict, list[str]]:
    """The NMRium state of the folder, without the spectra's points, and the errors met."""
    try:
        result = subprocess.run([*command, "parse-spectra", "--dir-path", str(folder)], capture_output=True, timeout=TIMEOUT_SECONDS)
    except FileNotFoundError:
        raise UsageError(MISSING.format(command[0]))
    except subprocess.TimeoutExpired:
        return {}, ["nmr-cli timed out"]
    if result.returncode:
        return {}, [failure(result.stderr, result.returncode)]
    return result_of(result.stdout)


def read_problems(folder: Path, command: list[str]) -> list[str]:
    """Why nmr-cli cannot open everything in the folder; empty if it can."""
    output, problems = parse(folder, command)
    found, expected = len(find_spectra(output) or []), len(experiments_in(folder))
    if output and found < expected:
        problems.append(f"{found} of {expected} spectra opened")
    return problems


def verify(a, rules) -> int:
    root = Path(a.root)
    command = reader_command()
    rows = read_csv(root / "original" / "index.csv")
    if a.all:
        rows = [r for r in rows if r["anonymised"] == "clean"]
    bad = 0
    rows = pick(rows, a)
    for row in rows:
        folder = root / "anonymised" / row["id"]
        problems = read_problems(folder, command) if folder.is_dir() else ["no anonymised copy"]
        bad += bool(problems)
        print(f"{row['id']}  " + ("UNREADABLE  " + "; ".join(problems[:5]) if problems else "opens"))
    print(f"{len(rows)} checked, {bad} with problems")
    return 1 if bad else 0
