"""Open the anonymised copies with nmr-cli, the reader behind NMRium."""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
from pathlib import Path

from app.modules.dataset.common import UsageError
from app.modules.dataset.registry import pick, read_csv

TIMEOUT_SECONDS = 600


def find_spectra(value) -> list | None:
    """The list of spectra, wherever the NMRium version puts it."""
    if not isinstance(value, dict):
        return None
    if isinstance(value.get("spectra"), list):
        return value["spectra"]
    return next((s for s in map(find_spectra, value.values()) if s is not None), None)


def expected_spectra(folder: Path) -> int:
    return len(list(folder.glob("*/acqus"))) + len(list(folder.glob("jcamp/*.jdx")))


def reader_command() -> list[str]:
    return shlex.split(os.environ.get("NMR_CLI", "nmr-cli"))


def parse(folder: Path, command: list[str]) -> tuple[dict, list[str]]:
    """The NMRium state of the folder, without the spectra's points, and why it is not complete."""
    try:
        result = subprocess.run([*command, "parse-spectra", "--dir-path", str(folder)],
                                capture_output=True, timeout=TIMEOUT_SECONDS)
    except FileNotFoundError:
        raise UsageError(f"{command[0]} not found. Install app/scripts/nmr-cli, or set NMR_CLI to the command that starts it")
    except subprocess.TimeoutExpired:
        return {}, ["nmr-cli timed out"]
    if result.returncode:
        reason = re.search(r"^\w*Error: .*", result.stderr.decode("utf-8", "replace"), re.M)
        return {}, [f"nmr-cli failed: {reason.group(0)[:200] if reason else f'exit code {result.returncode}'}"]
    try:
        output = json.loads(result.stdout)
    except ValueError:
        return {}, ["nmr-cli gave no result"]
    problems = [str(log.get("message", ""))[:200] for log in output.get("logs") or [] if log.get("levelLabel") in {"error", "fatal"}]
    found, expected = len(find_spectra(output) or []), expected_spectra(folder)
    if found < expected:
        problems.append(f"{found} of {expected} spectra opened")
    return output, problems


def read_problems(folder: Path, command: list[str]) -> list[str]:
    """Why nmr-cli cannot open everything in the folder; empty if it can."""
    return parse(folder, command)[1]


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
