"""Open the anonymised copies with nmr-cli, the reader behind NMRium."""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
from pathlib import Path

from app.modules.dataset.common import UsageError, natural
from app.modules.dataset.registry import pick, read_csv

TIMEOUT_SECONDS = 600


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


def parse(folder: Path, command: list[str], full: bool = False, peaks: bool = True) -> tuple[dict, list[str]]:
    """The NMRium state of the folder, without the spectra's points, and the errors met.

    With `full` the spectra are processed, peaks are picked and pictures taken, as nmrXiv does it for its bags.
    """
    options = ["--auto-processing", "--capture-snapshot", *(["--auto-detection"] if peaks else [])] if full else []
    try:
        result = subprocess.run([*command, "parse-spectra", "--dir-path", str(folder), *options],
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
    logs = output.get("logs") or []
    return output, [str(log.get("message", ""))[:200] for log in logs if log.get("levelLabel") in {"error", "fatal"}]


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
