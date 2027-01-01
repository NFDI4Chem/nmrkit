"""What the parts of an upload share."""

from __future__ import annotations

import datetime as dt


class Gone(KeyError):
    """There is no such upload, or not of this person."""


class Changed(ValueError):
    """The step does not fit to the state of the sample; the text is for the person."""


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def new_sample(number: int, found: dict) -> dict:
    return {"id": f"S{number:03}", "folder": found["folder"], "name": found["name"], "compound": "", "experiments": found["experiments"], "extras": found.get("extras", []),
            "structures": [], "structure": None, "verdict": "", "scores": {}, "notes": [], "error": "", "unreadable": "", "reason": "", "left_out": False, "tries": 0,
            "has_peaks": False, "in_dataset": [], "assigned": {}, "submission": None}
