"""The interactive page: one file without anything from outside, so that it also works behind a login and offline."""

from __future__ import annotations

from pathlib import Path

TEMPLATE = Path(__file__).with_name("page.html")


def page(numbers: str) -> str:
    """`numbers` is the JSON of run.analyse. "<" is escaped, so that no compound name can end the script."""
    return TEMPLATE.read_text(encoding="utf-8").replace("/*DATA*/null", numbers.replace("<", "\\u003c"), 1)
