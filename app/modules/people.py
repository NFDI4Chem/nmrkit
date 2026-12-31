"""Who uses the dataset browser: people with a name that we gave them, and newcomers, who are known by their ORCID iD."""
import re

ORCID = re.compile(r"\d{4}-\d{4}-\d{4}-\d{3}[\dX]")


def is_orcid(text: str) -> bool:
    """Whether this is an ORCID iD, by its last digit too."""
    if not ORCID.fullmatch(text):
        return False
    total = 0
    for digit in text.replace("-", "")[:-1]:
        total = (total + int(digit)) * 2
    return "0123456789X"[(12 - total % 11) % 11] == text[-1]


def is_newcomer(name: str) -> bool:
    """Anybody can sign in with ORCID. What newcomers save is kept, but does not count as a confirmation, and they cannot change metadata."""
    return bool(ORCID.fullmatch(name))
