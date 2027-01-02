"""What the page looks up for the authors and the citation, in the places where nmrXiv does: Crossref, DataCite, ORCID and ROR.

They get what was typed, and nothing about the person. Where a proxy keeps this server from Crossref, the page asks it itself, as the pages of nmrXiv do, and sends the
answer here to be read.
"""

from __future__ import annotations

import html
import json
import re
import urllib.error
import urllib.parse
import urllib.request

PATIENCE = 12  # seconds
MOST = 2_000_000  # bytes of an answer
HEADERS = {"Accept": "application/json", "User-Agent": "nmrkit"}


class Unreachable(Exception):
    """The other side did not answer."""


def ask(address: str) -> dict | None:
    """Their answer, or None if they do not have it."""
    try:
        with urllib.request.urlopen(urllib.request.Request(address, headers=HEADERS), timeout=PATIENCE) as answer:
            found = json.loads(answer.read(MOST))
            return found if isinstance(found, dict) else None
    except urllib.error.HTTPError as e:
        if e.code in {400, 404}:
            return None
        raise Unreachable from e
    except (OSError, ValueError) as e:
        raise Unreachable from e


def plain(text) -> str:
    """Titles come with markup, such as <i>."""
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]{0,200}>", "", str(text or "")))).strip()


def orcid_in(text) -> str:
    found = re.search(r"\d{4}-\d{4}-\d{4}-\d{3}[\dX]", str(text or ""))
    return found[0] if found else ""


def first(items) -> dict:
    return items[0] if isinstance(items, list) and items and isinstance(items[0], dict) else {}


def _person(given: str, family: str, orcid: str, affiliation: str, ror: str = "") -> dict:
    return {"given": plain(given)[:100], "family": plain(family)[:100], "orcid": orcid_in(orcid), "affiliation": plain(affiliation)[:300], "ror": ror if ror.startswith("https://ror.org/") else ""}


def _said(title: str, authors: list[dict | str], text: str, doi: str) -> dict:
    """A group among the authors is given by its name. It stands in the citation, but is no person to list as an author of the data."""
    names = ", ".join(plain(a) if isinstance(a, str) else f"{a['family']} {''.join(w[0] for w in re.split(r'[ -]+', a['given']) if w)}".strip() for a in authors)
    return {"citation": {"title": plain(title)[:500], "authors": names[:2000], "text": plain(text)[:500], "doi": doi}, "authors": [a for a in authors if not isinstance(a, str)][:50]}


def of_crossref(doi: str, found: dict) -> dict:
    authors = [_person(a.get("given", ""), a["family"], a.get("ORCID", ""), first(a.get("affiliation")).get("name", "")) if a.get("family") else str(a["name"])
               for a in found.get("author") or [] if a.get("family") or a.get("name")]
    year = ((found.get("issued") or {}).get("date-parts") or [[None]])[0][0]
    volume = found.get("volume") or ""
    if volume and found.get("issue"):
        volume = f"{volume}({found['issue']})"
    text = ", ".join(str(p) for p in [(found.get("container-title") or [""])[0], year, volume, found.get("page") or found.get("article-number")] if p)
    return _said((found.get("title") or [""])[0], authors, text, doi)


def of_datacite(doi: str, found: dict) -> dict:
    authors = [_person(a.get("givenName", ""), a["familyName"], " ".join(str(i.get("nameIdentifier")) for i in a.get("nameIdentifiers") or []),
                       str((a.get("affiliation") or [""])[0])) if a.get("familyName") else str(a["name"])
               for a in found.get("creators") or [] if a.get("familyName") or a.get("name")]
    publisher = found.get("publisher")
    publisher = publisher.get("name") if isinstance(publisher, dict) else publisher
    return _said(first(found.get("titles")).get("title", ""), authors, ", ".join(str(p) for p in [publisher, found.get("publicationYear")] if p), doi)


def article(doi: str, crossref: bool = True) -> dict | None:
    """Title, authors and journal of a DOI. Without `crossref` only from DataCite, when the page knows that Crossref does not have it."""
    quoted = urllib.parse.quote(doi, safe="")
    if crossref and (found := ask(f"https://api.crossref.org/works/{quoted}")):
        return of_crossref(doi, found.get("message") or {})
    if found := ask(f"https://api.datacite.org/dois/{quoted}"):
        return of_datacite(doi, (found.get("data") or {}).get("attributes") or {})
    return None


def person(orcid: str) -> dict | None:
    """Name and present affiliation, as far as the person made them public."""
    found = ask(f"https://pub.orcid.org/v3.0/{orcid}/record")
    name = ((found or {}).get("person") or {}).get("name") or {}
    if not name:
        return None
    jobs = [first(g.get("summaries")).get("employment-summary") or {} for g in (((found.get("activities-summary") or {}).get("employments") or {}).get("affiliation-group") or [])]
    there = (next((j for j in jobs if not j.get("end-date")), None) or {}).get("organization") or {}
    known = there.get("disambiguated-organization") or {}
    ror = known.get("disambiguated-organization-identifier") or "" if known.get("disambiguation-source") == "ROR" else ""
    return _person((name.get("given-names") or {}).get("value", ""), (name.get("family-name") or {}).get("value", ""), orcid, there.get("name", ""), ror)


def organisations(wanted: str) -> list[dict]:
    """Up to eight, each with its name, where it is, and its ROR."""
    found = ask("https://api.ror.org/v2/organizations?" + urllib.parse.urlencode({"query": wanted})) or {}
    out = []
    for item in (found.get("items") or [])[:8]:
        names = item.get("names") or []
        name = next((n["value"] for n in names if "ror_display" in (n.get("types") or [])), "")
        place = first(item.get("locations")).get("geonames_details") or {}
        if name and str(item.get("id", "")).startswith("https://ror.org/"):
            out.append({"name": name, "place": ", ".join(filter(None, [place.get("name"), place.get("country_name")])), "ror": item["id"]})
    return out
