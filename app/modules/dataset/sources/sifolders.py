"""Which compound a spectrum in the supporting files of a paper belongs to, judged by its path.

Authors name folders by the compound's number in the paper (3aa), next to nuclei, experiments, lab codes and dates in
any order: 'FID/3aa/3aa-13C/2', '1H-NMR/3aa_PROTON_01.fid', '12/AKR-02-53_Proton-1-1.jdf'. Everything that carries the
same number is one sample. Without a number, the folder's own words keep spectra together, and nothing is guessed.
"""

from __future__ import annotations

import collections
import dataclasses
import re
import unicodedata

from app.modules.dataset.common import JCAMP_EXT, is_junk

RAW = {"fid", "ser", "acqus"}
SINGLE = JCAMP_EXT | {".jdf"}
MOST_LOOSE = 10  # spectra that lie side by side and may be one sample although no name says so
MOST_NAMED = 40  # the same for a name without a number
OTHER_LABEL = re.compile(r"^(?:[A-Z]{1,2}\d{1,3}[A-Za-z]?'?|[IVX]{1,5}[a-z]?|[Ii]nt-?\d{1,2}[a-z]?|\d{1,2}[_.]\d{1,2})$")  # used only if it is the whole name
SUFFIX = re.compile(r"\.(?:fid|jdf|jdx|dx|jcamp|zip|mnova|pdf|cdx|cdxml|mol|sdf|esp)$", re.I)
PRIME = str.maketrans(dict.fromkeys("′’‘´`ʹ", "'") | {"″": "''", "”": "''", '"': "''"} | dict.fromkeys("–—−‐‑～", "-") | {"~": "-"})

# Words of an experiment. The first group is case sensitive, because 1h and 13c can be compounds.
NUCLEUS = r"(?:1H|2H|13C|19F|31P|11B|15N|29Si|77Se|7Li|119Sn|195Pt|125Te|27Al)"
NOISE_CASE = re.compile(
    rf"(?<![A-Za-z0-9]){NUCLEUS}(?:\s*\{{\s*1?H\s*\}})?(?:[\s_-]*NMR)?(?![a-z0-9])"
    r"|(?<![A-Za-z0-9])(?:H1|C13|F19|P31|B11|[HCFPB])(?:[\s_-]*NMR)(?![a-z])"
    r"|(?<![A-Za-z0-9])(?:H1|C13|F19|P31|B11|[12]D)(?![A-Za-z0-9])"
    # a single letter is a nucleus after a compound number, but not in 'hancinone C'
    r"|(?:(?<=\d[-_ ])|(?<=\d[a-z'][-_ ])|(?<=\d[a-z][a-z'][-_ ]))(?:H|C|F|P|B|N)(?![A-Za-z0-9])"
    r"|(?<=[A-Za-z0-9]_)(?:H|C|F|P)(?![A-Za-z0-9])|^(?:H|C|F|P|B)(?=[-_ ]|$)")
NOISE = re.compile(
    r"\d{2,3}(?:\.\d+)?[\s_-]*mhz|(?<!\d)(?:19|20)\d{6}(?!\d)|(?<!\d)(?:19|20)\d\d[-_.]\d{1,2}[-_.]\d{1,2}(?!\d)"
    r"|(?<![a-z0-9])(?:cdcl3|cd2cl2|dmso(?:[-_ ]?d6)?|cd3od|meod|methanol-d4|acetone-d6|c6d6|d2o|cd3cn|thf-d8|toluene-d8)(?![a-z0-9])"
    r"|(?<![a-z])(?:proton|carbon|fluorine|phosphorus|boron|g?cosy|(?:g|ed)?hsqc|hmqc|g?hmbc|noesy(?:1d)?|roesy|tocsy|dept|dpt|apt|nosy|noe|"
    r"inadequate|jmod)(?:[-_ ]?(?:45|90|135)(?!\d))?(?:ad)?(?:[-_]\d{1,2}(?![0-9a-z])){0,2}(?![a-z])"
    r"|(?<![a-z])(?:1h|13c|19f|31p|11b|[hcfpb])[-_ ]?nmrs?(?![a-z])|(?<![a-z])(?:[12]d[-_ ]?)?nmrs?(?![a-z])", re.I)
CONTAINER = re.compile(r"(?<![a-z])(?:fids?|raw|data|files?|publications?|spectra|spectrum|original|supporting|information|part|scheme|table|"
                       r"fig(?:ure)?|folder|series|set|batch|final|revis\w*|manuscript|joc|jo|ol|np|si|new|all|compounds)(?![a-z])", re.I)
COUNTED = re.compile(r"(?<![a-z])(?:fids?|part|scheme|table|fig(?:ure)?|folder|series|set|batch|page|publications?|revis\w*|paper|run)[\s_#.-]*\d{1,3}(?![0-9a-z])", re.I)
PREFIX = re.compile(r"(?<![a-z])(?:compounds?|compd|comp|cmpd|cpds?|products?|substrates?|no\.|entry|of|for)[\s_.#-]*(?=[a-z]{0,2}\d)|#(?=\s*[a-z]?\d)", re.I)

SPARE = re.compile(r"^(?:[hcfpnсezrs]|\d{1,3}[hcfpn])$", re.I)  # nuclei with typing errors, and what qualifier() reads
ORDINARY = re.compile(r"(?<![a-z])(?:in|copy|repeat|pure|purified|expanded|zoom|full|char\w*|decoupled|coupled|dec|cpd|hr|lr|recryst\w*)(?![a-z])", re.I)

STEREO = r"(?:cis|trans|syn|anti|exo|endo|rac|ent|epi|meso|major|minor|\(?[EZRSDLαβ]\)?|\(\d{0,2}[RS](?:,\s?\d{0,2}[RS])*\)|\([±+-]\))"
LABEL = r"(?:(?:SI|S|s)-?\d{1,3}[a-z]{0,2}|\d{1,3}(?:'[a-z]|[a-z]{1,2}\d{1,2}|[a-f]{4}|[a-z]{1,3}|[a-z][ABDEGI-OQ-Z]|[α-ω])|\d{1,3}[A-Z](?![A-Za-z]))'{0,3}(?:-d\d{1,2})?"
STRONG = re.compile(rf"(?:(?<=^)|(?<=[\s_(\[+]))(?:{STEREO}[-_ ])?({LABEL}|\d{{1,3}}'{{1,3}}(?!-[A-Za-z(]))(?![A-Za-z0-9'])")
IN_BRACKETS = re.compile(rf"[(\[]\s*({LABEL})\s*[)\]]\s*$")
NAME_AND_NUMBER = re.compile(r"[A-Za-z]{4}.*\(\s*(\d{1,3}'{0,3})\s*\)\s*$")  # 'ethyl benzoate (6)', but not 'SDD-128(1)'
SALT = r"-(?:HCl|HBr|TFA|TfOH|BF4|PF6|Boc|[dD]\d{1,2}|\(?[EZ]\)?)(?![A-Za-z0-9])"
WEAK = re.compile(rf"^(?:{STEREO}[-_ ])?(\d{{1,3}})(?=$|[\s()]|_(?!\d)|{SALT})")
RANGE = re.compile(r"(?<![A-Za-z0-9])\d{1,3}[A-Za-z]{0,3}'*\s*(?:-|to)\s*(?:\d{1,3}[A-Za-z]{0,3}|[a-z]{1,2})'*(?![A-Za-z0-9])")  # but not 6a-Ts
UNIT = re.compile(r"^\d+(?:min|mg|ml|mm|nm|eq|st|nd|rd|th|hz|hr|hrs|ul|um|ppm|mol)$", re.I)
NUCLEUS_LIKE = re.compile(r"^(?:1h|2h|13c|19f|31p|11b|15n|1d|2d|3d)$|^(?:1[2-9]|[2-9]\d)h$|^\d{1,3}[HCFP]$")
QUALIFIER = re.compile(r"(?<![a-z])(cis|trans|syn|anti|alpha|beta|exo|endo|rac|racemic|ent|epi|meso|major|minor|crude|mixture)(?![a-z])"
                       r"|(?<![a-z])(major|minor)(?=dia|iso)", re.I)
LETTER_BEFORE = r"(?:^|[\s_(])\(?([DLEZαβ]|\d{0,2}[RS](?:,\s?\d{0,2}[RS])*|[±+-](?=\)))\)?-(?=%s)"
LETTER_AFTER = r"%s(?:[-_ ]?\(([EZRS])\)|-([EZ])(?![A-Za-z0-9]))"


@dataclasses.dataclass(frozen=True)
class Place:
    """Where a spectrum belongs. Only a place that is `sure` can have the structure the paper gives for the number."""

    key: str  # equal for all spectra of a sample
    label: str = ""  # the compound's number in the paper, if there is one
    qualifier: str = ""  # an isomer or a mixture under the same number
    sure: bool = True  # no other sample has this number too, and the folder names agree
    most: int = 0  # more spectra than this under one key are not one sample; 0 for no limit


def readable(name: str) -> str:
    """A member name as its author saw it. Zip programs often leave out that a name is UTF-8 or GBK."""
    if not name.isascii():
        try:
            raw = name.encode("cp437")
        except UnicodeEncodeError:
            return name.replace("\\", "/")
        for encoding in ("utf-8", "gbk"):
            try:
                return raw.decode(encoding).replace("\\", "/")
            except UnicodeDecodeError:
                continue
    return name.replace("\\", "/")


def bare(part: str) -> str:
    """A folder or file name without the words that only describe the experiment."""
    text = SUFFIX.sub("", unicodedata.normalize("NFKC", part).translate(PRIME).strip())
    text = SUFFIX.sub("", text)
    text = re.sub(r"\s+", " ", text)
    text = NOISE.sub(" ", NOISE_CASE.sub(" ", text))
    return re.sub(r"\s+", " ", text).strip(" _-.,+&")


def labels_in(part: str) -> list[str]:
    """The compound numbers with a letter in a name; a number in brackets at the end follows a compound's name and wins."""
    text = PREFIX.sub(" ", bare(part)).strip()
    if m := re.fullmatch(r"(\d{1,3}) ([a-z]{1,2}|[a-z]?[A-Z])", text):
        return [m[1] + m[2]]
    if m := IN_BRACKETS.search(text):
        return [m[1]]
    found = [m[1] for m in STRONG.finditer(COUNTED.sub(" ", text))]
    found = list(dict.fromkeys(x for x in found if not UNIT.match(x)))
    if not found and (m := NAME_AND_NUMBER.search(text)):
        return [m[1]]
    return found


def rest_of(part: str, label: str) -> str:
    """What follows the number in a name: 'ac' in '6a-Ac 1H' is a derivative, 'kb12' in '6a_KB12' a lab code."""
    text = PREFIX.sub(" ", bare(part)).strip()
    at = re.search(rf"(?<![A-Za-z0-9]){re.escape(label)}(?![A-Za-z0-9'])", text)
    if not at or text[:at.start()].strip(" _([-") and text[at.end():].strip(" )]") == "":
        return ""  # a compound's name, then its number
    words = re.findall(r"[^\W\d_]+\d*|\d+[^\W\d_]+", ORDINARY.sub(" ", CONTAINER.sub(" ", text[at.end():])))
    return " ".join(w for w in words if not SPARE.match(w) and not QUALIFIER.fullmatch(w)).lower()


def marked(part: str, label: str) -> str:
    """The single letter of a variant: 'd' in '6a-D' is the deuterated compound, although 6a-d can be a range."""
    m = re.match(rf"{re.escape(label)}(?:-|[-_ ]?[\[(])([DdRSreEZI])(?:[\])]|(?=$|[-_ ]))", PREFIX.sub("", part.translate(PRIME)).strip())
    return m[1].lower() if m else ""


def is_range(part: str) -> bool:
    text = SUFFIX.sub("", part.translate(PRIME))
    return bool(RANGE.search(re.sub(r"(?<=[a-z0-9'])[-_ ](?:H|C|F|P|B|N)(?![A-Za-z0-9])", " ", text)))


def number_in(part: str) -> str:
    """A compound number without a letter, such as 'Compound 12' or '12_13C'."""
    text = bare(part)
    if COUNTED.search(text):
        return ""
    text = PREFIX.sub("", text).strip(" _-(")
    m = WEAK.match(text)
    return m[1].lstrip("0") if m else ""


def neighbours(label: str) -> set[str]:
    return {label[:-1] + chr(ord(label[-1]) + step) for step in (-1, 1)}


def qualifier(parts: list[str], label: str) -> str:
    """Isomers that share a number, as in 'cis-3ak' and 'trans-3ak'."""
    found = []
    for part in parts:
        text = part.translate(PRIME)
        found += ["d" for _ in re.finditer(rf"(?:^|[\s_(])d\d?-(?={re.escape(label)})", text)]
        if label.lower() not in text.lower() and not re.search(r"isomer|major|minor|mixture|crude|racem", text, re.I):
            continue
        found += [(m[1] or m[2]).lower() for m in QUALIFIER.finditer(text)]
        number = re.escape(label)
        found += [m[1] for m in re.finditer(LETTER_BEFORE % number, text)]
        found += [m[1] or m[2] for m in re.finditer(LETTER_AFTER % number, text)]
    return " ".join(dict.fromkeys("rac" if q == "racemic" else q for q in found))


class Grouping:
    """Assigns the spectra of one paper. It has to see all paths first: whether 1h is a compound depends on a 1g."""

    def __init__(self, roots: list[str]) -> None:
        names = {p for r in roots for p in r.split("/")}
        self.capitals = any(re.fullmatch(r"\d{1,3} [a-z]?[ADEGIJ]", p) for p in names)  # '3 C' is a compound next to '3 A'
        roots = [self.joined(r) for r in roots]  # folder of a Bruker or Varian experiment, or the path of a single-file spectrum
        self.sure = {x for r in roots for p in r.split("/") for x in labels_in(p) if not NUCLEUS_LIKE.match(x)}
        folders = [r.split("/")[:-1] for r in roots]
        self.shared = 0  # leading folders that all spectra have in common say nothing about one of them
        if len(roots) > 1:
            while all(len(f) > self.shared and f[self.shared] == folders[0][self.shared] for f in folders):
                self.shared += 1
        branches: dict[str, set[str]] = collections.defaultdict(set)
        for r in roots:
            *above, leaf = r.split("/")
            if number_in(leaf):
                branches[number_in(leaf)].add("/".join(above))
        self.repeated = {n for n, where in branches.items() if len(where) > 1}
        below: dict[str, set[str]] = collections.defaultdict(set)
        for r in roots:
            parts = r.split("/")
            for n, part in enumerate(parts):
                here = self.strong(part) or (number_in(part) if n < len(parts) - 1 else "")
                if here:
                    for k in range(1, n + 1):
                        below["/".join(parts[:k])].add(here.lower())
        # a folder with the folders of several compounds in it is not the folder of one, whatever its name says
        self.above = {f for f, labels in below.items() if len(labels - {self.strong(f.rpartition("/")[2]).lower()}) > 1}

    def joined(self, path: str) -> str:
        return "/".join(re.sub(r"^(\d{1,3}) ([a-z]?[A-Z])$", r"\1\2", p) for p in path.split("/")) if self.capitals else path

    def strong(self, part: str) -> str:
        """The one compound number in a name; none if it names several or a range."""
        found = [x for x in labels_in(part) if not NUCLEUS_LIKE.match(x) or neighbours(x) & self.sure]
        return found[0] if len({x.lower() for x in found}) == 1 else ""

    def place(self, root: str) -> Place:
        """The sample of one spectrum, judged by its own path."""
        parts = self.joined(root).split("/")
        single = parts[-1].lower().endswith(tuple(SINGLE))
        strong = [(p, self.strong(p)) for p in parts]
        found = [(p, x) for p, x in strong if x]
        clear = [(p, x) for n, (p, x) in enumerate(strong) if x and "/".join(parts[:n + 1]) not in self.above and not is_range(p)]
        label = clear[0][1] if clear else ""
        if not label:
            for n, part in enumerate(parts):
                number = number_in(part)
                if number and "/".join(parts[:n + 1]) not in self.above and (n < len(parts) - 1 or single or bare(part) != part.strip()):
                    label = number
                    break
        if not label and found and "/".join(parts[:len(parts) - parts[::-1].index(found[-1][0])]) not in self.above:
            label = found[-1][1]  # it looks like a range, but only one compound is in it
        if not label and len(parts) > 1 and (number := number_in(parts[-1])) in self.repeated and not self.words(parts[:-1]):
            label = number  # '1H/12' and '13C/12'
        if label:
            others = list(dict.fromkeys(x for _, x in clear if x.lower() != label.lower()))
            for other in list(others):
                if other.lower().startswith(label.lower()):  # 3v/3v'_1H
                    label = other
                    others = []
                    break
            others = [x for x in others if not label.lower().startswith(x.lower())]
            q = qualifier(parts[self.shared:], label)
            if others:  # 5ha/6ka: two compounds, or a slip
                q = f"{q} with {' '.join(others)}".strip()
            return Place(f"{label} {q}".strip(), label, q, sure=not others)
        words = self.words(parts)
        if OTHER_LABEL.match(short := PREFIX.sub("", words).strip()):
            return Place(short, short)
        if words:
            return Place(words, most=MOST_NAMED)
        # what is left: spectra that lie side by side and are named by their experiment only
        rest = [p for p in parts if bare(p) and not re.fullmatch(r"[\d\s_.-]*", bare(p))]
        return Place("/".join(rest) or ".", most=MOST_LOOSE)

    def words(self, parts: list[str]) -> str:
        """The innermost name that says more than experiment, date or 'FID for publication'."""
        for part in reversed(parts[self.shared:]):
            text = bare(part)
            if re.fullmatch(r"\d{1,2}[_.]\d{1,2}", text) and part is not parts[-1]:
                return text
            if re.fullmatch(r"[\d\s_.-]*", text):
                continue
            if len(re.sub(r"[\W\d_]", "", CONTAINER.sub("", text))) >= 2 or re.search(r"[A-Za-z]-?\d", COUNTED.sub("", text)):
                return text
        return ""


def roots_of(paths: list[str]) -> list[str]:
    """Folders of Bruker and Varian experiments, and single files with a spectrum."""
    found = {}
    for path in paths:
        folder, _, name = path.rpartition("/")
        if name.lower() in RAW:
            found[folder] = None
        elif name.lower().endswith(tuple(SINGLE)):
            found[path] = None
    return list(found)


def group(paths: list[str]) -> dict[Place, list[str]]:
    """The files of every sample. Files outside an experiment join the sample whose number they carry."""
    paths = [p for p in paths if not any(is_junk(x) or x == "PaxHeader" for x in p.split("/"))]
    roots = roots_of(paths)
    grouping = Grouping(roots)
    places = {root: grouping.place(root) for root in roots}
    # words after the number matter only if they tell spectra with the same number apart
    rests: dict[str, dict[str, set[str]]] = collections.defaultdict(lambda: collections.defaultdict(set))
    after = {}
    for root, place in places.items():
        if place.label:
            found = [x for p in grouping.joined(root).split("/") if len(labels_in(p)) < 2
                     and (x := marked(p, place.label) or (not is_range(p) and rest_of(p, place.label)))]
            after[root] = found[-1] if found else ""
            rests[place.key.lower()][after[root]].add(root)
    for root, rest in after.items():
        if rest and len(rests[places[root].key.lower()]) > 1:
            place = places[root]
            places[root] = dataclasses.replace(place, key=f"{place.key} {rest}", qualifier=f"{place.qualifier} {rest}".strip())
    variants: dict[str, set[str]] = collections.defaultdict(set)
    for place in places.values():
        variants[place.label.lower()].add(place.qualifier.lower())
    for root, place in places.items():
        if place.label and place.qualifier and len(variants[place.label.lower()]) > 1:
            places[root] = dataclasses.replace(place, sure=False)
    crowd = collections.Counter(p.key.lower() for p in places.values() if p.most)
    for root, place in places.items():
        if place.most and crowd[place.key.lower()] > place.most:
            places[root] = Place(root)  # a folder of many compounds, not one with many spectra
    by_key: dict[str, Place] = {}
    for place in places.values():
        by_key.setdefault(place.key.lower(), place)
    out: dict[Place, list[str]] = {place: [] for place in by_key.values()}
    for path in paths:
        root = path if path in places else path.rpartition("/")[0]
        while root and root not in places:
            root = root.rpartition("/")[0]
        if root in places:
            out[by_key[places[root].key.lower()]].append(path)
        else:
            place = grouping.place(path)
            if place.label and place.key.lower() in by_key:
                out[by_key[place.key.lower()]].append(path)
    return out
