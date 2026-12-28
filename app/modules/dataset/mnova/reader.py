"""Read MestReNova documents (.mnova) without MestReNova.

A document is a big-endian Qt data stream. The items in it nest in blocks that
begin with their length, and the format is not published. This reader does not
follow the whole tree. It looks for the few records that carry the information
we want, each of which has a fixed layout, and checks every length on the way:

* the parameters of each spectrum (title, solvent, nucleus, frequency, ...);
* the molecules, as the molfile stored in the document;
* the NMR data MestReNova keeps for each atom: its label, the shift of the atom
  and of each of its hydrogens, and the assigned 2D correlations;
* the multiplet or peak an assigned shift was taken from, and so its spectrum.

Shifts that MestReNova predicted are kept in other fields of the atom and are
never returned.
"""

from __future__ import annotations

import math
import re
import struct

MAGIC = b"Mestrelab Research S.L."
_NULL = 0xFFFFFFFF
# Head of one row of a spectrum's parameter table.
_PARAMETER = bytes.fromhex("0000000d0000000500000000")
_MOLFILE = re.compile(rb"V[23]000[ \t]*\r?\n")
_ACTIONS = (
    "Edit Molecule NMR Assignment", "NMR Automatic Assignment",
    "Create NMR Predicted Spectrum (NMR Spectrum)", "Predict & Highlight",
)
_SYMBOL = re.compile(r"\s([A-Z*][A-Za-z#]*)\s")
# End of the first block of a multiplet, right before its shift.
_MULTIPLET = re.compile(rb"\xff\xff\0{8}[\0\1]{3}\0{4}(?=[\x3e-\x41\xbe-\xc1])")
_ELEMENT_NUCLEUS = {
    "C": "13C", "N": "15N", "F": "19F", "P": "31P", "Si": "29Si", "B": "11B",
    "H": "1H", "Se": "77Se", "Sn": "119Sn", "O": "17O",
}


class MnovaError(ValueError):
    """The file is not a MestReNova document, or a record is damaged."""


class _Stream:
    def __init__(self, data: bytes, position: int = 0):
        self.data, self.position = data, position

    def take(self, size: int) -> bytes:
        end = self.position + size
        if size < 0 or end > len(self.data):
            raise MnovaError(f"record runs past the end at {self.position}")
        part = self.data[self.position:end]
        self.position = end
        return part

    def u8(self) -> int:
        return self.take(1)[0]

    def u32(self) -> int:
        return struct.unpack(">I", self.take(4))[0]

    def f64(self) -> float:
        return struct.unpack(">d", self.take(8))[0]

    def blob(self) -> bytes:
        size = self.u32()
        return b"" if size == _NULL else self.take(size)

    def string(self) -> str:
        raw = self.blob()
        if len(raw) % 2:
            raise MnovaError(f"not a string at {self.position}")
        return raw.decode("utf-16-be", "replace")

    def variant(self):
        kind = self.u32()
        if kind == 0:  # no value, stored as an empty string
            self.blob()
            return None
        if kind == 1:
            return bool(self.u8())
        if kind in (2, 3):
            return struct.unpack(">i", self.take(4))[0]
        if kind in (4, 5):
            return struct.unpack(">q", self.take(8))[0]
        if kind == 6:
            return self.f64()
        if kind == 10:
            return self.string()
        if kind == 12:
            return self.blob()
        if kind == 16:
            return self.take(9)
        if kind == 67:  # a colour
            return self.take(11)
        raise MnovaError(f"value of unknown type {kind} at {self.position}")


def _parameters(data: bytes) -> list[dict]:
    """The parameter tables of the document, one per stored spectrum."""
    tables: list[dict] = []
    position = data.find(_PARAMETER)
    while position >= 0:
        stream = _Stream(data, position + len(_PARAMETER))
        try:
            if stream.u8() > 1:  # shown in the parameter table or not
                raise MnovaError("not a parameter")
            stream.u32()
            dimensions = stream.u32()
            if not 1 <= dimensions <= 4:
                raise MnovaError("not a parameter")
            values = []
            for _ in range(dimensions):
                stream.blob()
                stream.string()
                stream.string()
                stream.u8()
                values.append(stream.string().strip())
            stream.u8()
            name = stream.string()
            if not name or len(name) > 80:
                raise MnovaError("not a parameter")
        except MnovaError:
            position = data.find(_PARAMETER, position + 1)
            continue
        # A name appears once in a table, and the file name comes first.
        if (not tables or name in tables[-1]["parameters"]
                or name == "Data File Name"):
            tables.append({"offset": position, "parameters": {}})
        tables[-1]["parameters"][name] = values[0] if dimensions == 1 else values
        position = data.find(_PARAMETER, stream.position)
    return [t for t in tables if len(t["parameters"]) >= 5]


def _uuid(raw: bytes) -> str | None:
    return raw.hex() if any(raw) else None


def _shift(stream: _Stream) -> dict:
    """One shift: where it comes from, its value and the range it covers."""
    record = _Stream(stream.blob())
    low, high = stream.f64(), stream.f64()
    source, others = None, []
    value = (low + high) / 2
    if len(record.data) == 21:
        record.u32()
        source = _uuid(record.take(16))
    elif len(record.data) > 21:
        # Joined from several peaks: their ids, the value used, the main peak.
        tail = record.data[-25:]
        value = struct.unpack(">d", tail[:8])[0]
        source = _uuid(tail[8:24])
        listed = record.data[-25 - 17 * ((len(record.data) - 49) // 17):-25]
        others = [listed[i:i + 16].hex() for i in range(0, len(listed), 17)]
    if not (math.isfinite(value) and low - 0.01 <= value <= high + 0.01):
        raise MnovaError("shift outside its own range")
    return {"value": value, "low": low, "high": high, "source": source,
            "others": [o for o in others if o != source]}


def _assignment(raw: bytes) -> list[dict]:
    """Entry 0 is the atom itself, entries 1 to n are its hydrogens."""
    stream = _Stream(raw)
    stream.u32()
    entries = []
    for hydrogen in range(stream.u32()):
        stream.blob()
        shifts = [_shift(stream) for _ in range(stream.u32())]
        correlations = {}
        for _ in range(stream.u32()):
            name = stream.blob().decode("latin-1")
            links = []
            for _ in range(stream.u32()):
                stream.u32()
                atom = stream.u32()
                links.append([atom, stream.u8()])
            correlations[name] = links
        entries.append({"hydrogen": hydrogen, "shifts": shifts,
                        "correlations": correlations})
    if stream.position != len(raw):
        raise MnovaError("assignment record has a rest")
    return entries


def _text(value) -> str | None:
    if isinstance(value, bytes):
        value = value.decode("utf-8", "replace")
    if isinstance(value, float) and value == int(value):
        value = int(value)
    return None if value in (None, "") else str(value)


def _molfile_start(data: bytes, position: int) -> tuple[int, int] | None:
    """Start and length of the molfile around `position`, from its own length."""
    stop = data.find(b"M  END", position)
    if stop < 0:
        return None
    for start in range(position - 30, max(4, position - 1200), -1):
        size = struct.unpack_from(">I", data, start - 4)[0]
        if stop + 6 <= start + size <= stop + 8:
            return start, size
    return None


def _molecules(data: bytes) -> list[dict]:
    found, last = [], -1
    for match in _MOLFILE.finditer(data):
        if match.start() < last:
            continue
        place = _molfile_start(data, match.start())
        if place is None:
            continue
        start, size = place
        last = start + size
        molecule = {"offset": start, "atoms": [], "error": None,
                    "molfile": data[start:last].decode("latin-1").replace("\r\n", "\n")}
        molecule["end"] = last
        found.append(molecule)
        stream = _Stream(data, last)
        try:
            length = stream.u32()
            if length <= 4:
                # The drawing as it was imported; the molecule itself follows.
                found.pop()
                continue
            end = stream.position + length
            for index in range(stream.u32()):
                stream.blob()
                stream.blob()
                attributes_end = stream.u32() + stream.position
                fields = {}
                for _ in range(stream.u32()):
                    key = stream.blob().decode("latin-1")
                    try:
                        fields[key] = stream.variant()
                    except MnovaError:
                        # A type of MestReNova's own. Its length is unknown,
                        # but the end of the atom's fields is not.
                        rest = data[stream.position:attributes_end]
                        if b"NMR Assignment" in rest:
                            raise
                        stream.position = attributes_end
                        break
                if stream.position != attributes_end:
                    raise MnovaError(f"atom {index} has a rest")
                stream.blob()
                raw = fields.get("NMR Assignment")
                molecule["atoms"].append({
                    "index": index,
                    "label": _text(fields.get("Number")),
                    "quality": fields.get("Assignment Quality"),
                    "entries": _assignment(raw) if raw else [],
                })
            if stream.position != end:
                raise MnovaError("atom block has a rest")
            last = molecule["end"] = end
        except (MnovaError, struct.error) as error:
            if molecule["atoms"]:
                molecule["error"] = str(error)
            else:
                # A 3D copy that MestReNova made for a prediction.
                found.pop()
    return found


def _multiplets(data: bytes) -> dict[str, dict]:
    """All multiplets of the document by id, with the place of each."""
    found = {}
    for match in _MULTIPLET.finditer(data):
        end = match.end() - 4
        # The id and two lengths stand before the block that ends here.
        for start in range(end - 0x40, max(24, end - 70000), -1):
            if data[start - 4] or struct.unpack_from(">I", data, start - 4)[0] != end - start:
                continue
            total = struct.unpack_from(">I", data, start - 8)[0]
            if end - start < total < end - start + 200000:
                break
        else:
            # Until version 9 the record has other lengths and no id.
            body = _multiplet_body(data, match.end(), len(data), closed=True)
            if body:
                found[f"at {match.end()}"] = {"offset": match.end(), **body}
            continue
        body = _multiplet_body(data, match.end(), start - 4 + total)
        uuid = _uuid(data[start - 24:start - 8])
        if body and uuid:
            found.setdefault(uuid, {"offset": start - 24, **body})
    return found


def _multiplet_body(data: bytes, position: int, end: int, closed: bool = False) -> dict | None:
    stream = _Stream(data, position)
    try:
        shift = stream.f64()
        if not (math.isfinite(shift) and 1e-6 < abs(shift) < 1000):
            return None
        if any(stream.take(8)):
            return None
        couplings = []
        count = stream.u32()
        if count > 12:
            return None
        for _ in range(count):
            stream.u32()
            coupling = stream.f64()
            stream.f64()
            if not 0 <= coupling < 2000:
                return None
            couplings.append(round(coupling, 2))
        count_of_atoms = stream.u32()
        label, kind = stream.string(), stream.string()
        if stream.position > end or count_of_atoms > 400 or not re.fullmatch(r"[a-zA-Z ()\-]{0,20}", kind):
            return None
        if closed and (not kind or stream.f64() != 0.4):  # a fixed number that follows each multiplet
            return None
    except MnovaError:
        return None
    return {"shift": shift, "multiplicity": kind or None, "couplings": couplings,
            "atoms": count_of_atoms or None, "label": label or None}


def _version(data: bytes) -> str | None:
    name = "MestReNova".encode("utf-16-be")
    for match in re.finditer(re.escape(struct.pack(">I", len(name)) + name), data):
        try:
            version = _Stream(data, match.end()).string()
        except MnovaError:
            continue
        if re.fullmatch(r"\d+\.\d+\.\d+-\d+", version):
            return version
    return None


def _nucleus(symbol: str) -> str | None:
    return _ELEMENT_NUCLEUS.get(symbol)


def _elements(molfile: str) -> list[str]:
    lines = molfile.split("\n")
    if len(lines) > 3 and "V2000" in lines[3]:
        # Not by column: large coordinates push the symbol to the right.
        found = [_SYMBOL.search(line) for line in lines[4:4 + int(lines[3][:3])]]
        return [match.group(1) if match else "" for match in found]
    return [line.split()[3] for line in lines
            if re.match(r"M  V30 \d+ [A-Z*]\S* +-?\d+\.", line)]


def _source(data, uuid, spectra, molecules, nucleus) -> int | None:
    """The spectrum that holds the peak with this id.

    Peaks are stored after the parameters of their spectrum.
    """
    raw = bytes.fromhex(uuid)
    position = data.find(raw)
    while position >= 0:
        if not any(m["offset"] <= position < m["end"] for m in molecules):
            before = [i for i, s in enumerate(spectra) if s["offset"] <= position]
            if before and nucleus in _nuclei(spectra[before[-1]]):
                return before[-1]
        position = data.find(raw, position + 16)
    return None


def _nuclei(spectrum: dict) -> list[str]:
    value = spectrum["parameters"].get("Nucleus") or []
    return value if isinstance(value, list) else [value]


def read(data: bytes) -> dict:
    """Everything this module can read from one document."""
    if not data.startswith(MAGIC):
        raise MnovaError("not a MestReNova document")
    spectra = _parameters(data)
    molecules = _molecules(data)
    multiplets = _multiplets(data)
    for spectrum in spectra:
        spectrum["multiplets"] = []
    owner = {}
    for uuid, multiplet in multiplets.items():
        # Multiplets are stored before the parameters of their spectrum.
        after = [i for i, s in enumerate(spectra) if s["offset"] > multiplet["offset"]]
        if after:
            owner[uuid] = after[0]
            spectra[after[0]]["multiplets"].append(
                {"id": uuid, **{k: v for k, v in multiplet.items() if k != "offset"}})
    places: dict[tuple, int | None] = {}
    for molecule in molecules:
        elements = _elements(molecule["molfile"])
        if len(elements) != len(molecule["atoms"]) and not molecule["error"]:
            molecule["error"] = "atoms do not match the molfile"
        for atom, element in zip(molecule["atoms"], elements):
            atom["element"] = element
            for entry in atom["entries"]:
                nucleus = _nucleus("H" if entry["hydrogen"] else element)
                for shift in entry["shifts"]:
                    shift["nucleus"] = nucleus
                    uuid = shift["source"]
                    if not uuid:
                        continue
                    if uuid in owner:
                        shift["spectrum"], shift["multiplet"] = owner[uuid], uuid
                        continue
                    if (uuid, nucleus) not in places:
                        places[uuid, nucleus] = _source(
                            data, uuid, spectra, molecules, nucleus)
                    shift["spectrum"] = places[uuid, nucleus]
    history = {}
    for action in _ACTIONS:
        raw = action.encode()
        count = data.count(struct.pack(">I", len(raw)) + raw)
        if count:
            history[action] = count
    return {"version": _version(data), "history": history,
            "spectra": spectra, "molecules": molecules}
