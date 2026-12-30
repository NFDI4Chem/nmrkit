"""Rebuild JEOL Delta files (.jdf) from the allow-list.

A .jdf file has a header, a list of parameters, the signal, and a text copy of all settings. The header's
free text is blanked, the parameters are filtered, the signal and the lists of values are
copied, and the text copy is dropped.
"""

from __future__ import annotations

import re
import struct

from app.modules.dataset.common import TEXT_VALUE, Blocked, solvent

MAGIC = b"JEOL.NMR"
HEADER_SIZE = 1360
FREE_TEXT = [(48, 124), (408, 16), (424, 128), (552, 128), (680, 128)]  # title, node, site, author, comment
TIMES = (400, 8)
AXIS_TITLES = [(808 + 32 * i, 32) for i in range(8)]
POINTERS = 1196  # from here on: history, parameters, lists, data, context, annotation, total size
PARAMETER_SIZE = 64
TESLA_TO_MHZ = 42.577478518
NUCLEI = {"proton": "1H", "deuterium": "2H", "boron11": "11B", "carbon13": "13C", "nitrogen15": "15N", "fluorine19": "19F",
          "silicon29": "29Si", "phosphorus31": "31P"}
VALID_NUCLEUS = re.compile(r"^(?:\d{1,3}[A-Z][a-z]?|[A-Z][a-z]+\d{0,3})$")


def pointers(blob: bytes) -> tuple[int, int, int, int]:
    """Where the parameters and the signal start, and how long they are."""
    parameters, parameters_length = struct.unpack_from(">2I", blob, 1212)
    data, = struct.unpack_from(">I", blob, 1284)
    data_length, = struct.unpack_from(">Q", blob, 1288)
    return parameters, parameters_length, data, data_length


def check_file(blob: bytes) -> None:
    if blob[:8] != MAGIC or len(blob) < HEADER_SIZE or blob[8] > 1:
        raise Blocked("a .jdf file is not a JEOL Delta file")
    parameters, parameters_length, data, data_length = pointers(blob)
    if parameters < HEADER_SIZE or parameters + parameters_length > len(blob) or data + data_length > len(blob) or not data_length:
        raise Blocked("a .jdf file is incomplete")


def read_text_field(raw: bytes) -> str:
    return raw.split(b"\0")[0].decode("latin-1").strip()


def records(blob: bytes) -> list[tuple[str, int, bytes]]:
    """(name, type, raw record) of every parameter. Types: 0 text, 1 integer, 2 float, 3 complex, 4 infinity."""
    order = ">" if blob[8] == 0 else "<"
    start, length, _, _ = pointers(blob)
    last, = struct.unpack_from(order + "I", blob, start + 8)
    if 16 + (last + 1) * PARAMETER_SIZE > length:
        raise Blocked("a .jdf file has a damaged parameter list")
    out = []
    for i in range(last + 1):
        raw = blob[start + 16 + i * PARAMETER_SIZE:start + 16 + (i + 1) * PARAMETER_SIZE]
        out.append((read_text_field(raw[36:]).lower(), struct.unpack_from(order + "i", raw, 32)[0], raw))
    return out


def clean_record(name: str, kind: int, raw: bytes, rules: dict, notes: list[str]) -> bytes | None:
    if kind == 0 and name in rules["_jeol"]["text"]:
        value = read_text_field(raw[16:32])
        if name == "solvent":
            value = solvent(value, rules, notes) or ""
        if not TEXT_VALUE.match(value) or "\n" in value:
            return None
        content = value.encode("ascii").ljust(16, b" ")[:16]
    elif kind in {1, 2, 3, 4} and name in rules["_jeol"]["number"]:
        used = {1: 4, 2: 8, 3: 16, 4: 4}[kind]
        content = raw[16:16 + used].ljust(16, b"\0")
    else:
        return None
    return bytes(4) + raw[4:16] + content + raw[32:36] + name.upper().encode("ascii").ljust(28, b" ")


def is_number_list(raw: bytes) -> bool:
    """Whether these are 8-byte numbers and not text. Lists are big-endian, also in files with little-endian data."""
    used = raw.strip(b"\0")
    if len(raw) % 8 or (used and all(32 <= c < 127 for c in used)):
        return False
    values = struct.unpack(f">{len(raw) // 8}d", raw)
    # most text read as numbers gives values far outside this range
    return all(v == 0 or 1e-12 < abs(v) < 1e12 for v in values)


def number_lists(blob: bytes, notes: list[str]) -> list[bytes]:
    """The list of values for each axis, such as the points measured in non-uniform sampling. Unused places are 0."""
    starts, lengths = struct.unpack_from(">8I", blob, 1220), struct.unpack_from(">8I", blob, 1252)
    kept = []
    for start, length in zip(starts, lengths):
        raw = blob[start:start + length]
        if len(raw) != length or not is_number_list(raw):
            notes.append("a list of values in a .jdf file could not be read and was left out")
            raw = b""
        kept.append(raw)
    return kept


def clean_jdf(blob: bytes, rules: dict, notes: list[str]) -> bytes:
    check_file(blob)
    order = ">" if blob[8] == 0 else "<"
    head = bytearray(blob[:HEADER_SIZE])
    for start, size in [*FREE_TEXT, TIMES]:
        head[start:start + size] = bytes(size)
    for start, size in AXIS_TITLES:
        if not VALID_NUCLEUS.match(read_text_field(blob[start:start + size])):
            head[start:start + size] = bytes(size)
    kept = [r for r in (clean_record(*p, rules, notes) for p in records(blob)) if r is not None]
    block = struct.pack(order + "4I", PARAMETER_SIZE, 0, len(kept) - 1, len(kept)) + b"".join(kept)
    parameters_length = len(block)
    lists = number_lists(blob, notes)
    _, _, data_start, data_length = pointers(blob)
    data = blob[data_start:data_start + data_length]
    list_starts = [HEADER_SIZE + len(block) + sum(map(len, lists[:i])) for i in range(8)]
    block += b"".join(lists)
    new_start = -(-(HEADER_SIZE + len(block)) // 32) * 32
    end = new_start + data_length
    head[POINTERS:1328] = bytes(1328 - POINTERS)  # the units after it stay
    struct.pack_into(">4I", head, 1204, 0, 0, HEADER_SIZE, parameters_length)
    struct.pack_into(">8I", head, 1220, *list_starts)
    struct.pack_into(">8I", head, 1252, *map(len, lists))
    struct.pack_into(">IQQIQIQ", head, 1284, new_start, data_length, end, 0, end, 0, end)
    return bytes(head) + block + bytes(new_start - HEADER_SIZE - len(block)) + data


def with_solvent(clean: bytes, name: str) -> bytes:
    """The clean file with another solvent label. A file without the parameter stays as it is."""
    start = pointers(clean)[0] + 16
    out = bytearray(clean)
    for i, (parameter, kind, _) in enumerate(records(clean)):
        if parameter == "solvent" and kind == 0:
            at = start + i * PARAMETER_SIZE + 16
            out[at:at + 16] = name.encode("ascii").ljust(16, b" ")[:16]
    return bytes(out)


def signal(blob: bytes) -> bytes:
    check_file(blob)
    _, _, start, length = pointers(blob)
    return blob[start:start + length]


def text_of(blob: bytes) -> str:
    """Every text left in a clean file, one per line, for the leak check."""
    header = [blob[a:a + n].decode("latin-1") for a, n in FREE_TEXT + AXIS_TITLES]
    return "\n".join(header + [read_text_field(raw[16:32]) for _, kind, raw in records(blob) if kind == 0])


def nucleus(value: str) -> str:
    return NUCLEI.get(value.lower(), value if re.fullmatch(r"\d{1,3}[A-Z][a-z]?", value) else "")


def facts(blob: bytes) -> dict[str, str]:
    """Nuclei, pulse program, solvent and 1H frequency for the public index."""
    order = ">" if blob[8] == 0 else "<"
    text = {name: read_text_field(raw[16:32]) for name, kind, raw in records(blob) if kind == 0}
    number = {name: struct.unpack_from(order + "d", raw, 16)[0] for name, kind, raw in records(blob) if kind == 2}
    axes = [nucleus(text.get(f"{axis}_domain", "")) for axis in "xyz"[:max(blob[12], 1)]]
    field = number.get("field_strength")
    return {"nuclei": "-".join(a for a in axes if a), "program": text.get("experiment", ""), "solvent": text.get("solvent", ""),
            "mhz": str(round(field * TESLA_TO_MHZ)) if field else ""}
