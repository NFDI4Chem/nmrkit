"""Collect the facts about one sample from the bucket. No judgement here: that is in rules.py."""

from __future__ import annotations

import json
import re
import struct

from app.modules.dataset.bruker import parse_parameters
from app.modules.dataset.common import Blocked
from app.modules.dataset.varian import parse_procpar
from app.modules.review.axes import picked_facts
from app.modules.review.signals import is_mirrored, jeol_facts, number, processed_facts, real_part, signal_facts

VERSION = "2"  # raise it when the facts change
MAX_SIGNAL_BYTES = 64 * 2**20
MAX_VIEWER_BYTES = 100 * 2**20
JCAMP_HEADER = 8192
JCAMP_LINE = re.compile(r"^##\$?([^=\n]+)=[ \t]*(.*)$", re.M)
VARIAN_NUCLEI = {"H1": "1H", "C13": "13C", "F19": "19F", "P31": "31P", "N15": "15N", "Si29": "29Si", "B11": "11B", "H2": "2H"}


def listing(s3, bucket: str, prefix: str) -> dict[str, tuple[int, str]]:
    pages = s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix)
    return {o["Key"][len(prefix):]: (o["Size"], o["ETag"].strip('"')) for page in pages for o in page.get("Contents", [])}


def parameters(raw: bytes) -> dict[str, str]:
    return {k.lstrip("$"): v.strip().strip("<>") for k, v in parse_parameters(raw.decode("latin-1").replace("\r", ""))}


def bruker_facts(name: str, files: dict, read) -> dict:
    acqus = parameters(read(f"{name}/acqus"))
    fact = {"format": "bruker", "nucleus": acqus.get("NUC1", ""), "program": acqus.get("PULPROG", ""), "solvent": acqus.get("SOLVENT", "")}
    fact |= {k: number(acqus, k) for k in ("BF1", "SFO1", "SW_h", "NS", "TE")}
    processed = sorted((f.split("/")[2] for f in files if re.fullmatch(rf"{re.escape(name)}/pdata/\d+/procs", f)), key=int)
    procs = parameters(read(f"{name}/pdata/{processed[0]}/procs")) if processed else {}
    fact["SF"] = number(procs, "SF")
    signal = next((f"{name}/{f}" for f in ("fid", "ser") if f"{name}/{f}" in files), "")
    fact["checksum"] = files[signal][1] if signal else ""
    fact["two_d"] = f"{name}/acqu2s" in files or signal.endswith("ser")
    if f"{name}/acqu2s" in files:
        second = parameters(read(f"{name}/acqu2s"))
        fact |= {"nucleus2": second.get("NUC1", "")}
    if fact["two_d"]:
        return fact
    base = fact["BF1"]
    reference = fact["SF"] if base and fact["SF"] and abs(fact["SF"] / base - 1) < 5e-5 else base
    real = f"{name}/pdata/{processed[0]}/1r" if processed else ""
    if signal and reference and files[signal][0] <= MAX_SIGNAL_BYTES:
        blob, converted = read(signal), fact["program"].lower().startswith(("s1pul", "s2pul"))  # Varian's names
        mirrored = converted and real in files and is_mirrored(blob, acqus, real_part(read(real), procs))
        fact["signal"] = signal_facts(blob, acqus, reference, mirrored)
    if real in files:
        fact["processed"] = processed_facts(read(real), procs)
    return fact


def varian_facts(name: str, files: dict, read) -> dict:
    values = {key: found[0] if found else "" for key, _, found in parse_procpar(read(f"{name}/procpar").decode("latin-1").replace("\r", ""))}
    celsius = number(values, "temp")
    return {"format": "varian", "nucleus": VARIAN_NUCLEI.get(values.get("tn", ""), values.get("tn", "")), "program": values.get("seqfil", ""),
            "solvent": values.get("solvent", ""), "SFO1": number(values, "sfrq"), "NS": number(values, "nt"),
            "TE": None if celsius is None else round(celsius + 273.15, 1), "two_d": (number(values, "ni", 0) or 0) > 1,
            "checksum": files.get(f"{name}/fid", (0, ""))[1]}


def jcamp_facts(name: str, files: dict, head: str) -> dict:
    values = {k.strip().upper(): v.strip().strip("<>^") for k, v in JCAMP_LINE.findall(head)}
    nucleus = values.get(".OBSERVE NUCLEUS", "")
    return {"format": "jcamp", "nucleus": nucleus, "program": values.get(".PULSE SEQUENCE", "") or values.get("PULPROG", ""),
            "solvent": values.get(".SOLVENT NAME", "") or values.get("SOLVENT", ""), "SFO1": number(values, ".OBSERVE FREQUENCY"),
            "two_d": values.get("NUMDIM", values.get("NUM DIM", "1")) == "2" or "ND NMR" in values.get("DATA TYPE", "").upper(),
            "checksum": files[name][1]}


def sample_facts(s3, bucket: str, sid: str, bag: bool) -> dict:
    """Facts of every experiment of a sample, and of the peaks stored in its bag."""
    home = f"anonymised/{sid}/"
    files = listing(s3, bucket, home)

    def read(name: str, **extra) -> bytes:
        return s3.get_object(Bucket=bucket, Key=home + name, **extra)["Body"].read()

    experiments, problems = {}, []
    for name in sorted({f.rsplit("/", 1)[0] for f in files if re.fullmatch(r"[^/]+/(acqus|procpar)", f)}
                       | {f for f in files if f.endswith((".jdx", ".dx", ".jdf"))}):
        try:
            if f"{name}/acqus" in files:
                experiments[name] = bruker_facts(name, files, read)
            elif name.endswith(".jdf"):
                if files[name][0] <= MAX_SIGNAL_BYTES:
                    experiments[name] = {**jeol_facts(read(name)), "checksum": files[name][1]}
            elif f"{name}/procpar" in files:
                experiments[name] = varian_facts(name, files, read)
            else:
                experiments[name] = jcamp_facts(name, files, read(name, Range=f"bytes=0-{JCAMP_HEADER}").decode("latin-1"))
        except (ValueError, KeyError, IndexError, ZeroDivisionError, struct.error, Blocked) as e:
            problems.append(f"{name}: {type(e).__name__} {e}"[:200])
    facts = {"id": sid, "version": VERSION, "experiments": experiments, "problems": problems}
    if bag:
        packed = s3.list_objects_v2(Bucket=bucket, Prefix=f"standardised/{sid}/data/", Delimiter="/").get("CommonPrefixes", [])
        viewers = [folder["Prefix"] + "nmrxiv-meta/" + k for folder in packed  # a bag has hundreds of files; ask only for these
                   for k, (size, _) in listing(s3, bucket, folder["Prefix"] + "nmrxiv-meta/").items()
                   if k.endswith(".nmrium") and size <= MAX_VIEWER_BYTES]
        facts["picked"] = [p for k in viewers for p in picked_facts(json.loads(s3.get_object(Bucket=bucket, Key=k)["Body"].read()))]
    return facts
