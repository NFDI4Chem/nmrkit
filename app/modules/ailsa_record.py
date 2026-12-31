"""What the record of an AILSA run says about its time, cost, candidates and reasoning, for the dataset browser."""

from __future__ import annotations

import datetime as dt
import json
import re
from collections import defaultdict
from pathlib import Path

ROLES = {"nmr-chemist": "NMR chemist", "lsd-engineer": "LSD engineer", "solution-analyst": "Solution analyst", "devils-advocate": "Devil's advocate"}
STAGES = ("start", "spectra", "search", "ranking", "check", "end")
MESSAGE_TOOLS = {"SendMessage", "Agent", "Task"}  # they wait for others
TOKENS = {"input": "inputTokens", "output": "outputTokens", "cache_write": "cacheCreationInputTokens", "cache_read": "cacheReadInputTokens"}


def lines(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", errors="replace") as f:
        return [json.loads(line) for line in f if line.strip()]


def seconds(utc: str) -> float:
    return dt.datetime.fromisoformat(utc.replace("Z", "+00:00")).timestamp()


def stage_of(phase: str) -> str:
    """AILSA's phases are called peak-picking, lsd-iteration-01, ranking-02, identity-check and the like."""
    if phase.startswith("peak"):
        return "spectra"
    if phase.startswith(("lsd", "constraint", "solve")):
        return "search"
    return "ranking" if phase.startswith("ranking") else "check"


def stages(events: list[dict], total: float) -> list[dict]:
    """The stages one after the other. Together they last as long as the run."""
    begun = seconds(events[0]["utc"])
    marks = [("start", "", 0.0)]
    declared = None
    for e in events:
        at = seconds(e["utc"]) - begun
        if e["type"] == "phase.started" and declared is None:
            name = e["payload"].get("name") or ""
            number = re.search(r"lsd-iteration-0*(\d+)", name)
            marks.append((stage_of(name), number[1] if number else "", at))
        elif e["type"] == "final.declared":
            declared = at
    if declared is not None:
        marks.append(("end", "", declared))
    ends = [at for _, _, at in marks[1:]] + [max(total, marks[-1][2])]
    return [{"stage": stage, "round": number, "seconds": round(end - at, 1)} for (stage, number, at), end in zip(marks, ends)]


def work_of(transcript: list[dict]) -> dict:
    """How long the model answered and how long commands ran, and the tokens written, in one agent's session."""
    model = commands = 0.0
    before = None
    open_calls = {}
    written = {}
    for line in transcript:
        if line.get("type") not in ("assistant", "user") or not line.get("timestamp"):
            continue
        at = seconds(line["timestamp"])
        message = line.get("message") or {}
        content = message.get("content")
        parts = [p for p in content if isinstance(p, dict)] if isinstance(content, list) else []
        if line["type"] == "assistant":
            model += max(0.0, at - before) if before is not None else 0
            # The log repeats a message while it grows.
            written[message.get("id")] = max(written.get(message.get("id"), 0), (message.get("usage") or {}).get("output_tokens") or 0)
            open_calls.update({p["id"]: (p["name"], at) for p in parts if p.get("type") == "tool_use"})
        else:
            for p in parts:
                name, since = open_calls.pop(p.get("tool_use_id"), ("", at))
                commands += at - since if name not in MESSAGE_TOOLS else 0
        before = at
    return {"model": round(model, 1), "commands": round(commands, 1), "output": sum(written.values())}


def sessions(run: Path) -> list[tuple[str, list[dict]]]:
    """The logs of the agents: the coordinator's first, then the others by their part in the team."""
    parts = {}
    for e in lines(run / "events.jsonl"):
        if e["type"] == "agent.spawned":
            parts[e["payload"].get("agent_id")] = (e["payload"].get("agent_type") or "").removeprefix("ailsa-")
    found = []
    for path in sorted((run / "transcript").rglob("*.jsonl")):
        part = parts.get(path.stem.removeprefix("agent-"), "agent") if path.parent.name == "subagents" else ""
        found.append((ROLES.get(part, part or "Coordinator"), lines(path)))
    order = ["Coordinator", *ROLES.values()]
    return sorted(found, key=lambda s: order.index(s[0]) if s[0] in order else len(order))


def cost(logs: list[tuple[str, list[dict]]]) -> dict | None:
    """Tokens and US dollars as Claude Code counted them, at the list prices of the API. A session that was resumed counts once."""
    last = {}
    for _, log in logs:
        for line in log:
            if line.get("type") == "cost-state":
                last[line.get("sessionId")] = line
    if not last:
        return None
    tokens = dict.fromkeys(TOKENS, 0)
    for state in last.values():
        for usage in (state.get("modelUsage") or {}).values():
            for name, field in TOKENS.items():
                tokens[name] += usage.get(field) or 0
    return {"usd": round(sum(state["totalCostUSD"] for state in last.values()), 4), "tokens": tokens}


def newest(folder: Path, pattern: str) -> dict:
    found = sorted(folder.glob(pattern))
    return json.loads(found[-1].read_text("utf-8")) if found else {}


def ranked(run: Path, declared: dict) -> list[dict]:
    """The candidates of the ranking that the result names, or else of the last one."""
    named = declared.get("ranking_id")
    return newest(run / "rankings", f"{named}.json" if named else "*.json").get("candidates", [])


def chosen_of(run: Path, declared: dict) -> dict:
    """The candidate that AILSA proposed, or nothing. A result can name a ranking and none of its candidates: then AILSA rejected them all."""
    place = declared.get("candidate", 1) if declared.get("ranking_id") else None
    return next(iter(ranked(run, declared)[place - 1:]), {}) if place else {}


def candidates(run: Path, declared: dict) -> list[dict]:
    proposed = declared.get("candidate", 1) if declared.get("ranking_id") else None
    return [{"smiles": c.get("smiles") or "", "mae": c.get("mae"), "probability": c.get("posterior"), "within": c.get("within_tolerance"),
             "compared": c.get("compared"), "proposed": i == proposed} for i, c in enumerate(ranked(run, declared), 1)]


def why_none(declared: dict, events: list[dict]) -> str:
    """Why AILSA proposed no structure, in its own words."""
    closed = [e["payload"].get("reason") for e in events if e["type"] == "run.finished"]
    return declared.get("termination_reason") or next((reason for reason in reversed(closed) if reason), "") or "AILSA gave no reason."


def searches(run: Path, events: list[dict], view: dict) -> list[dict]:
    """Each run of the structure generator with its input. AILSA's viewer knows which round it belongs to."""
    known = {i["id"]: i for i in view.get("iterations", [])}
    begun = seconds(events[0]["utc"])
    ended = {e["payload"].get("iteration") for e in events if e["type"] == "solver.finished"}
    found = []
    for e in events:
        if e["type"] == "solver.started" and e["payload"].get("iteration") not in ended:  # it was stopped from outside, and nobody noted when
            e = {**e, "payload": {**e["payload"], "outcome": "failed", "stopped": True}}
        elif e["type"] != "solver.finished":
            continue
        name = e["payload"].get("iteration")
        more = known.get(name, {})
        path = run / "iterations" / str(name) / "compound.lsd"
        found.append({"name": name, "outcome": e["payload"].get("outcome"), "count": e["payload"].get("count") or 0,
                      "seconds": None if e["payload"].get("stopped") else e["payload"].get("elapsed_s") or 0,
                      "at": round(seconds(e["utc"]) - begun), "round": more.get("round"), "hmbc": more.get("hmbc"), "cosy": more.get("cosy"),
                      "input": path.read_text("utf-8", "replace").splitlines() if path.exists() else []})
    return found


def solution_of(declared: dict, chosen: dict) -> tuple[str, int | None]:
    """The run of the structure generator that the chosen candidate comes from, and which of its solutions it is, from an id like `sol:it05:2`."""
    named = re.fullmatch(r"sol:(\w+):(\d+)", (chosen.get("solutions") or [""])[0])
    return (named[1], int(named[2])) if named else ((declared.get("iterations") or [""])[0], None)


PPM = r"\d+\.\d+"
NOTED = re.compile(rf"\b1?H\s+({PPM})(?:\s*\(\w\))?(?:\s*/\s*({PPM}))?")  # H 2.11 / 1.94
PAIR = re.compile(rf"^({PPM})(?:\s*/\s*({PPM}))?(?:\s*/\s*({PPM}))?")  # 29.13 / 2.36, or without the carbon


def hydrogen_shifts(lsd: str) -> dict[int, list[float]]:
    """The 1H shifts that the agents noted beside the atoms in the input of LSD, which itself has no place for them."""
    carbon, bearing, found = {}, set(), {}
    for command, first, second, note in re.findall(r"^(MULT|HSQC)\s+(\d+)\s+(\S+)[^;\n]*;\s*(.*)$", lsd, re.M):
        atom = int(first)
        noted = NOTED.search(note)
        if command == "MULT":
            carbon[atom] = float(m[0]) if second == "C" and (m := re.match(PPM, note)) else None
            if re.search(rf"^MULT\s+{atom}\s+C\s+\d\s+[1-3]\b", lsd, re.M):
                bearing.add(atom)
        numbers = list(noted.groups()) if noted else []
        if not noted and command == "HSQC" and (pair := PAIR.match(note)):
            numbers = list(pair.groups())
            if carbon.get(atom) is not None and abs(float(numbers[0]) - carbon[atom]) < 0.1:
                numbers = numbers[1:]
        if atom in bearing and (shifts := [float(n) for n in numbers if n and float(n) < 16]):
            found.setdefault(atom, shifts)
    return found


def signals(view: dict, noted: dict[int, list[float]]) -> list[dict]:
    """The shifts AILSA gave to the atoms, counted from 0 in the order of the molfile."""
    found = []
    for atom in view.get("atoms", []):
        n = atom["atom"] - 1
        if atom.get("obs") is not None:
            found.append({"nucleus": "13C", "atoms": [n], "shift": atom["obs"], "predicted": atom.get("predA"),
                          "off": None if atom.get("errA") is None else round(abs(atom["errA"]), 2)})
        found += [{"nucleus": "1H", "atoms": [n], "shift": float(h), "predicted": None, "off": None}
                  for h in re.findall(r"-?\d+\.\d+", atom.get("h") or "") or noted.get(atom["atom"], [])]
    return found


def correlations(view: dict) -> list[dict]:
    """Those in the input that gave the answer. An atom group in brackets means one of its atoms."""
    return [{"type": c["kind"], "from": [n - 1 for n in c["gb"]], "to": [n - 1 for n in c["ga"]], "at": [c.get("h_ppm"), c.get("c_ppm")]}
            for c in view.get("ledger", []) if c.get("removed") is None and not c.get("open")]


def constraints(view: dict) -> list[dict]:
    """Every correlation given to the structure generator, with the round it came in and went out, and the bonds between its atoms
    in AILSA's answer and in the closest other candidate."""
    return [{"line": c["line"], "note": c.get("comment") or "", "added": c.get("added"), "removed": c.get("removed"),
             "bonds": c.get("njA"), "other": c.get("njB")} for c in view.get("ledger", []) if c.get("line")]


def agent_name(agent: str | None) -> str:
    return ROLES.get((agent or "").removeprefix("ailsa-"), (agent or "").capitalize())


def story(view: dict, events: list[dict]) -> list[dict]:
    begun = seconds(events[0]["utc"])
    return [{"at": round(seconds(s["t"]) - begun), "kind": s.get("kind") or "", "from": agent_name(s.get("from")), "to": agent_name(s.get("to")),
             "text": s.get("expert") or s.get("chem") or ""} for s in view.get("story", [])]


def shifts_of_work(told: list[dict], total: float) -> list[dict]:
    """When each specialist worked: from a request to the next message the specialist sends, like in AILSA's viewer. The first briefing is no request."""
    found = []
    for agent in ROLES.values():
        since = None
        for s in told:
            if since is None and s["to"] == agent and s["kind"] != "brief":
                since = s["at"]
            elif since is not None and s["from"] == agent and s["to"]:
                found.append({"agent": agent, "from": since, "to": max(s["at"], since + 1)})
                since = None
        if since is not None:
            found.append({"agent": agent, "from": since, "to": round(total)})
    return found


def phases(events: list[dict]) -> list[dict]:
    begun = seconds(events[0]["utc"])
    return [{"at": round(seconds(e["utc"]) - begun), "name": e["payload"].get("name") or ""} for e in events if e["type"] == "phase.started"]


def details(folder: Path, run: Path, total: float, view: dict) -> dict:
    """`view` is what AILSA's viewer made of the run; empty if it could not."""
    events = lines(run / "events.jsonl")
    logs = sessions(run)
    declared = newest(run / "final", "declaration.*.json")
    chosen = chosen_of(run, declared)
    reports = [path for path in (folder / "analysis/final_results.md", folder / "run.log") if path.exists()]  # the second is the coordinator's last account
    answer_from = solution_of(declared, chosen)[0] if chosen else ""
    source = run / "iterations" / answer_from / "compound.lsd"
    noted = hydrogen_shifts(source.read_text("utf-8", "replace")) if source.exists() else {}
    team = defaultdict(lambda: {"model": 0.0, "commands": 0.0, "output": 0})
    for name, log in logs:
        for key, value in work_of(log).items():
            team[name][key] = round(team[name][key] + value, 1)
    if "Coordinator" in team:
        team["Coordinator"]["commands"] = None  # its commands wait for the others
    told = story(view, events)
    if not chosen:  # a declared result without a structure is no proposal
        view = {key: value for key, value in view.items() if key not in ("structures", "atoms", "unsettled")}
        view["ledger"] = [{**c, "njA": None, "njB": None} for c in view.get("ledger", [])]
        told = [{**s, "kind": "end", "text": "Result declared: no structure proposed."} if s["kind"] == "declare" else s for s in told]
    return {
        "cost": cost(logs),
        "seconds": round(total, 1),
        "stages": stages(events, total),
        "team": [{"name": name, **work} for name, work in team.items()],
        "searches": searches(run, events, view),
        "answerFrom": answer_from,
        "constraints": constraints(view),
        "assumptions": [{"what": a["what"], "basis": a.get("basis") or ""} for a in view.get("assumptions", [])],
        "confidence": declared.get("confidence") or "",
        "candidates": candidates(run, declared),
        "none": "" if chosen else why_none(declared, events),
        "caveats": declared.get("caveats") or [],
        "open": declared.get("open_questions") or [],
        "next": declared.get("next_steps") or [],
        "molfile": (view.get("structures") or {}).get("A", {}).get("molblock") or "",
        "signals": signals(view, noted),
        "unsettled": [n - 1 for n in view.get("unsettled", [])],
        "correlations": correlations(view) if view.get("structures") else [],
        "story": told,
        "work": shifts_of_work(told, total),
        "phases": phases(events),
        "report": reports[0].read_text("utf-8", "replace") if reports else "",
    }
