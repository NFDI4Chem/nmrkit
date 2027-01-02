"""Train the network of CSP5 further, or from zero, on a graphics card.

Assigned shifts are compared atom by atom. A list without atoms is paired with the prediction of the moment, by the same
cheapest pairing as in the test (lists.py), and counts LIST_WEIGHT as much. Trainings store their state after every pass and
when their time is up, and go on from there. A job ends after --hours.
"""

from __future__ import annotations

import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from app.modules.hose.shiftmodel.entries import NUCLEI, VOCABULARY, watched
from app.modules.hose.shiftmodel.geometry import Shapes
from app.modules.hose.shiftmodel.faults import weak
from app.modules.hose.shiftmodel.lists import CAP, distances, paired

REACH = 5.0  # Å
NEIGHBOURS = 20  # the nearest of an atom, as in CSP5
TOKENS = {6: 2, 8: 3, 1: 4, 7: 5, 17: 6, 16: 7, 35: 8, 9: 9, 53: 10, 14: 11, 15: 12}  # numbers of the elements in CSP5; others are 1
SCALE = {"13C": 50.0, "1H": 2.5}  # ppm; a network that starts from zero predicts in these units, around the middle
MIDDLE = {"13C": 95.0, "1H": 4.5}
POSSIBLE = {"13C": 400.0, "1H": 40.0}  # ppm from the middle; a prediction further away comes from a broken 3D structure
ADAPTER = 64  # hidden units of the part that knows the solvent, as in CSP5
LIST_WEIGHT = 0.2  # as CSP5's authors chose for 13C
CHECKED, GOOD = "nmrexp-more", 0.95  # of this origin only lists that fit CSP5 as well as this share of our own: structures read from drawings can be wrong
MOST_SKIPPED = 20  # steps of a pass; with more, the network itself is broken


@dataclass(frozen=True)
class Plan:
    nucleus: str
    start: str  # "csp5" or "zero"
    seed: int
    epochs: int
    rate: float
    atoms: int = 6000  # in a batch, hydrogens included
    weak: float = 1.0  # how many times as much an atom of the kinds in faults.WEAK counts
    cleaned: bool = False  # without the faults that faults.py finds


def network(plan: Plan) -> torch.nn.Module:
    from csp5._runtime.Predict_SMILES_FF.torch_model import PaiNNConfig, PaiNNModel

    if plan.start == "zero":
        model = PaiNNModel(PaiNNConfig(solvent_vocab_size=len(VOCABULARY), solvent_emb_dim=16, solvent_use_bias=True, solvent_adapter_hidden_dim=ADAPTER))
        for name, weights in model.named_parameters():  # PyTorch's own first weights make the numbers explode over the layers
            if name.startswith("solvent"):
                continue
            if name == "embedding.weight":
                torch.nn.init.uniform_(weights, -0.05, 0.05)
            elif name.endswith("bias"):
                torch.nn.init.zeros_(weights)
            elif weights.ndim == 2:
                torch.nn.init.xavier_uniform_(weights)
        return model
    from csp5._runtime.cascade_core import _infer_painn_config_overrides, _unwrap_state_dict
    from csp5.model_registry import get_model_spec

    state = _unwrap_state_dict(torch.load(get_model_spec(plan.nucleus, model_name=f"CSP5-{plan.nucleus}").weights_path, map_location="cpu", weights_only=True))
    model = PaiNNModel(PaiNNConfig(**_infer_painn_config_overrides(state)))
    model.load_state_dict(state)
    return model


class Data:
    """Entries of one nucleus with their 3D structures, as arrays."""

    def __init__(self, table, shapes: Shapes, nucleus: str, weak_counts: float = 1.0) -> None:
        self.shapes, self.nucleus = shapes, nucleus
        table = table[(table.nucleus == nucleus) & table.smiles.isin(shapes.place)].reset_index(drop=True)
        self.skeletons, self.smiles = table.skeleton.to_numpy(), table.smiles.to_numpy()
        self.shape = np.array([shapes.place[s] for s in table.smiles], dtype=np.int64)
        self.solvent, self.assigned = table.solvent.to_numpy(np.int64), table.assigned.to_numpy(bool)
        self.shifts = [np.asarray(s, np.float32) for s in table.shifts]
        self.atoms = [[np.asarray(g, np.int64) for g in groups] for groups in table.atoms]
        self.counts = None if weak_counts == 1.0 else self.weigh(weak_counts)
        self.origins = table.origin.to_numpy()
        self.pose = np.zeros(len(table), np.int64)  # the conformer that is used
        self.sizes = np.array([b - a for a, b in map(shapes.range, self.shape)])

    def weigh(self, weak_counts: float) -> list[np.ndarray]:
        """What each signal counts."""
        every = sorted(set(self.smiles))
        if len(every) < 1000:
            found = dict(zip(every, map(weak, every)))
        else:
            with ProcessPoolExecutor(min(8, os.cpu_count() or 1), mp_context=get_context("spawn")) as pool:
                found = dict(zip(every, pool.map(weak, every, chunksize=500)))
        return [np.array([weak_counts if not set(g.tolist()).isdisjoint(found[s]) else 1.0 for g in groups], np.float32) for s, groups in zip(self.smiles, self.atoms)]

    def draw(self, rng: np.random.Generator) -> None:
        """A conformer for each entry, by their shares."""
        self.pose = (rng.random(len(self))[:, None] > self.shapes.shares[self.shape].cumsum(1)).sum(1).clip(max=self.shapes.shares.shape[1] - 1)

    def __len__(self) -> int:
        return len(self.shape)

    def batches(self, chosen: np.ndarray, atoms: int, rng: np.random.Generator | None = None) -> list[np.ndarray]:
        """Molecules of like size together, in a new order each time if `rng` is given."""
        size = self.sizes[chosen] * (rng.uniform(0.85, 1.15, len(chosen)) if rng else 1.0)
        ordered, found, start = chosen[np.argsort(size, kind="stable")], [], 0
        while start < len(ordered):
            stop, most = start, 0
            while stop < len(ordered) and max(most, self.sizes[ordered[stop]]) * (stop - start + 1) <= max(atoms, self.sizes[ordered[stop]]):
                most = max(most, self.sizes[ordered[stop]])
                stop += 1
            found.append(ordered[start:stop])
            start = stop
        if rng:
            rng.shuffle(order := np.arange(len(found)))
            found = [found[i] for i in order]
        return found

    def batch(self, chosen: np.ndarray, device: str) -> tuple[dict, torch.Tensor, list[int]]:
        """Input of the network, the solvent of each signal, and how many signals each molecule has."""
        longest = int(self.sizes[chosen].max())
        positions = np.zeros((len(chosen), longest, 3), np.float32)
        elements, target = np.zeros((len(chosen), longest), np.int64), np.full((len(chosen), longest), -1, np.int64)
        counts, signals = [], 0
        for n, entry in enumerate(chosen):
            a, b = self.shapes.range(self.shape[entry])
            positions[n, :b - a], elements[n, :b - a] = self.shapes.positions[a:b, self.pose[entry]], self.shapes.elements[a:b]
            parents = self.shapes.parents[a:b]
            for group in self.atoms[entry]:
                members = group if self.nucleus == "13C" else np.flatnonzero(np.isin(parents, group))
                target[n, members] = signals
                signals += 1
            counts.append(len(self.atoms[entry]))
        place = torch.as_tensor(positions, device=device)
        real = torch.as_tensor(elements > 0, device=device)
        far = torch.cdist(place, place, compute_mode="donot_use_mm_for_euclid_dist")
        far = far.masked_fill(~(real[:, None] & real[:, :, None]) | torch.eye(longest, dtype=torch.bool, device=device), torch.inf)
        distance, nearest = far.topk(min(NEIGHBOURS, longest), dim=2, largest=False)
        molecule, told, rank = (distance < REACH).nonzero(as_tuple=True)
        about = nearest[molecule, told, rank]
        number = real.flatten().cumsum(0) - 1
        tokens = np.ones(256, np.int64)
        tokens[list(TOKENS)] = list(TOKENS.values())
        flat = elements.flatten() > 0
        return ({"node_attributes": torch.as_tensor(tokens[elements.flatten()[flat]], device=device), "node_coordinates": place[real],
                 "edge_indices": torch.stack([number[molecule * longest + told], number[molecule * longest + about]], 1),
                 "atom_index": torch.as_tensor(target.flatten()[flat], device=device), "num_targets": signals},
                torch.as_tensor(np.repeat(self.solvent[chosen], counts), device=device), counts)


def in_ppm(raw: torch.Tensor, plan: Plan) -> torch.Tensor:
    return raw[:, 0] if plan.start == "csp5" else raw[:, 0] * SCALE[plan.nucleus] + MIDDLE[plan.nucleus]


def goals(data: Data, chosen: np.ndarray, counts: list[int], predicted: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For the signals of a batch that have a known shift: their places, the shifts, and what they count."""
    places, shifts, weights, start = [], [], [], 0
    for entry, count in zip(chosen, counts):
        if data.assigned[entry]:
            own, wanted = np.arange(count), data.shifts[entry]
        else:
            own, wanted = paired(predicted[start:start + count], data.shifts[entry], data.nucleus)
        places.append(start + own)
        shifts.append(wanted)
        weights.append((1.0 if data.assigned[entry] else LIST_WEIGHT) * (np.ones(len(own)) if data.counts is None else data.counts[entry][own]))
        start += count
    return np.concatenate(places), np.concatenate(shifts).astype(np.float32), np.concatenate(weights).astype(np.float32)


@torch.no_grad()
def predict(model: torch.nn.Module, data: Data, chosen: np.ndarray, plan: Plan, device: str) -> dict[int, np.ndarray]:
    model.eval()
    found = {}
    for group in data.batches(chosen, plan.atoms):
        inputs, solvents, counts = data.batch(group, device)
        shifts = in_ppm(model(inputs, solvent_ids=solvents), plan).float().cpu().numpy()
        found.update(zip(group.tolist(), np.split(shifts, np.cumsum(counts)[:-1])))
    return found


def average_over_conformers(model: torch.nn.Module, data: Data, chosen: np.ndarray, plan: Plan, device: str) -> dict[int, np.ndarray]:
    """Shifts averaged over the conformers by their shares. One that gives no numbers is left out if another does."""
    shares, sums, weights = data.shapes.shares[data.shape], {}, {}
    for k in range(shares.shape[1]):
        data.pose = np.full(len(data), k)
        for entry, shifts in predict(model, data, chosen[shares[chosen, k] > 0], plan, device).items():
            if np.isfinite(shifts).all():
                sums[entry] = sums.get(entry, 0.0) + shares[entry, k] * shifts
                weights[entry] = weights.get(entry, 0.0) + shares[entry, k]
    data.pose = np.zeros(len(data), np.int64)
    return {entry: total / weights[entry] for entry, total in sums.items()}


def fitting(data: Data, plan: Plan, device: str) -> np.ndarray:
    """Which entries may be learned from, see CHECKED."""
    if "own" not in data.origins:
        raise SystemExit(f"{CHECKED} needs `own` among the origins: its limit comes from our own lists")
    published = Plan(plan.nucleus, "csp5", 0, 0, 0.0, plan.atoms)
    asked = np.flatnonzero((data.origins == "own") | (data.origins == CHECKED))
    found = predict(network(published).to(device), data, asked, published, device)
    off = np.full(len(data), np.inf)
    for entry, shifts in found.items():
        if np.isfinite(shifts).all():
            off[entry] = distances(shifts, data.shifts[entry], plan.nucleus).mean()
    limit = np.quantile(off[data.origins == "own"], GOOD)
    fits = (data.origins != CHECKED) | (off <= limit)
    print(f"{CHECKED}: {int((fits & (data.origins == CHECKED)).sum())} of {int((data.origins == CHECKED).sum())} lists are within {limit:.3f} ppm of CSP5", flush=True)
    return fits


def error(data: Data, found: dict[int, np.ndarray]) -> dict[str, float]:
    """Mean error on assigned shifts and on lists."""
    off, broken = {True: [], False: []}, 0
    for entry, shifts in found.items():
        if not np.isfinite(shifts).all():
            broken += 1
            continue
        places, wanted, _ = goals(data, np.array([entry]), [len(shifts)], shifts)
        off[bool(data.assigned[entry])].append(np.abs(shifts[places] - wanted))
        if not data.assigned[entry]:
            off[False].append(np.full(len(shifts) - len(places), CAP[data.nucleus]))
    return {**{name: round(float(np.concatenate(off[kind]).mean()), 4) for kind, name in ((True, "assigned"), (False, "lists")) if off[kind]},
            **({"no_number": broken} if broken else {})}


def train(plan: Plan, entries, shapes: Shapes, folder: Path, device: str, hours: float) -> bool:
    """True once the training is complete. `hours` is what this job may take."""
    folder.mkdir(parents=True, exist_ok=True)
    state_file, began = folder / "state.pt", time.monotonic()
    torch.manual_seed(plan.seed)
    data = Data(entries, shapes, plan.nucleus, plan.weak)
    kept_out = watched(entries.skeleton)
    is_watched = np.isin(data.skeletons, sorted(kept_out))
    may = np.ones(len(data), bool)
    if CHECKED in data.origins:
        if not (kept := folder / "fits.npy").exists():
            np.save(kept, fitting(data, plan, device))
        may = np.load(kept)
    learned, checked = np.flatnonzero(~is_watched & may), np.flatnonzero(is_watched & may)
    model = network(plan).to(device)
    average = torch.optim.swa_utils.AveragedModel(model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.999))
    optimiser = torch.optim.AdamW(model.parameters(), lr=plan.rate, weight_decay=1e-4)
    steps = len(data.batches(learned, plan.atoms, np.random.default_rng([plan.seed, 1])))  # nearly the same in every pass
    warm, total = min(1000, steps), steps * plan.epochs
    schedule = torch.optim.lr_scheduler.LambdaLR(optimiser, lambda n: min((n + 1) / warm, 0.5 * (1 + math.cos(math.pi * min(1, n / total))) + 1e-3))
    log, first, spent, skip = [], 0, 0.0, 0
    if state_file.exists():
        state = torch.load(state_file, map_location=device, weights_only=False)
        if Plan(**state["plan"]) != plan:  # the defaults stand for what older trainings did not know
            raise ValueError(f"{folder} holds another training: {state['plan']}")
        model.load_state_dict(state["model"])
        average.load_state_dict(state["average"])
        optimiser.load_state_dict(state["optimiser"])
        schedule.load_state_dict(state["schedule"])
        log, first, spent = state["log"], state["epoch"], state["seconds"]
        skip = state["steps"]  # of the pass that was not finished
    else:
        log.append({"epoch": 0, **error(data, predict(model, data, checked, plan, device))})
        print(f"{folder.name}: {len(learned)} entries, {steps} steps a pass; before training {log[-1]}", flush=True)
    unit = SCALE[plan.nucleus]

    def store(epoch: int, steps: int) -> None:
        unfinished = state_file.with_suffix(".unfinished")
        torch.save({"plan": asdict(plan), "epoch": epoch, "steps": steps, "model": model.state_dict(), "average": average.state_dict(),
                    "optimiser": optimiser.state_dict(), "schedule": schedule.state_dict(), "log": log, "seconds": spent + time.monotonic() - began}, unfinished)
        os.replace(unfinished, state_file)

    for epoch in range(first + 1, plan.epochs + 1):
        model.train()
        data.draw(np.random.default_rng([plan.seed, epoch, 1]))
        started, seen, sum_, done, skipped = time.monotonic(), 0, 0.0, 0, 0
        for n, group in enumerate(data.batches(learned, plan.atoms, np.random.default_rng([plan.seed, epoch])), 1):
            if n <= skip:
                continue
            if time.monotonic() - began > hours * 3600:
                store(epoch - 1, n - 1)
                print(f"{folder.name}: the time given is used up in pass {epoch}, step {n} of {steps}", flush=True)
                return False
            inputs, solvents, counts = data.batch(group, device)
            predicted = in_ppm(model(inputs, solvent_ids=solvents), plan)
            shifts = predicted.detach().float().cpu().numpy()
            sound = np.array([(np.abs(s - MIDDLE[plan.nucleus]) < POSSIBLE[plan.nucleus]).all() for s in np.split(shifts, np.cumsum(counts)[:-1])])
            if not sound.all():  # again without them: left out of the loss alone, they would still spoil the gradient
                print(f"{folder.name}: no possible shifts for {[data.smiles[e] for e in group[~sound][:5]]}, pass {epoch}, step {n}", flush=True)
                if sound.mean() < 0.5:
                    raise FloatingPointError(f"{folder.name}: the network gives no possible shifts in pass {epoch}, step {n}")
                group = group[sound]
                inputs, solvents, counts = data.batch(group, device)
                predicted = in_ppm(model(inputs, solvent_ids=solvents), plan)
                shifts = predicted.detach().float().cpu().numpy()
            places, wanted, weights = goals(data, group, counts, shifts)
            if not len(places):
                continue
            weights = torch.as_tensor(weights, device=device)
            off = (predicted[torch.as_tensor(places, device=device)] - torch.as_tensor(wanted, device=device)).abs() / unit
            value = (off * weights).sum() / weights.sum()
            if not torch.isfinite(value):
                raise FloatingPointError(f"{folder.name}: the loss is not a number in pass {epoch}, step {n}")
            optimiser.zero_grad(set_to_none=True)
            value.backward()
            if not torch.isfinite(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)):
                skipped += 1
                print(f"{folder.name}: step {n} of pass {epoch} left out, its gradient is not a number", flush=True)
                if skipped > MOST_SKIPPED:
                    raise FloatingPointError(f"{folder.name}: more than {MOST_SKIPPED} such steps in pass {epoch}")
                continue
            optimiser.step()
            schedule.step()
            average.update_parameters(model)
            seen, sum_, done = seen + len(group), sum_ + float(value.detach()), done + 1
            if n % 200 == 0:
                print(f"{folder.name}: pass {epoch}, step {n} of {steps}, {seen / (time.monotonic() - started):.0f} structures a second", flush=True)
        skip, data.pose = 0, np.zeros(len(data), np.int64)
        rate = seen / (time.monotonic() - started)
        log.append({"epoch": epoch, "loss_ppm": round(sum_ / max(1, done) * unit, 4), "structures_a_second": round(rate), **error(data, predict(average, data, checked, plan, device))})
        print(f"{folder.name}: {log[-1]}", flush=True)
        store(epoch, 0)
        (folder / "log.json").write_text(json.dumps({"plan": asdict(plan), "hours": round((spent + time.monotonic() - began) / 3600, 3), "passes": log}, indent=1))
    torch.save({"plan": asdict(plan), "state": {k.removeprefix("module."): v.cpu() for k, v in average.state_dict().items() if k != "n_averaged"}}, folder / "model.pt")
    return True


def load(file: Path, device: str) -> tuple[torch.nn.Module, Plan]:
    kept = torch.load(file, map_location="cpu", weights_only=True)
    plan = Plan(**kept["plan"])
    model = network(plan)
    model.load_state_dict(kept["state"])
    return model.to(device), plan


__all__ = ["NUCLEI", "Data", "Plan", "Shapes", "average_over_conformers", "load", "predict", "train"]
