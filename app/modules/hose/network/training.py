"""Train one network, and write what it says about the signals of the test group."""

from __future__ import annotations

import random
import time
from pathlib import Path

import numpy as np
import torch

from app.modules.hose.network.data import SEED, SOLVENTS, Packed
from app.modules.hose.network.model import VARIANTS, Network, loss

EXAMPLES = 48  # in a batch
RATE = 2e-3
OWN_ONLY = "3D, without automatic matches"  # learns from people's assignments only
NAMES = (*VARIANTS, OWN_ONLY)


def batches(data: Packed, chosen: np.ndarray, rng: random.Random | None = None) -> list[list[int]]:
    """Examples of like size share a batch, so that none gets too large. With `rng` in a new order each time."""
    size = np.diff(data["pairs_at"])[data["graph"][chosen]].astype(float)
    if rng:
        size *= np.array([rng.uniform(0.8, 1.25) for _ in size])
    ordered = chosen[np.argsort(size, kind="stable")].tolist()
    found = [ordered[n:n + EXAMPLES] for n in range(0, len(ordered), EXAMPLES)]
    if rng:
        rng.shuffle(found)
    return found


@torch.no_grad()
def predict(model: Network, data: Packed, chosen: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The signals of the examples and their predicted shifts."""
    model.eval()
    rows, values = [], []
    for group in batches(data, chosen):
        batch, found = data.batch(group)
        rows.append(found)
        values.append(model(batch).numpy())
    return np.concatenate(rows), np.concatenate(values)


def errors(data: Packed, rows: np.ndarray, shifts: np.ndarray) -> str:
    off, nucleus = np.abs(shifts - data["shift"][rows]), data["nucleus"][rows]
    return ", ".join(f"{name} {off[nucleus == n].mean():.3f}" for n, name in enumerate(("13C", "1H")) if (nucleus == n).any())


def train(folder: Path, name: str, epochs: int, seed: int, threads: int, result: Path) -> None:
    torch.set_num_threads(threads)
    torch.manual_seed(SEED + seed)
    rng = random.Random(SEED + seed)
    data = Packed(folder)
    keep = data["origin"][:] != data.origins.index("automatic") if name == OWN_ONLY else None
    learned, watched, tested = (data.examples(n) for n in range(3))
    if keep is not None:
        learned = learned[[keep[a:b].any() for a, b in zip(data["signals_at"][learned], data["signals_at"][learned + 1])]]
    model = Network(VARIANTS["3D" if name == OWN_ONLY else name], len(SOLVENTS))
    optimiser = torch.optim.AdamW(model.parameters(), lr=RATE, weight_decay=1e-2)
    steps = epochs * -(-len(learned) // EXAMPLES)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, RATE, total_steps=steps, pct_start=0.1)
    started = time.monotonic()
    for epoch in range(1, epochs + 1):
        model.train()
        for group in batches(data, learned, rng):
            batch, _ = data.batch(group, keep)
            optimiser.zero_grad(set_to_none=True)
            loss(model, batch).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
            schedule.step()
        print(f"{name}, seed {seed}, epoch {epoch} of {epochs}, {time.monotonic() - started:.0f} s: "
              f"mean error on watched compounds {errors(data, *predict(model, data, watched))} ppm", flush=True)
    rows, shifts = predict(model, data, tested)
    result.parent.mkdir(parents=True, exist_ok=True)
    np.savez(result, row=data["row"][rows], shift=shifts)
    torch.save({"variant": name, "seed": seed, "epochs": epochs, "state": model.state_dict()}, result.with_suffix(".pt"))
