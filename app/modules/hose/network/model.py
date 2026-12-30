"""The network. Each atom gathers what its neighbours know, several times, and then its shift is read off."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from app.modules.hose.network.graphs import BOND_TYPES, FAR, NODE, REACH

WIDTH = 96
PAIR = 32  # numbers for a pair of atoms
ROUNDS = 4
WAVES = 24  # numbers that describe a distance
LONGEST = REACH + 1.0  # Å; three bonds reach further than REACH only in stretched chains
CENTRE = torch.tensor([95.0, 4.5])  # ppm, 13C and 1H
SCALE = torch.tensor([50.0, 2.5])


@dataclass(frozen=True)
class Inputs:
    """What a network is told about an atom."""
    space: bool  # distances, and neighbours in space
    solvent: bool


VARIANTS = {"flat": Inputs(False, False), "3D": Inputs(True, False), "3D and solvent": Inputs(True, True)}


@dataclass
class Batch:
    atoms: torch.Tensor
    pairs: torch.Tensor
    apart: torch.Tensor
    bond: torch.Tensor
    distance: torch.Tensor
    solvent: torch.Tensor  # of each atom
    members: torch.Tensor  # atoms whose values are averaged ...
    signal: torch.Tensor  # ... to this signal
    nucleus: torch.Tensor  # of each signal, 0 for 13C and 1 for 1H
    shift: torch.Tensor
    weight: torch.Tensor


class Network(nn.Module):
    def __init__(self, inputs: Inputs, solvents: int, width: int = WIDTH, rounds: int = ROUNDS) -> None:
        super().__init__()
        self.inputs = inputs
        self.enter = nn.Linear(NODE, width)
        self.solvent = nn.Embedding(solvents, width) if inputs.solvent else None
        self.apart = nn.Embedding(FAR + 1, PAIR)
        self.bond = nn.Embedding(len(BOND_TYPES) + 1, PAIR)
        self.waves = nn.Linear(WAVES, PAIR) if inputs.space else None
        self.register_buffer("centres", torch.linspace(0.8, LONGEST, WAVES))
        self.filters = nn.ModuleList(nn.Linear(PAIR, width) for _ in range(rounds))
        self.send = nn.ModuleList(nn.Linear(width, width) for _ in range(rounds))
        self.update = nn.ModuleList(nn.Sequential(nn.LayerNorm(2 * width), nn.Linear(2 * width, 2 * width), nn.SiLU(),
                                                  nn.Linear(2 * width, width)) for _ in range(rounds))
        self.read = nn.ModuleList(nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1))
                                  for _ in SCALE)

    def forward(self, b: Batch) -> torch.Tensor:
        """The shift of each signal in ppm."""
        told, about, apart, bond, distance = b.pairs[0], b.pairs[1], b.apart, b.bond, b.distance
        if not self.inputs.space:
            near = apart < FAR
            told, about, apart, bond = told[near], about[near], apart[near], bond[near]
        x = self.enter(b.atoms)
        if self.solvent is not None:
            x = x + self.solvent(b.solvent)
        pair = self.apart(apart) + self.bond(bond)
        if self.waves is not None:
            step = self.centres[1] - self.centres[0]
            pair = pair + self.waves(torch.exp(-0.5 * ((distance[:, None] - self.centres) / step) ** 2))
        pair = nn.functional.silu(pair)
        if self.waves is not None:  # neighbours in space fade out towards REACH, those over bonds always count
            fade = 0.5 * (torch.cos(torch.pi * (distance / REACH).clamp(max=1)) + 1)
            pair = pair * torch.where(apart < FAR, 1.0, fade)[:, None]
        for filters, send, update in zip(self.filters, self.send, self.update):
            heard = torch.zeros_like(x).index_add_(0, told, send(x).index_select(0, about) * filters(pair)) / 5
            x = x + update(torch.cat([x, heard], 1))
        count = len(b.nucleus)
        nucleus = b.nucleus[b.signal]
        chosen = x[b.members]
        values = torch.where(nucleus == 0, self.read[0](chosen)[:, 0], self.read[1](chosen)[:, 0])
        sums = values.new_zeros(count).index_add_(0, b.signal, values)
        sizes = values.new_zeros(count).index_add_(0, b.signal, torch.ones_like(values))
        return sums / sizes * SCALE[b.nucleus] + CENTRE[b.nucleus]


def loss(model: Network, b: Batch) -> torch.Tensor:
    off = (model(b) - b.shift).abs() / SCALE[b.nucleus]
    return (off * b.weight).sum() / b.weight.sum()
