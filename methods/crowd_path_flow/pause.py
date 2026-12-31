"""Stop a training between two steps and go on later as if nothing had happened: weights, their average, optimizer, step and every source of chance."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn


def store(path: Path, step: int, named: list[tuple[str, nn.Parameter]], ema: dict[str, Tensor], opt: torch.optim.Optimizer, chance: dict[str, np.random.Generator]) -> None:
    """written next to `path` and then renamed, so there is always one whole file"""
    path.parent.mkdir(parents=True, exist_ok=True)
    state = dict(step=step, net={n: q.detach() for n, q in named}, ema=ema, opt=opt.state_dict(), chance={n: g.bit_generator.state for n, g in chance.items()},
                 cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state() if torch.cuda.is_available() else None)
    torch.save(state, path.with_suffix(".new"))
    os.replace(path.with_suffix(".new"), path)


def resume(path: Path, named: list[tuple[str, nn.Parameter]], ema: dict[str, Tensor], opt: torch.optim.Optimizer, chance: dict[str, np.random.Generator]) -> int:
    """puts everything back in place; returns the number of steps already made"""
    state = torch.load(path, map_location="cpu", weights_only=True)
    if set(state["net"]) != {n for n, _ in named} or set(state["chance"]) != set(chance):
        raise ValueError(f"{path} belongs to another training")
    with torch.no_grad():
        for n, q in named:
            q.copy_(state["net"][n])
            ema[n].copy_(state["ema"][n])
    opt.load_state_dict(state["opt"])
    for n, g in chance.items():
        g.bit_generator.state = state["chance"][n]
    torch.set_rng_state(state["cpu"])
    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state(state["cuda"])
    return state["step"]
