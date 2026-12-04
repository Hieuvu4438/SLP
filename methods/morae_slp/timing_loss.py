"""Flow-matching loss for relative arm and finger timing."""

from __future__ import annotations

import math

from torch import Tensor
from torch.nn import functional as F


def timing_projection(
    error: Tensor,
    anchor: Tensor,
    *,
    shared_direction: bool = False,
) -> Tensor:
    """Project the velocity error onto a differential or shared retiming tangent.

    Input [B,T,133] is in the normalized SOKE feature layout. Each
    articulator is scaled by its channel count. The return is one mean
    squared projection per clip. The anchor must depend only on the noisy
    state and conditioning to preserve the population flow solution.
    """
    arm, fingers = slice(12, 30), slice(30, 120)
    direction = anchor[:, :, 12:120].detach().float().transpose(1, 2)
    smooth = F.avg_pool1d(direction, 5, stride=1).transpose(1, 2)
    derivative = (smooth[:, 2:] - smooth[:, :-2]) / 2
    a = derivative[:, :, :18] / math.sqrt(18)
    f = derivative[:, :, 18:] / math.sqrt(90)
    ea = error[:, 3:-3, arm].float() / math.sqrt(18)
    ef = error[:, 3:-3, fingers].float() / math.sqrt(90)
    ra, rf = a.norm(dim=-1), f.norm(dim=-1)
    pa = (ea * a).sum(dim=-1) / ra.clamp_min(1e-6)
    pf = (ef * f).sum(dim=-1) / rf.clamp_min(1e-6)
    norm = (ra.square() + rf.square()).sqrt().clamp_min(1e-6)
    if shared_direction:
        projected = (ra * pa + rf * pf) / norm
    else:
        projected = (rf * pa - ra * pf) / norm
    return projected.square().mean(dim=-1)


def relative_timing_loss(
    error: Tensor,
    noisy_state: Tensor,
    time: Tensor,
    *,
    shared_direction: bool = False,
) -> Tensor:
    weight = ((time.float() - 0.4) / 0.4).clamp(0, 1)
    return (weight * timing_projection(
        error, noisy_state, shared_direction=shared_direction,
    )).mean()
