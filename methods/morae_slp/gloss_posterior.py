"""Frame occupancy for an occurrence in a transcript-conditioned CTC path."""

from __future__ import annotations

import numpy as np


def occurrence_posteriors(log_probs: np.ndarray, gloss: list[int]) -> tuple[float, np.ndarray]:
    """Return CTC log likelihood and [T, len(gloss)] nonblank-state occupancies."""
    if not gloss or any(i <= 0 or i >= log_probs.shape[1] for i in gloss):
        raise ValueError("Expected a nonempty CTC transcript of valid nonblank indices")
    frames = len(log_probs)
    if frames == 0:
        raise ValueError("CTC input has no frames")
    units = np.zeros(2 * len(gloss) + 1, dtype=int)
    units[1::2] = gloss
    emissions = log_probs[:, units].astype(np.float64, copy=False)
    movable = np.r_[False, False, (units[2:] != 0) & (units[2:] != units[:-2])]
    alpha = np.full(emissions.shape, -np.inf)
    beta = np.full(emissions.shape, -np.inf)
    alpha[0, :2] = emissions[0, :2]
    beta[-1, -2:] = 0
    for i in range(1, frames):
        previous = alpha[i - 1]
        skip = np.where(movable[2:], previous[:-2], -np.inf)
        total = np.logaddexp(previous, np.r_[-np.inf, previous[:-1]])
        total[2:] = np.logaddexp(total[2:], skip)
        alpha[i] = emissions[i] + total
    z = float(np.logaddexp(alpha[-1, -1], alpha[-1, -2]))
    if not np.isfinite(z):
        return z, np.zeros((frames, len(gloss)))
    for i in range(frames - 2, -1, -1):
        following = emissions[i + 1] + beta[i + 1]
        skip = np.where(movable[2:], following[2:], -np.inf)
        total = np.logaddexp(following, np.r_[following[1:], -np.inf])
        total[:-2] = np.logaddexp(total[:-2], skip)
        beta[i] = total
    return z, np.exp(alpha[:, 1::2] + beta[:, 1::2] - z)
