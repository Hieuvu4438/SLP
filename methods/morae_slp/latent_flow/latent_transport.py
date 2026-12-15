"""Train-only path modifications for the latent-flow pilot."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy.fft import dct
from torch import Tensor

from ..core.data import valid_frames

PATHS = (
    "iid", "colored", "band_clock", "common_clock",
    "fixed_covariance", "phase_covariance", "shuffled_phase",
)
PHASE_PATHS = ("fixed_covariance", "phase_covariance", "shuffled_phase")


def low_mode_counts(lengths: Tensor) -> Tensor:
    return (lengths + 3) // 4


def low_band(values: Tensor, lengths: Tensor) -> Tensor:
    """Orthogonal DCT projection onto the first ceil(T/4) modes of each valid clip."""
    _, frames, _ = values.shape
    device = values.device
    indices = torch.arange(frames, device=device)
    modes = torch.arange((frames + 3) // 4, device=device)
    with torch.autocast(device.type, enabled=False):
        length = lengths[:, None, None].float()
        angle = (indices[None, :, None] + 0.5) * modes * (torch.pi / length)
        factor = torch.where(modes == 0, 1.0, 2.0).div(length).sqrt()
        basis = angle.cos() * factor
        basis = basis * (indices[None, :, None] < lengths[:, None, None])
        basis = basis * (modes[None, None, :] < low_mode_counts(lengths)[:, None, None])
        return basis @ (basis.transpose(1, 2) @ values.float())


def fit_band_power(train_latents: list[Tensor]) -> float:
    """Ratio of power per coefficient in the low and high bands of train clips."""
    power = np.zeros(2, dtype=np.float64)
    count = np.zeros(2, dtype=np.int64)
    for q in train_latents:
        spectrum = np.square(dct(q.numpy(), axis=0, norm="ortho"), dtype=np.float64)
        cut = (len(q) + 3) // 4
        for i, band in enumerate((spectrum[:cut], spectrum[cut:])):
            power[i] += band.sum()
            count[i] += band.size
    if min(count) == 0 or min(power) <= 0:
        raise ValueError("Band calibration needs nonzero power in both bands")
    # Geometric shrink toward white and cap the variance ratio.
    return float(np.clip(np.sqrt((power[0] / count[0]) / (power[1] / count[1])), .25, 4.))


def colored_source(noise: Tensor, lengths: Tensor, band_power: float) -> Tensor:
    """Color the source while keeping its expected squared norm at T*d."""
    fraction = low_mode_counts(lengths).float() / lengths
    high = (1 + fraction * (band_power - 1)).rsqrt()[:, None, None]
    clean = noise * valid_frames(lengths, noise.shape[1]).unsqueeze(-1)
    return high * (clean + (band_power**.5 - 1) * low_band(clean, lengths))


def window_shape(width: int, device: torch.device) -> Tensor:
    k = torch.arange(width, device=device, dtype=torch.float32)
    return (2 / width)**.5 * torch.cos(torch.pi * (k + .5) / width)


def window_coefficients(values: Tensor, n_windows: int, width: int) -> Tensor:
    shape = window_shape(width, values.device)
    return (values[:, :n_windows*width].float().unflatten(1, (n_windows, width))
            * shape[None, None, :, None]).sum(2)


def coupled_noise(
    noise: Tensor, t: Tensor, directions: Tensor, correlation: Tensor, width: int,
) -> tuple[Tensor, Tensor]:
    """Two orthogonal mode pairs per complete window. Return n and d(n)/dt."""
    windows = noise.shape[1] // width
    if not windows:
        return noise, torch.zeros_like(noise)
    with torch.autocast(noise.device.type, enabled=False):
        amplitudes = window_coefficients(noise, windows, width) @ directions.float()
        wrist, hand = amplitudes[..., ::2], amplitudes[..., 1::2]
        rho = 4 * t * (1 - t) * correlation
        rho_dot = (4 - 8 * t) * correlation
        root = (1 - rho.square()).sqrt()
        delta = rho * wrist + (root - 1) * hand
        derivative = rho_dot * (wrist - rho / root * hand)
        coefficients = torch.stack((delta, derivative), dim=0) @ directions[:, 1::2].T.float()
        shape = window_shape(width, noise.device)[None, None, None, :, None]
        frames = (coefficients.unsqueeze(-2) * shape).flatten(2, 3)
        frames = torch.nn.functional.pad(frames, (0, 0, 0, noise.shape[1] - windows*width))
    return noise + frames[0], frames[1]


@dataclass
class Transport:
    kind: str
    clock_shift: float = .25
    window: int = 12
    band_power: float | None = None
    directions: Tensor | None = None

    def __post_init__(self):
        if self.kind not in PATHS or not 0 <= self.clock_shift <= .6 or self.window < 2:
            raise ValueError("Invalid latent transport configuration")

    def source(self, noise: Tensor, lengths: Tensor) -> Tensor:
        if self.kind != "colored":
            return noise
        if self.band_power is None:
            raise ValueError("Colored source requires train calibration")
        return colored_source(noise, lengths, self.band_power)

    def pair(self, q: Tensor, eps: Tensor, time: Tensor, lengths: Tensor,
             correlation: Tensor | None = None) -> tuple[Tensor, Tensor]:
        valid = valid_frames(lengths, q.shape[1]).unsqueeze(-1)
        t = time[:, None, None]
        noise = self.source(eps * valid, lengths)
        if self.kind in PHASE_PATHS:
            if self.directions is None or correlation is None:
                raise ValueError("Phase path requires directions and window correlations")
            if correlation.shape != (len(q), q.shape[1] // self.window, 2):
                raise ValueError("Incompatible window correlations")
            mask = torch.arange(correlation.shape[1], device=q.device)
            mask = mask[None, :, None] < (lengths[:, None, None] // self.window)
            noise, derivative = coupled_noise(
                noise, t, self.directions, correlation * mask, self.window,
            )
            rate = q - noise + (1 - t) * derivative
        else:
            rate = q - noise
        state = (1 - t) * noise + t * q
        if self.kind == "common_clock":
            shift = self.clock_shift * rate
        elif self.kind == "band_clock":
            # Advance the faster band while testing a delayed low band.
            shift = self.clock_shift * (rate - 2 * low_band(rate, lengths))
        else:
            return state * valid, rate * valid
        return (state + t * (1 - t) * shift) * valid, (rate + (1 - 2 * t) * shift) * valid
