import math

import torch

from configs.experiments.articulator_spectral_flow.compare_solver_bands import (
    MANUAL_CHANNELS,
    band_swaps,
)
from methods.articulator_spectral_flow.representation import WIDTH
from methods.articulator_spectral_flow.spectral import SpectralGrid


def test_band_swaps_isolate_temporal_scale_and_manual_channels():
    grid = SpectralGrid(torch.tensor([48]), 51, torch.tensor([24.]), 3.)
    time = (torch.arange(51, dtype=torch.float64) + .5) / 48
    slow = (math.pi * 4 * time).cos().float()[None, :, None].expand(1, 51, WIDTH).clone()
    fast = (math.pi * 20 * time).cos().float()[None, :, None].expand_as(slow).clone()
    slow[~grid.mask] = 0
    fast[~grid.mask] = 0
    short = torch.ones_like(slow).masked_fill(~grid.mask[..., None], 0)
    long = short + slow + fast
    long[~grid.mask] = 100.
    result = band_swaps(short, long, grid)
    torch.testing.assert_close(result["euler5_low"], short + slow, atol=2e-6, rtol=1e-5)
    torch.testing.assert_close(result["euler5_high"], short + fast, atol=2e-6, rtol=1e-5)
    expected = short.clone()
    expected[..., list(MANUAL_CHANNELS)] += slow[..., list(MANUAL_CHANNELS)]
    torch.testing.assert_close(result["euler5_manual_low"], expected, atol=2e-6, rtol=1e-5)
    torch.testing.assert_close(result["midpoint_pose"], short + .5 * (slow + fast))


def test_dc_partition_separates_clip_mean_from_slow_variation():
    grid = SpectralGrid(torch.tensor([48]), 51, torch.tensor([24.]), 3.)
    time = (torch.arange(51, dtype=torch.float64) + .5) / 48
    slow = (math.pi * 4 * time).cos().float()[None, :, None].expand(1, 51, WIDTH).clone()
    slow[~grid.mask] = 0
    dc = torch.ones_like(slow).masked_fill(~grid.mask[..., None], 0)
    short = torch.zeros_like(slow)
    long = dc + slow
    long[~grid.mask] = float("nan")
    parts = band_swaps(short, long, grid, partition="dc")
    torch.testing.assert_close(parts["euler5_dc"], dc)
    torch.testing.assert_close(parts["euler5_dynamic_low"], slow, atol=2e-6, rtol=1e-5)
    channels = list(MANUAL_CHANNELS)
    torch.testing.assert_close(parts["euler5_manual_dc"][..., channels], dc[..., channels])
    assert not parts["euler5_manual_dc"][..., 0].any()
    assert not parts["euler5_proximal_dynamic_low"][..., list(MANUAL_CHANNELS)].any()
