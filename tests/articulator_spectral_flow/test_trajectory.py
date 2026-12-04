import math

import pytest
import torch

from methods.articulator_spectral_flow.spectral import SpectralGrid
from methods.articulator_spectral_flow.trajectory import trajectory_alignment


def build_fixture():
    lens = torch.tensor([48, 35])
    phase = (torch.arange(48, dtype=torch.float64)[None, :] + .5) / lens[:, None]
    low = (math.pi * 4 * phase).cos().float()
    high = (math.pi * 18 * phase).cos().float()
    grid = SpectralGrid(lens, 48, torch.tensor([24., 24.]), 3.)
    target = torch.zeros(2, 48, 246)
    target[..., 60] = .4 * low
    return grid, target, high


def test_direction_loss_ignores_low_band_gain_dc_and_inactive_tracks():
    grid, target, high = build_fixture()
    pred = .8 * target + 1.5
    pred[..., 60] += .4 * high
    pred[..., 12] += high
    pred[~grid.mask] = float("nan")
    t = torch.full((2,), .5)
    enabled = torch.ones(2, dtype=torch.bool)
    good = trajectory_alignment(pred, target, grid, t, enabled)
    assert good.item() == pytest.approx(0, abs=1e-6)
    wrong = trajectory_alignment(-target, target, grid, t, enabled)
    assert wrong.item() == pytest.approx(2, abs=1e-6)


def test_near_static_prediction_has_finite_gradient_but_keeps_text_drop_mask():
    grid, target, _ = build_fixture()
    pred = torch.zeros_like(target, requires_grad=True)
    loss = trajectory_alignment(pred, target, grid, torch.full((2,), .5),
                                torch.tensor([True, False]))
    loss.backward()
    assert torch.isfinite(pred.grad).all()
    assert pred.grad[0, :, 60].abs().sum() > 0
    assert pred.grad[0, :, :60].abs().sum() == 0
    assert pred.grad[1].abs().sum() == 0
    empty = trajectory_alignment(pred.detach(), torch.zeros_like(target), grid,
                                 torch.full((2,), .5), torch.tensor([True, True]))
    assert empty.item() == 0
