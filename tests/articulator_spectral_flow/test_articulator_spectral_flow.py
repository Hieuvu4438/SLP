import itertools
import math

import numpy as np
import pytest
import torch

from methods.articulator_spectral_flow.coupling import match_noise
from methods.articulator_spectral_flow.flow import integrate
from methods.articulator_spectral_flow.model import SpectralDiT
from methods.articulator_spectral_flow.representation import PART_CHANNELS, WIDTH, PoseCodec
from methods.articulator_spectral_flow.spectral import SpectralGrid, TemporalGrid
from slp.temporal_tensors import valid_mask


def test_physical_pose_roundtrip_and_partition():
    assert sorted(channel for part in PART_CHANNELS for channel in part) == list(range(WIDTH))
    codec = PoseCodec(np.zeros(133), np.ones(133), torch.full((41, 3), .18))
    x = torch.randn(3, 6, 133) * .15
    encoded = codec.encode(x)
    torch.testing.assert_close(codec.decode(encoded), x)
    torch.testing.assert_close(torch.linalg.det(codec.rotations(encoded)), torch.ones(3, 6, 41))
    codec.decode(encoded.requires_grad_()).square().mean().backward()
    assert torch.isfinite(encoded.grad).all()


def test_ragged_cosine_bands_and_padding():
    lengths = torch.tensor([48, 31, 1])
    fps = torch.tensor([24., 30., 25.])
    grid = SpectralGrid(lengths, 51, fps, 3.)
    i = torch.arange(48, dtype=torch.float64) + .5
    slow = torch.cos(math.pi * i * 4 / 48)
    fast = torch.cos(math.pi * i * 20 / 48)
    samples = torch.zeros(3, 51, 2)
    samples[0, :48, 0] = slow.float()
    samples[0, :48, 1] = fast.float()
    samples[1, :31] = torch.randn(31, 2)
    samples[2, 0] = 2.
    samples[~grid.mask] = float("nan")
    low, high = grid.split(samples)
    assert grid.low_lengths.tolist() == [13, 7, 1]
    assert low[0, :, 1].abs().max() < 2e-6
    assert high[0, :, 0].abs().max() < 2e-6
    torch.testing.assert_close(grid.merge(low, high), samples.nan_to_num(), atol=5e-6, rtol=5e-6)
    torch.testing.assert_close(low.square().sum() + high.square().sum(), samples.nan_to_num().square().sum())


@pytest.mark.parametrize("mode", SpectralDiT.MODES)
def test_single_clip_unchanged_by_other_lengths_and_pads(mode):
    net = SpectralDiT(mode, 16, 32, 1, 4, 0).eval()
    # The zero-initialized heads would hide any mistake in mask propagation.
    for head in net.outputs:
        torch.nn.init.normal_(head.weight, std=.01)
    lengths = torch.tensor([31, 48])
    fps = torch.tensor([25., 30.])
    x = torch.randn(2, 48, WIDTH)
    x[0, 31:] = 100
    t = torch.tensor([.4, .2])
    text = torch.randn(2, 4, 32)
    text_mask = torch.ones(2, 4, dtype=torch.bool)

    def run(x, t, text, text_mask, lengths, fps):
        mask = valid_mask(lengths, x.shape[1])
        x = x.masked_fill(~mask[..., None], 0)
        grid_type = {"spectral": SpectralGrid, "temporal": TemporalGrid}.get(mode)
        grid = grid_type(lengths, x.shape[1], fps, 3.) if grid_type else None
        return net(x, t, text, text_mask, lengths, fps, mask, grid)

    alone = run(x[:1, :31], t[:1], text[:1], text_mask[:1], lengths[:1], fps[:1])
    batched = run(x, t, text, text_mask, lengths, fps)
    torch.testing.assert_close(alone[0], batched[0, :31], atol=2e-6, rtol=1e-5)
    assert torch.count_nonzero(batched[0, 31:]) == 0
    batched.square().mean().backward()
    assert all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)


@pytest.mark.parametrize("solver,expected", [("euler", 5), ("midpoint", 10)])
def test_target_replanning_exact_endpoint(solver, expected):
    mask = torch.tensor([[True, False], [True, True]])
    target = torch.randn(2, 2, 4).masked_fill(~mask[..., None], 0)
    times = []

    def oracle(x, t, *args):
        times.append(float(t[0]))
        return target

    result = integrate(oracle, torch.randn_like(target), None, None, None, None, mask, None,
                       steps=5, solver=solver, prediction="target", guidance=1)
    torch.testing.assert_close(target, result)
    assert len(times) == expected and max(times) < 1


def test_temporal_control_grid_isometry():
    lengths = torch.tensor([47, 20, 1])
    grid = TemporalGrid(lengths, 49, torch.tensor([24., 25., 30.]), 3.)
    x = torch.randn(3, 49, 5).masked_fill(~grid.mask[..., None], 0)
    coarse, detail = grid.split(x)
    torch.testing.assert_close(coarse.square().sum() + detail.square().sum(), x.square().sum())
    torch.testing.assert_close(grid.merge(coarse, detail), x)


@pytest.mark.parametrize("mode", ["pose_ot", "spectral_ot"])
def test_assignment_matches_brute_force_on_target_specific_grids(mode):
    gen = torch.Generator().manual_seed(100)
    noise = torch.randn(4, 20, 3, generator=gen)
    lengths = torch.tensor([20, 4, 19, 11])
    fps = torch.tensor([25., 25., 30., 24.])
    grid = SpectralGrid(lengths, noise.shape[1], fps, 3.)
    target = torch.randn(4, 20, 3, generator=gen).masked_fill(~grid.mask[..., None], 0)
    pose_cost = torch.empty(4, 4)
    spectral_cost = torch.empty(4, 4)
    for donor in range(len(noise)):
        error = (noise[donor] - target).masked_fill(~grid.mask[..., None], 0)
        pose_cost[donor] = error.square().sum((1, 2)) / lengths
        spectral_cost[donor] = grid.split(error)[1].square().sum((1, 2)) / lengths
    strength = .7
    cost = pose_cost
    if mode == "spectral_ot":
        cost = cost + strength * cost.mean() * spectral_cost / spectral_cost.mean()
    cols = torch.arange(len(noise))
    expected = min(itertools.permutations(range(len(noise))), key=lambda perm: cost[list(perm), cols].sum())
    actual = match_noise(noise, target, lengths, fps, mode, 3., strength)
    assert torch.equal(actual, noise[list(expected)])


def test_band_scaling_changes_only_detail_and_is_invertible():
    lengths = torch.tensor([33, 51])
    grid = SpectralGrid(lengths, 51, torch.tensor([25., 24.]), 3.)
    x = torch.randn(2, 51, 5).masked_fill(~grid.mask[..., None], 0)
    gain = torch.linspace(.2, 2, 5)
    modulated = grid.scale_detail(x, gain)
    low, high = grid.split(x)
    low2, high2 = grid.split(modulated)
    torch.testing.assert_close(low2, low)
    torch.testing.assert_close(high2, high * gain)
    torch.testing.assert_close(grid.scale_detail(modulated, gain.reciprocal()), x)


def test_band_guidance_weights_conditional_difference_and_preserves_nfe():
    lens = torch.tensor([12, 9])
    fps = torch.full((2,), 12.)
    mask = valid_mask(lens, 12)
    grid = SpectralGrid(lens, 12, fps, 2.)
    x = torch.randn(2, 12, 3)
    t = torch.randn(2, 4, 3)
    cond = torch.randn_like(x).masked_fill(~mask[..., None], 0)
    base = torch.randn_like(x).masked_fill(~mask[..., None], 0)

    class Oracle:
        null_text = torch.zeros(3)

        def __init__(self):
            self.calls = 0

        def __call__(self, state, time, context, *args):
            self.calls += 1
            return cond if torch.equal(context, t) else base

    oracle = Oracle()
    shared = dict(steps=5, solver="euler", prediction="target")
    args = (oracle, x, t, None, lens, fps, mask, None)
    result = integrate(*args, **shared, guidance=2., detail_guidance=.5, guidance_grid=grid)
    low, high = grid.split(cond - base)
    torch.testing.assert_close(result, base + grid.merge(2 * low, .5 * high))
    assert oracle.calls == 10
    same = integrate(*args, **shared, guidance=2., detail_guidance=2.)
    default = integrate(*args, **shared, guidance=2.)
    torch.testing.assert_close(same, default)
    baseline = integrate(*args, **shared, guidance=1., detail_guidance=1.)
    torch.testing.assert_close(baseline, cond)
    assert oracle.calls == 35


@pytest.mark.parametrize("solver, calls", [("euler", 5), ("midpoint", 10)])
def test_early_guidance_preserves_specified_network_evaluations(solver, calls):
    class Oracle:
        null_text = torch.zeros(1)

        def __init__(self):
            self.null_times = []
            self.nfe = 0

        def __call__(self, x, t, text, *args):
            self.nfe += 1
            if not text.any():
                self.null_times.append(float(t[0]))
            return torch.ones_like(x)

    model = Oracle()
    state = torch.zeros(2, 4, 1)
    mask = torch.ones(2, 4, dtype=torch.bool)
    text = torch.ones(2, 3, 1)
    result = integrate(model, state, text, None, None, None, mask, None,
                       steps=3, solver=solver, prediction="target", guidance=2., guidance_steps=2)
    torch.testing.assert_close(result, torch.ones_like(state))
    assert model.nfe == calls
    assert len(model.null_times) == (2 if solver == "euler" else 4)
    assert all(time < 2 / 3 for time in model.null_times)
