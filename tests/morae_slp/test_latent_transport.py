"""Numerical invariants and controls for the separate SignRAE transport pilot."""

import numpy as np
import pytest
import torch
from scipy.fft import dct, idct

from methods.morae_slp.articulation_transport import Windows, shuffled_correlations
from methods.morae_slp.data import valid_frames
from methods.morae_slp.latent_flow_pilot import PilotDataset, collate
from methods.morae_slp.latent_transport import (
    PATHS,
    Transport,
    colored_source,
    coupled_noise,
    low_band,
    window_coefficients,
)


@pytest.mark.parametrize("mode", PATHS)
def test_endpoints_and_velocity(mode):
    rng = torch.Generator().manual_seed(1203)
    q, eps = torch.randn(2, 2, 15, 6, generator=rng)
    length = torch.tensor([15, 9])
    valid = valid_frames(length, q.shape[1]).unsqueeze(-1)
    transport = Transport(mode, window=4, band_power=3, directions=torch.eye(6)[:, :4])
    rho = torch.tensor([[[.31, -.22], [.11, .05], [.28, .04]]] * 2)
    for time, expected in ((0, transport.source(eps, length)), (1, q)):
        actual, _ = transport.pair(q, eps, torch.full((2,), time, dtype=torch.float32),
                                   length, rho)
        torch.testing.assert_close(actual, expected * valid, atol=5e-7, rtol=0)
    time = torch.tensor([.23, .73])
    state, v = transport.pair(q, eps, time, length, rho)
    dt = .001
    near = [transport.pair(q, eps, time + d, length, rho)[0] for d in (-dt, dt)]
    torch.testing.assert_close(v, (near[1] - near[0]) / (2 * dt), atol=5e-4, rtol=5e-4)
    assert torch.count_nonzero(v[1, 9:]) == torch.count_nonzero(state[1, 9:]) == 0


def test_low_band_matches_numpy_and_ignores_padding():
    x = torch.randn(2, 17, 6, generator=torch.Generator().manual_seed(9))
    lengths = torch.tensor([17, 9])
    actual = low_band(x, lengths)
    for i, length in enumerate(lengths):
        spectrum = dct(x[i, :length].numpy(), axis=0, norm="ortho")
        spectrum[(length + 3) // 4:] = 0
        np.testing.assert_allclose(actual[i, :length].numpy(),
                                   idct(spectrum, axis=0, norm="ortho"), atol=2e-6)
        assert not actual[i, length:].any()
    torch.testing.assert_close(low_band(actual, lengths), actual, atol=2e-6, rtol=0)
    torch.testing.assert_close(colored_source(x, lengths, 4)[1, :9],
                               colored_source(x[1:2, :9], lengths[1:], 4)[0], atol=1e-6, rtol=0)


def test_coloring_matches_trace_and_variance_ratio():
    raw = torch.randn(3000, 8, 3, generator=torch.Generator().manual_seed(8))
    colored = colored_source(raw, torch.full((len(raw),), 8), 3)
    spectrum = dct(colored.numpy(), axis=1, norm="ortho")
    band_a, band_b = [np.mean(part**2) for part in (spectrum[:, :2], spectrum[:, 2:])]
    assert bmean(colored) == pytest.approx(1., abs=.04)
    assert band_a / band_b == pytest.approx(3., abs=.17)


def bmean(value):
    return float(value.square().mean())


def test_coupled_modes_keep_variance_and_change_only_intended_covariance():
    n = 16000
    raw = torch.randn(n, 8, 5, generator=torch.Generator().manual_seed(7))
    directions = torch.eye(5)[:, :4]
    t = torch.full((n, 1, 1), .5)
    rho = torch.tensor([.35, -.27]).expand(n, 1, 2)
    coupled, _ = coupled_noise(raw, t, directions, rho, 8)
    modes = (window_coefficients(coupled, 1, 8) @ directions)[:, 0]
    actual = torch.cov(modes.T)
    expected = torch.eye(4)
    expected[0, 1] = expected[1, 0] = .35
    expected[2, 3] = expected[3, 2] = -.27
    torch.testing.assert_close(actual, expected, atol=.032, rtol=0)
    torch.testing.assert_close(coupled[..., 4], raw[..., 4])


def test_phase_partial_window_and_zero_strength_are_iid():
    q = torch.randn(2, 11, 4)
    eps = torch.randn_like(q)
    t = torch.tensor([.3, .65])
    length = torch.tensor([11, 3])
    plain = Transport("iid").pair(q, eps, t, length)
    for rho in (.4, 0.):
        actual = Transport("phase_covariance", window=4, directions=torch.eye(4)).pair(
            q, eps, t, length, torch.full((2, 2, 2), rho))
        for baseline, arm in zip(plain, actual, strict=True):
            torch.testing.assert_close(arm[1], baseline[1])
            torch.testing.assert_close(arm[0, 8:], baseline[0, 8:])
            if rho == 0:
                torch.testing.assert_close(arm, baseline, atol=0, rtol=0)


def test_shuffled_control_preserves_histogram_within_activity_buckets():
    rows = [Windows(torch.zeros(5, 4), torch.zeros(5, 2, 18),
                    torch.rand(5, 2, 2, generator=torch.Generator().manual_seed(k)))
            for k in range(50)]
    r = [torch.tensor([k, -k]).float().expand(5, 2) for k in range(len(rows))]
    threshold = torch.ones(2, 2)
    a, transfer = shuffled_correlations(rows, r, threshold, 0)
    assert min(transfer) == 1
    b, _ = shuffled_correlations(rows, r, threshold, 0)
    torch.testing.assert_close(torch.cat(a), torch.cat(b))
    for side in range(2):
        rank = torch.argsort(torch.cat([z.activity for z in rows]).sum(-1)[:, side], stable=True)
        for bin_ids in rank.split(25):
            torch.testing.assert_close(torch.cat(a)[bin_ids, side].sort().values,
                                       torch.cat(r)[bin_ids, side].sort().values)


def test_collate_preserves_motion_correspondence_after_length_sorting():
    lengths = [21, 5, 33]
    ids = ["longer", "short", "longest"]
    motion = [torch.ones(n, 4) * (i + 1) for i, n in enumerate(lengths)]
    corr = [torch.ones(n // 8, 2) * (i + 1) for i, n in enumerate(lengths)]
    items = [{"text": name, "lang": "de_DGS"} for name in ids]
    batches = collate(list(PilotDataset(motion, items, corr)), microbatch=2)
    assert batches[0].motion.texts == [ids[1], ids[0]]
    assert batches[1].motion.texts == [ids[2]]
    assert not batches[0].correlation[0].any()
    assert batches[1].correlation.eq(3).all()
