import math

import pytest
import torch

from configs.experiments.articulator_spectral_flow.retrieval_warmstart import donor_controls, shifted_donors
from methods.articulator_spectral_flow.flow import integrate


def test_warmstart_changes_only_the_requested_dct_band():
    lens = torch.tensor([48])
    fps = torch.tensor([24.])
    index = torch.arange(48, dtype=torch.float64)
    low = torch.cos(math.pi * 4 * (index + .5) / 48).float()[None, :, None]
    high = torch.cos(math.pi * 20 * (index + .5) / 48).float()[None, :, None]
    noise = torch.ones_like(low) * 3

    class Codec:
        def encode(self, x):
            return x

    starts = donor_controls(Codec(), noise, low + high, -low + high, lens, fps, 3., .25)
    torch.testing.assert_close(starts["no_donor"], 2.25 * torch.ones_like(low))
    torch.testing.assert_close(starts["nearest_low"] - starts["no_donor"], .25 * low, atol=3e-6, rtol=1e-5)
    torch.testing.assert_close(starts["mismatched_low"] - starts["no_donor"], -.25 * low, atol=3e-6, rtol=1e-5)
    torch.testing.assert_close(starts["nearest_full"] - starts["no_donor"], .25 * (low + high))


def test_train_donor_ownership_permutation_has_no_fixed_points():
    sizes = {"a": 40, "b": 70, "c": 50}
    shifted = shifted_donors(list(sizes), sizes)
    assert shifted == {"a": "c", "c": "b", "b": "a"}


def test_shortened_interval_has_same_nfe_and_hits_fixed_endpoint():
    mask = torch.tensor([[True, True, False]])
    start = torch.zeros(1, 3, 4)
    times = []

    def oracle(x, t, *args):
        times.append(t[0].item())
        return torch.ones_like(x)

    out = integrate(oracle, start, None, None, None, None, mask, None,
                    steps=3, solver="euler", prediction="target", guidance=1., initial_time=.4)
    torch.testing.assert_close(out[mask], torch.ones_like(out[mask]))
    assert not out[~mask].any()
    assert times == pytest.approx([.4, .6, .8])


def test_proximal_donor_gain_does_not_inject_wrist_or_finger_columns():
    from configs.experiments.articulator_spectral_flow.retrieval_warmstart import PROXIMAL_CHANNELS

    class Codec:
        def encode(self, x):
            return x

    x = torch.ones(1, 48, 256)
    starts = donor_controls(Codec(), torch.zeros_like(x), x, -x, torch.tensor([48]),
                            torch.tensor([24.]), 3., .2, donor_gain=.5, channels="proximal")
    expected = torch.zeros_like(x)
    expected[..., list(PROXIMAL_CHANNELS)] = .1
    torch.testing.assert_close(starts["nearest_low"], expected)
    torch.testing.assert_close(starts["nearest_full"], expected)
    torch.testing.assert_close(starts["mismatched_low"], -expected)
    assert not starts["no_donor"].any()


@pytest.mark.parametrize("power", [.6, 1.8])
def test_warped_interval_preserves_endpoint_and_denoiser_calls(power):
    state = torch.zeros(1, 3, 2)
    mask = torch.ones(1, 3, dtype=torch.bool)
    times = []

    def oracle(x, t, *args):
        times.append(t.item())
        return torch.ones_like(x)

    result = integrate(oracle, state, None, None, None, None, mask, None,
                       steps=3, solver="euler", prediction="target", guidance=1.,
                       initial_time=.2, time_grid_power=power)
    torch.testing.assert_close(result, torch.ones_like(result))
    assert times == pytest.approx([.2 + .8 * (k / 3)**power for k in range(3)])
