import math

import numpy as np
import pytest
import torch

from methods.articulator_spectral_flow.flow import integrate
from methods.articulator_spectral_flow.representation import EXPRESSION, WIDTH, PoseCodec
from methods.articulator_spectral_flow.rotation_path import RotationPath
from slp.geometry import aa_to_matrix, matrix_to_aa


def new_codec():
    codec = PoseCodec(np.zeros(133), np.ones(133), torch.zeros(41, 3))
    codec.center.copy_(torch.linspace(-.4, .5, WIDTH))
    codec.scale.copy_(torch.linspace(.2, .9, WIDTH))
    return codec


@pytest.mark.parametrize("mode", ["projected_chord", "geodesic"])
def test_projected_prior_and_endpoints_preserve_rotations_and_expressions(mode):
    codec = new_codec()
    path = RotationPath(codec, mode)
    rng = torch.Generator().manual_seed(41)
    x, y = [torch.randn(2, 3, WIDTH, generator=rng) for _ in range(2)]
    torch.testing.assert_close(path.advance(x, y, 0.), path.project(x), atol=5e-6, rtol=5e-6)
    torch.testing.assert_close(path.advance(x, y, 1.), path.project(y), atol=5e-6, rtol=5e-6)
    fraction = torch.tensor([.2, .75])[:, None, None]
    state = path.advance(x, y, fraction)
    torch.testing.assert_close(state[..., EXPRESSION],
                               x[..., EXPRESSION].lerp(y[..., EXPRESSION], fraction))
    torch.testing.assert_close(state, path.project(state), atol=5e-6, rtol=5e-6)


def test_geodesic_uses_shortest_arc_at_joint_level():
    codec = new_codec()
    vector = torch.zeros(1, 1, 41, 3)
    expression = torch.zeros(1, 1, 10)
    base = codec.pack_rotations(aa_to_matrix(vector), expression)
    vector[..., 2] = math.pi + .2
    end = codec.pack_rotations(aa_to_matrix(vector), expression)
    path = RotationPath(codec, "geodesic")
    expected = (.2 - math.pi) / 4
    point = path.advance(base, end, .25)
    torch.testing.assert_close(matrix_to_aa(codec.rotations(point))[..., 2],
                               torch.full_like(vector[..., 2], expected))


@pytest.mark.parametrize("mode", ["projected_chord", "geodesic"])
def test_replanned_sampler_keeps_valid_states_and_mask(mode):
    codec = new_codec()
    path = RotationPath(codec, mode)
    rng = torch.Generator().manual_seed(32)
    noise, goal = [torch.randn(2, 4, WIDTH, generator=rng) for _ in range(2)]
    mask = torch.tensor([[True, True, False, False], [True, True, True, True]])
    times = []

    def oracle(x, time, *args):
        times.append(time[0].item())
        torch.testing.assert_close(x[mask], path.project(x)[mask], atol=5e-6, rtol=5e-6)
        assert not x[~mask].any()
        return goal

    sampled = integrate(oracle, noise, None, None, None, None, mask, None,
                        steps=5, solver="euler", prediction="target", guidance=1,
                        rotation_path=path)
    assert len(times) == 5 and times[-1] < 1
    torch.testing.assert_close(sampled, path.project(goal).masked_fill(~mask[..., None], 0),
                               atol=5e-6, rtol=5e-6)
