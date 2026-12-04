import numpy as np
import torch

from configs.experiments.morae_slp.pilot_articulated_source_flow import (
    hand_chart,
    learn_shrinkage,
    path_velocity,
    shrunk_source,
    temporal_noise,
    write_chart,
)
from configs.experiments.morae_slp.probe_articulated_offsets import offset_patch
from configs.experiments.morae_slp.probe_proximal_plan_alignment import GRID, segments
from slp import geometry as G


def test_articulated_path_is_shortest_and_velocity_is_tangent():
    rng = torch.Generator().manual_seed(814)
    q = G.aa_to_quat(torch.randn((2, 4, 32, 3), generator=rng, dtype=torch.float64) * .4)
    y = -G.aa_to_quat(torch.randn((2, 4, 32, 3), generator=rng, dtype=torch.float64) * .2)
    t = torch.tensor([.24, .85], dtype=torch.float64)
    z, v = path_velocity(q, y, t)
    margin = 1e-5
    a = path_velocity(q, y, t + margin)[0]
    b = path_velocity(q, y, t - margin)[0]
    torch.testing.assert_close(v, (a - b) / (2 * margin), atol=1e-8, rtol=1e-7)
    torch.testing.assert_close(G.inner(z, v), torch.zeros_like(z[..., :1]), atol=1e-10, rtol=0.)
    final, _ = path_velocity(q, y, torch.ones_like(t))
    torch.testing.assert_close(final, G.align_sign(y, q), atol=1e-8, rtol=0.)


def test_wrist_chart_preserves_world_orientation_when_receiver_arm_changes():
    rng = torch.Generator().manual_seed(887)
    receiver = torch.randn((2, 6, 133), generator=rng) * .15
    donor = torch.randn((2, 6, 133), generator=rng) * .15
    mean, scale = torch.zeros(133), torch.ones(133)
    offset = torch.zeros(133)
    offset[30:120] = .11
    stats = (mean, scale, offset)
    wanted = hand_chart(donor, stats)
    output = write_chart(receiver, wanted, stats)
    actual = hand_chart(output, stats)
    torch.testing.assert_close(actual, wanted, atol=2e-6, rtol=1e-6)
    torch.testing.assert_close(output[..., :24], receiver[..., :24], atol=0., rtol=0.)
    torch.testing.assert_close(output[..., 120:], receiver[..., 120:], atol=0., rtol=0.)


def test_shrinkage_preserves_stationary_and_temporal_weights_in_a_shared_chart():
    angle = torch.zeros((8, 6, 32, 3))
    angle[..., 0] = torch.linspace(.1, .6, 6)[None, :, None]
    constant = angle.mean(dim=1, keepdim=True)
    desired = .8 * constant + .25 * (angle - constant)
    reference, cue, target = (G.aa_to_quat(x) for x in (torch.zeros_like(angle), angle, desired))
    distance = torch.arange(8).float()
    schedule = learn_shrinkage(reference, cue, target, distance)
    actual = shrunk_source(reference, cue, distance, schedule)
    torch.testing.assert_close(actual, target, atol=1e-6, rtol=1e-6)


def test_temporal_covariance_keeps_marginal_variance():
    angles = torch.randn((4, 7, 32, 3), generator=torch.Generator().manual_seed(805)) * .1
    expected, cholesky = temporal_noise(G.aa_to_quat(angles), G.aa_to_quat(angles * 0.))
    matrix = cholesky @ cholesky.transpose(-1, -2)
    diag = matrix.diagonal(dim1=-2, dim2=-1)
    lag_one = matrix.diagonal(offset=1, dim1=-2, dim2=-1)
    torch.testing.assert_close(diag, torch.ones_like(diag))
    torch.testing.assert_close(lag_one, expected[:, None].expand_as(lag_one))


def test_static_left_rotation_preserves_intrinsic_motion_inside_plateau():
    rng = torch.Generator().manual_seed(971)
    base, same, wrong = [torch.randn((12, 133), generator=rng) * .18 for _ in range(3)]
    stats = (torch.zeros(133), torch.ones(133), torch.zeros(133))
    poses, change = offset_patch(base, same, wrong, stats, .7)
    assert (poses[1, :, 24:120] - base[:, 24:120]).norm() > .01
    torch.testing.assert_close(change[[1, 3]], torch.zeros(2), atol=3e-7, rtol=0.)
    assert change[0] > 1e-3


def test_proximal_alignment_moves_boundary_without_reordering():
    frame = np.array([[0.], [0.], [2.], [2.], [2.], [2.]])
    templates = [np.zeros((GRID, 1)), np.full((GRID, 1), 2.)]
    np.testing.assert_allclose(segments(frame, templates, [3., 3.]), [0., 2 / 6, 1.])
