import torch

from configs.experiments.morae_slp.pilot_v3_articulatory_metric import ReadoutUpdate
from methods.morae_slp.decoder_subspace import distance_signature, limit_rms, readout_basis


def test_selectivity_with_known_rotated_generalized_eigenbasis():
    rng = torch.Generator().manual_seed(346)
    q = torch.linalg.qr(torch.randn(4, 4, generator=rng, dtype=torch.float64)).Q
    h = (q * torch.tensor([8., 3., 1., 1.])) @ q.T
    b = (q * torch.tensor([50., 1., 3., 5.])) @ q.T
    basis = readout_basis(h, b, rank=1)
    torch.testing.assert_close(basis.T @ basis, torch.eye(1, dtype=q.dtype))
    torch.testing.assert_close(basis @ basis.T, q[:, 1:2] @ q[:, 1:2].T)


def test_update_starts_at_original_and_can_only_move_in_supplied_basis():
    q = torch.eye(5)[:, 2:4]
    base = torch.nn.Linear(7, 5)
    layer = ReadoutUpdate(base, q)
    x = torch.randn(3, 7)
    torch.testing.assert_close(layer(x), base(x))
    torch.nn.init.ones_(layer.update.weight)
    d = layer(x) - base(x)
    torch.testing.assert_close(d[:, [0, 1, 4]], torch.zeros_like(d[:, [0, 1, 4]]))


def test_latent_budget_counts_only_valid_frames():
    data = torch.tensor([[[1., 1.], [0., 0.], [900., 900.]]])
    mask = torch.tensor([[True, True, False]])
    result = limit_rms(data, mask, .1)
    torch.testing.assert_close(result.square().sum().sqrt() / 2, torch.tensor(.1))
    assert not result[:, 2].any()


def test_distance_signature_ignores_rigid_motion_and_scale():
    points = torch.randn((3, 2, 6, 3), generator=torch.Generator().manual_seed(255))
    rot = torch.tensor([[0., 1., 0.], [0., 0., 1.], [1., 0., 0.]])
    echo = 2.5 * (points @ rot) + torch.tensor([1., -2., -.5])
    torch.testing.assert_close(distance_signature(echo), distance_signature(points))
    echo[..., 2, 1] += .5
    assert not torch.allclose(distance_signature(echo), distance_signature(points))
