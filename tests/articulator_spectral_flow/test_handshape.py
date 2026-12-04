import torch

from methods.articulator_spectral_flow.handshape import handshape_loss, normalized_distances
from slp.geometry import aa_to_matrix


def test_handshape_is_similarity_invariant_and_has_finite_local_gradient():
    points = torch.randn(2, 4, 2, 21, 3, generator=torch.Generator().manual_seed(30))
    ref = points.clone()
    rotation = aa_to_matrix(torch.tensor([.4, -.7, .2]))
    transformed = 2.5 * (points @ rotation) + 20
    torch.testing.assert_close(normalized_distances(transformed), normalized_distances(ref),
                               rtol=2e-5, atol=2e-6)

    points[1, :, 0, 4] += torch.tensor([.3, .5, -.3])
    points.requires_grad_()
    value = handshape_loss(points, ref, torch.tensor([1., .5]))
    assert value > 0 and torch.isfinite(value)
    value.backward()
    assert torch.isfinite(points.grad).all()
    assert torch.count_nonzero(points.grad[0]) == 0
    assert torch.count_nonzero(points.grad[1, :, 0]) > 0
    torch.testing.assert_close(handshape_loss(points, ref, torch.ones(2)), 2 * value)


def test_handshape_handles_an_exactly_degenerate_pose():
    ref = torch.randn(2, 4, 2, 21, 3)
    predicted = torch.zeros_like(ref, requires_grad=True)
    loss = handshape_loss(predicted, ref, torch.ones(2))
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(predicted.grad).all()
