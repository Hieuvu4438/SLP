import torch

from methods.morae_slp.hand_consensus import common_direction


def test_shared_direction_has_nonnegative_gain_for_both_reference_vectors():
    torch.manual_seed(4)
    a, b = torch.randn(2, 100, 3, dtype=torch.float64)
    step = common_direction(a, b)
    for ref in (a, b):
        gain = ref.square().sum(-1) - (ref - step).square().sum(-1)
        assert (gain >= -1e-12).all()


def test_opposed_references_make_the_shared_step_zero():
    vec = torch.tensor([[1., 0., 0.], [0., 3., 0.]])
    torch.testing.assert_close(common_direction(vec, -vec * .5), torch.zeros_like(vec))
    torch.testing.assert_close(common_direction(vec, vec), vec)
