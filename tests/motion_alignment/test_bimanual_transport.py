import torch
import numpy as np
from methods.motion_alignment.bimanual_transport.pairs import sample, paired_noise
from methods.motion_alignment.bimanual_transport.proposal13.pair_loss import signature, loss


def test_roles():
    m = torch.arange(40)[None] < torch.tensor([25, 25, 40, 40])[:, None]
    x = torch.randn(4, 40, 2, 3, requires_grad=True) * 0.03
    v, _ = signature(x, m)
    assert torch.allclose(signature(x.flip(2), m)[0], v * torch.tensor([1, -1, 1]))
    assert torch.allclose(signature(x.masked_fill(~m[:, :, None, None], 1000), m)[0], v)
    assert all(float(i.detach()) == 0 for i in loss(x, x, m, x, m))
    a, b = loss(x, x * 0.8, m, x.detach().flip(2), m)
    g = torch.autograd.grad(a + b, x)[0]
    assert torch.isfinite(g).all() and not g[~m].any() and g.abs().max() > 0


def test_draws():
    mask = torch.ones(2, 10, dtype=torch.bool)
    a, b, c, d = paired_noise(mask, 1.15)
    assert torch.equal(a, b) and torch.equal(c, d) and not torch.equal(a, c)
    mask[0, 7:] = False
    assert not paired_noise(mask, 1.15)[::2, 7:].any()


def test_sampler():
    text = ["a", "a", "b", "c"]
    it = sample([10, 10, 10, 12], text, np.random.default_rng(0))
    for i, j in [next(it) for _ in range(30)]:
        assert text[i] != text[j] and (i == 3 or j != 3)
