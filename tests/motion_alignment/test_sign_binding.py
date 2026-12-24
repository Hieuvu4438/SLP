import torch
from methods.motion_alignment.sign_binding.train import donors
from methods.motion_alignment.sign_binding.objective import inject, kernels


class Synthetic:
    def forward_sparse(self, x):
        root = x[..., :3].unsqueeze(-2).expand(-1, -1, 13, -1)
        pts = x[..., :126].reshape(*x.shape[:2], 42, 3) * 0.05
        return root, pts[:, :, :21], pts[:, :, 21:]


def test_pairs():
    cache = dict(
        name=["1_P1_T1", "1_P1_T2", "1_P2_T1", "2_P3_T1"], texts=["abc", " ABC", "abc", "def"]
    )
    assert donors(cache, "csl") == [[2], [2], [0, 1], []]


def test_inject():
    torch.manual_seed(2)
    x = torch.randn(3, 30, 133, requires_grad=True)
    donor = torch.randn_like(x)
    valid = torch.arange(30)[None] < torch.tensor([25, 17, 19])[:, None]
    obs = valid.clone()
    obs[2] = False
    p = (x.square() * valid[:, :, None]).sum((1, 2))
    ref = torch.autograd.grad(p.mean(), x, retain_graph=True)[0]
    for coeff in (0, 0.5):
        loss, stats = inject(Synthetic(), x, valid, p.mean().expand(3), donor, obs, coeff)
        grad = torch.autograd.grad(loss, x, retain_graph=True)[0]
        assert torch.allclose(grad[:, :, :30], ref[:, :, :30])
        assert torch.allclose(grad[:, :, 120:], ref[:, :, 120:])
        assert torch.equal(grad[2], ref[2])
        assert not grad[~valid].any()
        assert stats["cosine"].abs().max() < 1e-5
        assert torch.allclose(stats["ratio"], torch.tensor([coeff, coeff, 0.0]))
        if not coeff:
            assert torch.equal(grad, ref)


def test_kernel():
    x = (torch.randn(2, 48, 3), torch.randn(2, 48, 4))
    assert torch.allclose(kernels(x, x), kernels(x, tuple(a.flip(1) for a in x)))
    assert kernels(x, (x[0], torch.ones_like(x[1])))[:, 2].abs().max() < 1e-7
