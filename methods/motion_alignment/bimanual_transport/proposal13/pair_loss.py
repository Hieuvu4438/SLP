"""Training prototype. Input [B,T,2,3] wrists relative to neck in metres, prefix masks."""

import torch
import torch.nn.functional as F


def signature(w, valid, lag=1):
    """Global + four overlapping windows. Return [B,5,3] and reliability mask."""
    if (
        w.ndim != 4
        or w.shape[2:] != (2, 3)
        or valid.shape != w.shape[:2]
        or valid.dtype != torch.bool
    ):
        raise ValueError("expected wrists [B,T,2,3] and bool valid [B,T]")
    if lag < 1 or w.size(1) <= lag or (valid[:, 1:] & ~valid[:, :-1]).any():
        raise ValueError("invalid lag or non-prefix mask")
    w = w.masked_fill(~valid[:, :, None, None], 0.0)
    x = w[:, lag:] - w[:, :-lag]
    m = valid[:, lag:]
    t = (torch.arange(x.size(1), device=x.device, dtype=x.dtype) + 0.5) / m.sum(
        1, keepdim=True
    ).clamp_min(1)
    bins = (torch.arange(4, device=x.device, dtype=x.dtype) + 0.5) / 4.0
    windows = (1 - (t[:, :, None] - bins).abs() / 0.25).relu()
    weight = torch.cat([torch.ones_like(t[:, :, None]), windows], 2) * m[:, :, None]
    total = weight.sum(1)
    gram = torch.einsum("btw,bthc,btic->bwhi", weight, x, x) / total[:, :, None, None].clamp_min(1)
    a, b, d = gram[..., 0, 0], gram[..., 1, 1], gram[..., 0, 1]
    e = a + b
    v = torch.stack([torch.log1p(e / 0.001), (a - b) / (e + 0.00002), 2 * d / (e + 0.00002)], -1)
    return v, total >= 3


def loss(p1, p2, mask, truth, refmask):
    """p1 and p2 are independent seed rollouts for the same captions in identical order.
    Adjacent rows are different captions matched for language and length, sharing noise per pair.
    """
    if p1.shape != p2.shape or len(p1) % 2 or len(truth) != len(p1):
        raise ValueError("expected pairs of prompts and two aligned draws")

    def masked(x, m):
        return (x * m).sum() / m.sum().clamp_min(1)

    point = contrast = p1.new_zeros(())
    for lag in [1, 3]:
        a, v = signature(p1, mask, lag)
        b, _ = signature(p2, mask, lag)
        y, h = signature(truth.detach(), refmask, lag)
        ok = v & h

        # bounded positive definite kernel on the measured descriptor
        def kernel(x, z):
            return torch.exp(-0.5 * (x - z).square().sum(-1))

        point = point + masked(1 + kernel(a, b) - kernel(a, y) - kernel(b, y), ok)

        def delta(z):
            return z[::2, :, 1:] - z[1::2, :, 1:]

        diff = F.smooth_l1_loss(delta((a + b) * 0.5), delta(y), beta=0.2, reduction="none")
        contrast = contrast + masked(diff.mean(-1), ok[::2] & ok[1::2])
    return point * 0.5, contrast * 0.5


if __name__ == "__main__":
    import json
    from prepare import load, HERE
    from torch.nn.utils.rnn import pad_sequence

    torch.manual_seed(13)

    def pack(xs):
        a = pad_sequence(
            [torch.tensor(x[:, 5:7] - x[:, :1], dtype=torch.float64) for x in xs], batch_first=True
        )
        return a, torch.arange(a.shape[1])[None] < torch.tensor(list(map(len, xs)))[:, None]

    p, m = pack(load("how2sign", "pred")[:8])
    g, n = pack(load("how2sign", "gt")[:8])
    p.requires_grad_()
    q = (p.detach() + 0.001 * torch.randn_like(p)).requires_grad_()
    a, b = loss(p, q, m, g, n)
    (a + 0.2 * b).backward()
    for x in (p, q):
        assert (
            torch.isfinite(x.grad).all() and x.grad[~m].abs().max() == 0 and x.grad.abs().sum() > 0
        )
    v, ok = signature(p, m)
    swapped, _ = signature(p.flip(2), m)
    assert torch.allclose(swapped, v * torch.tensor([1, -1, 1]))
    reversed_axis, _ = signature(p * torch.tensor([1, -1])[None, None, :, None], m)
    assert torch.allclose(reversed_axis, v * torch.tensor([1, 1, -1]))
    assert torch.allclose(signature(p.detach().masked_fill(~m[:, :, None, None], 1000), m)[0], v)
    assert all(float(x) == 0 for x in loss(g, g, n, g, n))
    stats = {
        "swap_channel_err": float((v[:, :, 1] + swapped[:, :, 1]).detach().abs().max()),
        "point": a.item(),
        "pair": b.item(),
        "grad_norm": p.grad.norm().item(),
    }
    (HERE / "smoke.json").write_text(json.dumps(stats, indent=2))
    print(stats)
