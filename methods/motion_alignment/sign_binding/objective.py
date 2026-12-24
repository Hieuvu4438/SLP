import torch
from torch.nn.functional import normalize


def descriptor(neck, h):
    # [batch,time,side,joint,xyz]
    w = h[:, :, :, 0] - neck[:, :, None]
    n = normalize(
        torch.linalg.cross(h[:, :, :, 5] - h[:, :, :, 0], h[:, :, :, 17] - h[:, :, :, 0]), dim=-1
    )
    t = h[:, :, :, ::4]
    i, j = torch.triu_indices(6, 6, 1, device=t.device)
    shape = (t[:, :, :, i] - t[:, :, :, j]).norm(dim=-1)
    a = torch.cat([w / 0.14, n / 0.85], -1).flatten(2) / 2**0.5
    b = shape.flatten(2) / (0.025 * 30**0.5)
    return a, b


def kernels(x, y):
    k, left = [
        torch.exp(-0.5 * torch.cdist(a, b, compute_mode="donot_use_mm_for_euclid_dist").square())
        for a, b in zip(x, y)
    ]

    def c(z):
        return z - z.mean(1, keepdim=True) - z.mean(2, keepdim=True) + z.mean((1, 2), keepdim=True)

    return torch.stack([q.mean((1, 2)) for q in [k + left, k * left, c(k) * c(left)]], 1)


def uniform_grid(mask: torch.Tensor, n=48):
    """[batch,time] validity -> [batch,n] uniform indices, plus per-example gate."""
    counts = mask.sum(1)
    ids = torch.arange(mask.shape[1], device=mask.device).expand_as(mask)
    ids = ids.masked_fill(~mask, mask.shape[1]).sort(1).values
    take = (
        ((counts - 1).clamp_min(0)[:, None] * torch.linspace(0, 1, n, device=mask.device))
        .round()
        .long()
    )
    return ids.gather(1, take).clamp_max(mask.shape[1] - 1), counts >= 16


def view(fk, x, mask):
    idx, valid = uniform_grid(mask.bool())
    sample = x.gather(1, idx.unsqueeze(-1).expand(-1, -1, 133))
    j, left, r = fk.forward_sparse(sample.float())
    return descriptor(j[:, :, 12], torch.stack((left, r), 2)), valid


def inject(fk, y, valid, primary_per_clip, donor, observed, weight=0.5, shift=False):
    """Return a scalar surrogate and log data. Use instead of primary.mean() only.
    y is the normalized generated pose [B,T,133], directly upstream of primary_per_clip.
    Inputs must be finite, including padding. observed is the donor's reliable time mask.
    """
    if primary_per_clip.shape != (len(y),) or not 0 <= weight <= 1:
        raise ValueError("expected one cost per clip and weight in [0,1]")
    with torch.autocast(device_type=y.device.type, enabled=False):
        x, ok = view(fk, y, valid)
        with torch.no_grad():
            z, ok2 = view(fk, donor, observed)
        if shift:
            z = (z[0], z[1].roll(16, 1))
        affinity = kernels(x, z)[:, 2]
        d = torch.autograd.grad(primary_per_clip.sum(), y, retain_graph=True)[0].float()
        b = torch.autograd.grad(-affinity.sum(), y)[0].float()
        mask = valid[:, :, None].float()
        d = d[:, :, 30:120] * mask
        b = b[:, :, 30:120] * mask

        def dot(a, c):
            return (a * c).sum((1, 2), keepdim=True)

        def norm(a):
            return dot(a, a).sqrt()

        t = b - d * (dot(b, d) / dot(d, d).clamp_min(1e-20))
        use = (ok & ok2)[:, None, None] & (norm(d) > 1e-8) & (norm(t) > 1e-8)
        u = torch.where(use, weight * norm(d) * t / norm(t).clamp_min(1e-8), 0.0)
        change = y[:, :, 30:120].float() * u.detach()
        surrogate = primary_per_clip.mean() + (change - change.detach()).sum() / len(y)
        stats = dict(
            affinity=affinity.detach(),
            active=use.flatten(),
            cosine=(dot(u, d) / (norm(u) * norm(d)).clamp_min(1e-20)).flatten(),
            ratio=(norm(u) / norm(d).clamp_min(1e-12)).flatten(),
        )
        return surrogate, stats
