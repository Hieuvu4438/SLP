"""Prototype only. Differentiable local update in standardized pose space, no weight updates."""

from __future__ import annotations
import torch
from transfer import descriptor, kernels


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


def inject(fk, y, valid, primary_per_clip, donor, observed, weight=0.5):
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


if __name__ == "__main__":
    from methods.motion_alignment.core.geometry import DifferentiableSMPLXFK
    from generate_val import split, CACHE
    from binding import make_pairs
    from torch.nn.utils.rnn import pad_sequence
    import numpy as np
    from pathlib import Path
    import json

    sp = split("csl")
    pairs = make_pairs(split("csl", "train"), sp)[:4]
    fk = DifferentiableSMPLXFK().cuda().eval()

    def pack(seq):
        x = pad_sequence([torch.as_tensor(v) for v in seq], batch_first=True).cuda()
        return x, torch.arange(x.shape[1], device=x.device)[None] < torch.tensor(
            list(map(len, seq)), device=x.device
        )[:, None]

    with np.load(CACHE / "csl.npz") as z:
        pred, mask = pack([z[sp.inputs[i]["name"]] for i, j in pairs])
    donor, obs = pack([sp.targets[j] for i, j in pairs])
    obs[-1] = False
    pred.requires_grad_()
    # Artificial scalar solely checks gradient mechanics.
    primary = (pred.square() * mask[:, :, None]).sum((1, 2)) / mask.sum(1)
    loss, stats = inject(fk, pred, mask, primary, donor, obs)
    loss.backward()
    assert torch.isfinite(pred.grad).all() and (pred.grad[~mask] == 0).all()
    assert stats["cosine"].abs().max() < 1e-5
    assert torch.allclose(stats["ratio"], pred.new_tensor([0.5, 0.5, 0.5, 0.0]), atol=1e-5)
    assert torch.equal(loss, primary.mean())
    Path(__file__).with_name("smoke.json").write_text(
        json.dumps({k: v.tolist() for k, v in stats.items()}, indent=2)
    )
