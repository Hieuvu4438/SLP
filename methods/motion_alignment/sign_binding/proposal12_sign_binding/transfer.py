"""Oracle directional check on CSL dev pairs. No optimization of model weights."""

import json
import numpy as np
import torch
from torch.nn.functional import normalize
from binding import make_pairs, split, load, ci, CACHE, HERE, features, cov
from methods.motion_alignment.core.geometry import DifferentiableSMPLXFK
from slp.evaluation.metrics import dtw_path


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


def grid(x):
    return x[np.linspace(0, len(x) - 1, 48).round().astype(int)]


def ref(x):
    return descriptor(x[:, :, 0], x[:, :, 12:].reshape(len(x), 48, 2, 21, 3))


def dist(x, y):
    a, b = x - x[:, :, :, :1], y - y[:, :, :, :1]
    # Mean of independent accumulated DTW on two wrist-centred 21-point hands.
    cost = torch.cdist(
        a.permute(0, 2, 3, 1, 4),
        b.permute(0, 2, 3, 1, 4),
        compute_mode="donot_use_mm_for_euclid_dist",
    ).mean(2)
    out = []
    for c in cost.flatten(0, 1):
        i, j = dtw_path(c.detach().cpu().numpy())
        out.append(c[i, j].sum())
    return torch.stack(out).view(-1, 2).mean(1)


def main():
    sp = split("csl")
    pairs = make_pairs(split("csl", "train"), sp)
    fk = DifferentiableSMPLXFK().cuda().eval()
    labels = [sp.inputs[i]["text"] for i, j in pairs]
    gt = load("csl", "GT")
    with np.load(CACHE / "csl.npz") as z:
        pred = [grid(z[row["name"]]) for row in sp.inputs]
    result = []
    for ix in range(0, len(pairs), 12):
        p = pairs[ix : ix + 12]
        # The gradient sees replica i. Score on replica j only.
        x = torch.tensor(np.stack([pred[i] for i, j in p]), device="cuda").requires_grad_()
        first, second = [
            torch.tensor(np.stack([grid(gt[i]) for i in ids]), device="cuda") for ids in zip(*p)
        ]
        torso, left, r = fk.forward_sparse(x)
        hands = torch.stack([left, r], 2)
        v = descriptor(torso[:, :, 12], hands)
        a, b = ref(first), ref(second)
        terms = kernels(v, v) - 2 * kernels(v, a)
        null = (a[0], a[1].roll(16, dims=1))
        shuffled = kernels(v, v) - 2 * kernels(v, null)
        donor = first[:, :, 12:].reshape_as(hands)
        check = second[:, :, 12:].reshape_as(hands)
        if ix == 0:
            expected = cov(features(grid(gt[p[0][0]])), features(grid(gt[p[0][1]])))[0]
            assert abs(kernels(a, b)[0, 2].item() * 1000 - expected) < 2e-4
        targets = [dist(hands, donor), *terms.unbind(1), shuffled[:, 2]]
        candidates = [x.detach()]
        for t in targets:
            grad = torch.autograd.grad(t.sum(), x, retain_graph=True)[0]
            grad[:, :, :30] = 0
            grad[:, :, 120:] = 0
            grad = grad / grad[:, :, 30:120].square().mean((1, 2), keepdim=True).sqrt().clamp_min(
                1e-10
            )
            candidates.append(x.detach() - 0.06 * grad)
        scores = []
        for c in candidates:
            _, ll, rr = fk.forward_sparse(c)
            hh = torch.stack([ll, rr], 2)
            z = descriptor(torso.detach()[:, :, 12], hh)
            scores.append(
                torch.stack(
                    [
                        dist(hh, check),
                        kernels(z, b)[:, 2] * 1000,
                        (hh[:, :, :, ::4] - hh[:, :, :, :1])
                        .diff(dim=1)
                        .norm(dim=-1)
                        .mean((1, 2, 3))
                        * 100,
                    ],
                    1,
                )
            )
        result.append(torch.stack(scores, 1).cpu().numpy())
    table = np.concatenate(result)
    assert np.isfinite(table).all()
    np.save(CACHE / "transfer.npy", table)
    names = [
        "base",
        "donor_hand_DTW",
        "marginal_MMD",
        "joint_MMD",
        "covariance",
        "covariance_shift",
    ]
    stats = {
        a: dict(
            mean=table[:, i].mean(0).tolist(),
            vs_base=ci(table[:, i] - table[:, 0], labels),
            vs_joint=ci(table[:, i] - table[:, 3], labels),
        )
        for i, a in enumerate(names)
    }
    (HERE / "transfer.json").write_text(json.dumps(stats, indent=2))
    print({k: v["mean"] for k, v in stats.items()})


if __name__ == "__main__":
    main()
