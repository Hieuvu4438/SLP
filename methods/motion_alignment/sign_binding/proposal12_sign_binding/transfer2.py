"""Oracle directional check on CSL and How2Sign dev pairs. No optimization of model weights."""

import json
import numpy as np
import torch
from binding import make_pairs, split, load, ci, CACHE, HERE, features, cov
from methods.motion_alignment.core.geometry import DifferentiableSMPLXFK


from transfer import grid, ref, descriptor, kernels, dist


def bend(h):
    # Four non-thumb digits on both sides, angle between metacarpal-proximal
    # segment MCP->PIP and middle segment PIP->DIP. No use of tip distances.
    m = h[:, :, :, 5::4]
    p = h[:, :, :, 6::4]
    d = h[:, :, :, 7::4]
    unit = torch.nn.functional.normalize
    return (unit(p - m, dim=-1) * unit(d - p, dim=-1)).sum(-1).clamp(-1, 1).acos().rad2deg()


def main(ds):
    sp = split(ds)
    if ds == "csl":
        pairs = make_pairs(split("csl", "train"), sp)
    else:
        from binding import held_out_recordings, yaml, Path

        _, rows, _, pairs = held_out_recordings(
            yaml.safe_load(Path("configs/data/how2sign_smplx_soke.yaml").read_text())
        )
    fk = DifferentiableSMPLXFK().cuda().eval()
    labels = [sp.inputs[i]["text"] for i, j in pairs]
    if ds != "csl":
        labels = [rows[i]["VIDEO_ID"] for i, j in pairs]
    gt = load(ds, "GT")
    with np.load(CACHE / f"{ds}.npz") as z:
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
        donor = first[:, :, 12:].reshape_as(hands)
        check = second[:, :, 12:].reshape_as(hands)
        if ix == 0:
            expected = cov(features(grid(gt[p[0][0]])), features(grid(gt[p[0][1]])))[0]
            assert abs(kernels(a, b)[0, 2].item() * 1000 - expected) < 2e-4
        aligned = -kernels(v, a)[:, 2]
        contrast = aligned + kernels(v, null)[:, 2]
        targets = [dist(hands, donor), terms[:, 1], aligned, contrast, -kernels(v, null)[:, 2]]
        grads = []
        candidates = [x.detach()]
        for t in targets:
            grad = torch.autograd.grad(t.sum(), x, retain_graph=True)[0]
            grad[:, :, :30] = 0
            grad[:, :, 120:] = 0
            grad = grad / grad[:, :, 30:120].square().mean((1, 2), keepdim=True).sqrt().clamp_min(
                1e-10
            )
            grads.append(grad)

        def unit(g):
            return g / g[:, :, 30:120].square().mean((1, 2), keepdim=True).sqrt().clamp_min(1e-10)

        def tangent(g):
            d = grads[0]
            return (
                g
                - (g * d).sum((1, 2), keepdim=True)
                / d.square().sum((1, 2), keepdim=True).clamp_min(1e-10)
                * d
            )

        for g in grads[1:]:
            candidates.append(x.detach() - 0.06 * unit(grads[0] + 0.5 * unit(tangent(g))))
        for g in grads:
            candidates.append(x.detach() - 0.06 * g)
        scores = []
        for c in candidates:
            _, ll, rr = fk.forward_sparse(c)
            hh = torch.stack([ll, rr], 2)
            z = descriptor(torso.detach()[:, :, 12], hh)
            # Match using wrists and palm normals of the initial prediction, within 6 bins.
            times = torch.arange(48, device=x.device)
            cost = torch.cdist(b[0], v[0].detach()).masked_fill(
                (times[:, None] - times[None]).abs() > 6, torch.inf
            )
            best = cost.argmin(-1)
            bend_now = bend(hh)
            bend_ref = bend(check)
            paired = bend_now.gather(1, best[:, :, None, None].expand_as(bend_now))
            scores.append(
                torch.stack(
                    [
                        (paired - bend_ref).abs().mean((1, 2, 3)),
                        bend_now.std(dim=1).mean((1, 2)),
                        (bend_now - bend_ref).abs().mean((1, 2, 3)),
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
    np.save(CACHE / f"v2_{ds}.npy", table)
    names = [
        "base",
        "d_joint",
        "d_align",
        "d_contrast",
        "d_null",
        "dtw",
        "joint",
        "align",
        "contrast",
        "null",
    ]
    stats = {
        a: dict(
            mean=table[:, i].mean(0).tolist(),
            vs_base=ci(table[:, i] - table[:, 0], labels),
            vs_dtw=ci(table[:, i] - table[:, 5], labels),
            vs_null=ci(table[:, i] - table[:, 4], labels),
        )
        for i, a in enumerate(names)
    }
    (HERE / f"v2_{ds}.json").write_text(json.dumps(stats, indent=2))
    print({k: v["mean"] for k, v in stats.items()})


if __name__ == "__main__":
    for ds in ("csl", "how2sign"):
        main(ds)
