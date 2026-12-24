"""Validation diagnostics. Cache only derived geometry under outputs/. No test interface."""

from pathlib import Path
import torch
import numpy as np
from generate_val import BASE, CACHE, DATA, split
from controls import intervention
from slp.evaluation.smplx_fk import SMPLXJoints, UPPER_BODY_IDX
from slp.evaluation.metrics import dtw_cost, pairwise_part_cost

HERE = Path(__file__).parent
ARMS = ["GT", "B", "B_shrink", "B_freeze", "P5", "A4", "GT_delay"]


def archive(ds, arm):
    if arm == "B":
        return CACHE / f"{ds}.npz"
    if ds == "phoenix":
        return BASE / "phase_v2" / ("p07.npz" if arm == "P5" else "a4.npz")
    method = "planner5" if arm == "P5" else "a4"
    paths = list(
        BASE.glob(
            f"a4p5_csl_h2s_20261217/source/outputs/runs/{ds}_frozen_{method}_val/*/*/predictions.npz"
        )
    )
    assert len(paths) == 1
    return paths[0]


def extract(fk, seqs):
    out = []
    for i in range(0, len(seqs), 25):
        chunk = seqs[i : i + 25]
        j, left, r = fk(np.concatenate(chunk))
        f = torch.cat([j[:, UPPER_BODY_IDX] - j[:, :1], left - j[:, :1], r - j[:, :1]], 1)
        out.extend(f.cpu().split(list(map(len, chunk))))
    return out


def cache(ds, arm, seqs):
    sizes = list(map(len, seqs))
    np.savez(CACHE / f"{ds}_{arm}.npz", x=np.concatenate(seqs), sizes=sizes)


def load(ds, arm):
    with np.load(CACHE / f"{ds}_{arm}.npz") as z:
        return np.split(z["x"], np.cumsum(z["sizes"])[:-1])


def parts(x):
    body, left, r = x.split([12, 21, 21], 1)
    return body, left - left[:, :1], r - r[:, :1]


def measure(p, g, check=False):
    a, b = p.double().cuda(), g.double().cuda()
    costs = [
        torch.cdist(
            x.transpose(0, 1), y.transpose(0, 1), compute_mode="donot_use_mm_for_euclid_dist"
        ).mean(0)
        for x, y in zip(parts(a), parts(b))
    ]
    c = torch.stack(costs).cpu().numpy()
    if check:
        for k, (x, y) in enumerate(zip(parts(a), parts(b))):
            if k == 0:
                x, y = [torch.nn.functional.pad(f, (0, 0, 1, 0)) for f in (x, y)]
            baseline = pairwise_part_cost(x, y, None if k else list(range(1, 13)))
            assert np.allclose(c[k], baseline, atol=1e-7)
    body, left, r = [dtw_cost(d)[0] for d in c]
    sync = dtw_cost(0.5 * c[0] + 0.25 * (c[1] + c[2]))[0]
    gap = sync - (body * 0.5 + (left + r) * 0.25)
    assert gap >= -1e-6
    return [body, left, r, (left + r) * 0.5, gap, len(p)]


def main():
    fk = SMPLXJoints(device="cuda")
    for ds in DATA:
        sp = split(ds)
        ids = [i["name"] for i in sp.inputs]
        gt = list(sp.targets)
        for arm in ARMS:
            if arm == "GT":
                seqs = gt
            elif arm in ("B", "P5", "A4"):
                with np.load(archive(ds, arm)) as z:
                    assert set(z.files) == set(ids)
                    seqs = [z[k] for k in ids]
                    if arm == "B":
                        generated = seqs
            else:
                seqs = [intervention(x, arm) for x in (gt if arm.startswith("GT") else generated)]
            f = extract(fk, seqs)
            cache(ds, arm, f)
            if arm == "GT":
                target = f
                continue
            arr = np.array(
                [measure(x, y, i < 2) for i, (x, y) in enumerate(zip(f, target, strict=True))]
            )
            print(ds, arm, arr.mean(0), flush=True)
            np.save(CACHE / f"{ds}_{arm}_jpe.npy", arr)


if __name__ == "__main__":
    main()
