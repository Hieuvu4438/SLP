"""Which joints make the Body error? Mean distance (cm) along the DTW path of the benchmark, by group of joints, and what the resting
place of a group (its mean over the clip) contributes: the error after both sides are moved to the same mean. (CPU, validation)
usage: body_joints.py <corpus> <clips or 0> <system> ..."""

import sys

import numpy as np
import torch
from common import split
from kit import fk_model, joints
from parts import outputs

from slp.evaluation.metrics import _pairwise_jpe, dtw_path

GROUP = dict(neck=[0], face=[7, 8, 9, 10, 11], shoulders=[1, 2], elbows=[3, 4], wrists=[5, 6])

if __name__ == "__main__":
    c, many, *names = sys.argv[1:]
    torch.set_num_threads(8)
    sp, fk = split(c), fk_model("cpu")
    outs = {n: outputs(c, n, sp) for n in names}
    ids = [i for i in range(len(sp.inputs)) if all((i in o) if isinstance(o, dict) else i < len(o) for o in outs.values())]
    if int(many):
        ids = sorted(np.random.default_rng(0).choice(ids, min(int(many), len(ids)), replace=False).tolist())
    body = lambda x: joints(fk, torch.as_tensor(np.asarray(x, np.float32)))[0].numpy()  # noqa: E731
    gt = [body(sp.targets[i]) for i in ids]
    print(f"{c}, {len(ids)} clips, cm\n{'':30s}" + "".join(f"{g:>20s}" for g in GROUP) + "       all joints\n" + " " * 30 + "".join(f"{'as it is / moved':>20s}" for _ in GROUP))
    for n in names:
        e = {g: [] for g in GROUP}
        total = []
        for i, g in zip(ids, gt):
            p = body(outs[n][i])
            a, b = dtw_path(_pairwise_jpe(p, g))
            d = np.linalg.norm(p[a] - g[b], axis=-1)
            q = p - p.mean(0) + g.mean(0)
            m = np.linalg.norm(q[a] - g[b], axis=-1)
            for k, j in GROUP.items():
                e[k].append((d[:, j].mean(), m[:, j].mean()))
            total.append((d.mean(), m.mean()))
        print(f"  {n:28s}" + "".join(f"{100 * np.mean([v[0] for v in e[k]]):12.2f} / {100 * np.mean([v[1] for v in e[k]]):5.2f}" for k in GROUP) + f"   {100 * np.mean([v[0] for v in total]):7.2f} / {100 * np.mean([v[1] for v in total]):5.2f}", flush=True)
