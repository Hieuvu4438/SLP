"""Where does a system lose distance to the reference: at signs it gets wrong, or everywhere? (CPU, validation)

The cost of each reference frame along the warping path of the body (mean over the path steps that touch it, cm) is given to the
sign that the reference shows there, for signs that the reader finds in the reference. Per sign: does system A show it, does B?
Then the same difference by joint. Cost here is per frame, so the length of a clip plays no part.
usage: where_lost.py <corpus> <A> <B>
"""

import sys

import numpy as np
import torch
from kit import Judge, fk_model, joints, split
from parts import outputs
from recog import align, batched, collate, greedy

from methods.chereme_anchor_flow.ses.reader import ctc_windows
from slp.evaluation.metrics import dtw_path

PARTS = {"neck, ears ...": [0, 7, 8, 9, 10, 11], "shoulders": [1, 2], "left elbow": [3], "right elbow": [4], "left wrist": [5], "right wrist": [6]}


@torch.no_grad()
def main(c, a, b):
    torch.set_num_threads(6)
    va, fk = split(c), fk_model("cpu")
    net, ix = Judge(c).net["judge"]
    P = [outputs(c, n, va) for n in (a, b)]
    ids = sorted(set(P[0]) & set(P[1]))
    gt = [np.asarray(va.targets[i], np.float32) for i in ids]
    Y = [[np.asarray(p[i], np.float32) for i in ids] for p in P]

    def read(seqs):
        out, ft = [], batched(fk, seqs)
        for s in range(0, len(ft), 32):
            lp, n = net(*collate(ft[s : s + 32]))
            out += [(h, q[: int(k)].numpy()) for h, q, k in zip(greedy(lp, n), lp, n)]
        return out

    R, body = [read(s) for s in (gt, *Y)], lambda x: joints(fk, torch.from_numpy(x))[0].numpy()
    rows, extra = [], []
    for k, i in enumerate(ids):
        ref = [ix.get(g, -1) for g in va.inputs[i]["gloss"].split()]
        w = ctc_windows(R[0][k][1], [max(r, 1) for r in ref], len(gt[k]))
        hit = [set(align(r[k][0], ref)[1]) for r in R]
        g, cost = body(gt[k]), []
        for y in Y:
            x = body(y[k])
            e = np.linalg.norm(x[:, None] - g[None], axis=-1)  # [T,S,12]
            p, q = dtw_path(e.mean(-1))
            f = np.zeros((len(g), 12))
            for t in range(len(g)):
                f[t] = 100 * e[p[q == t], t].mean(0)
            cost.append(f)
        extra.append((cost[0] - cost[1]).mean(0))
        for n, (u, v) in enumerate(w or []):
            if n in hit[0] and v > u:
                rows.append((n in hit[1], n in hit[2], v - u, cost[0][u:v].mean(), cost[1][u:v].mean()))
    r, extra = np.array(rows, float), np.array(extra)
    print(f"{c}: {a} minus {b}, cm per frame; {len(r)} signs that the reader finds in the reference")
    for name, m in (("both show it", (r[:, 0] == 1) & (r[:, 1] == 1)), ("only A shows it", (r[:, 0] == 1) & (r[:, 1] == 0)), ("only B shows it", (r[:, 0] == 0) & (r[:, 1] == 1)), ("neither", (r[:, 0] == 0) & (r[:, 1] == 0)), ("all", r[:, 0] > -1)):
        q = r[m]
        d = np.average(q[:, 3] - q[:, 4], weights=q[:, 2])
        print(f"  {name:18s} {100 * m.mean():5.1f} % of signs | A {np.average(q[:, 3], weights=q[:, 2]):6.2f}  B {np.average(q[:, 4], weights=q[:, 2]):6.2f}  A-B {d:+.2f} | part of the total difference {d * q[:, 2].sum() / r[:, 2].sum():+.3f}")
    print("  by joint, all frames:", ", ".join(f"{n} {extra[:, j].mean():+.2f}" for n, j in PARTS.items()), f"| mean of 12 joints {extra.mean():+.3f}")


if __name__ == "__main__":
    main(*sys.argv[1:])
