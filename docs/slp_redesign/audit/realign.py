"""Analysis by synthesis: sign borders of the training clips read off the DTW path between the rendered plan and the
real motion. (GPU)

The renderer lays the plan out with its own durations; the path carries its borders over to the reference.
usage: realign.py <corpus> <checkpoint> <output name> [--text] [limit=N]      writes cache/<corpus>_<output name>.pt
"""

import sys

import numpy as np
import torch
from g2m4 import fill, layout, match
from kit import ROOT, fk_model, joints
from refine import load_base
from t2m import stored_data, stored_encoder


@torch.no_grad()
def main(c, name, out, text, limit=None):
    net, st = load_base(c, name, text)
    fk, rng = fk_model(), np.random.default_rng(0)
    data = stored_data(c, fk, st)
    enc = stored_encoder(c, st, data) if text else None
    W, new, shift = data.d["windows"], [[] for _ in data.d["windows"]], []
    keep = np.array(data.keep)[:limit]
    order = keep[np.argsort(data.len[keep])]
    for s in range(0, len(order), 64):
        ids = order[s : s + 64]
        B = data.batch(ids, rng, 0.0)
        P = [([q[0] for q in W[i][1:-1]], None) for i in ids]
        g, w, gm = fill(P, data)
        n = B["fm"].sum(1)
        with torch.autocast("cuda", torch.bfloat16):
            if text:
                net.text(*enc([data.d["texts"][i] for i in ids], P), n)
            h, ld = net.encode(g, gm, B["s"], w)
            a, e, idx, fm = layout(ld, gm, n, B["idx"].shape[1])
            y = net(h, a, e, idx, fm, B["s"]).float()[..., :133]
        body, hands = joints(fk, y)
        i, j, v = (z.cpu().numpy() for z in match(body, hands, B))
        a, n = a.cpu().numpy(), n.cpu().numpy()
        for b, c_ in enumerate(ids):
            o = np.lexsort((j[b][v[b] > 0], i[b][v[b] > 0]))
            u, r = i[b][v[b] > 0][o], j[b][v[b] > 0][o]
            size, scale, items = len(W[c_]), data.len[c_] / n[b], [q[0] for q in W[c_]]
            at = np.array([0] + [np.median(r[u == min(int(a[b, k]), n[b] - 1)]) * scale for k in range(1, size)] + [data.len[c_]])
            at = np.maximum.accumulate(np.round(at).astype(int))
            for k in range(1, size):  # at least one frame each
                at[k] = max(at[k], at[k - 1] + 1)
            for k in range(size - 1, 0, -1):
                at[k] = min(at[k], at[k + 1] - 1)
            shift += [abs(at[k] - W[c_][k][1]) for k in range(1, size)]
            if at[0] == 0 and (np.diff(at) > 0).all():
                new[c_] = [(q, int(p), int(z)) for q, p, z in zip(items[1:-1], at[1:-2], at[2:-1])]
    d = np.array([z - p for q in new for _, p, z in q])
    print("clips", sum(map(bool, new)), "of", len(keep), "| border moved by", np.percentile(shift, [25, 50, 75, 95]), "frames | sign length", np.percentile(d, [5, 25, 50, 75, 95]))
    torch.save(new, ROOT / "cache" / f"{c}_{out}.pt")


if __name__ == "__main__":
    q = [a for a in sys.argv[1:] if a != "--text" and "=" not in a]
    main(*q, "--text" in sys.argv, *[int(a[6:]) for a in sys.argv[1:] if a.startswith("limit=")])
