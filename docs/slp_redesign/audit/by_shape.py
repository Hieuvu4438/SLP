"""Is the right sign shown? A check by plain geometry, in which no network scores. (CPU, validation, PHOENIX and CSL)

Each sign of the reference gloss is cut out of a clip (forced alignment with the sign reader, the same for every system) and
brought to 12 frames: elbows, wrists and finger tips in metres. It is compared with 8 real training examples of that sign and
8 of each of 20 other signs of similar frequency (the same 20 for all systems); it counts as recognised when the three nearest
examples of its own sign are nearer than those of all others. Chance: 1 in 21 = 4.8 %. The cut favours the sign that is looked
for; how much is seen from the output for swapped plans.
usage: by_shape.py <corpus> <system>[::label] ...
"""

import sys

import numpy as np
import torch
from kit import ROOT, Judge, fk_model, joints, pack, split
from parts import outputs
from recog import align, batched, collate, greedy

from methods.chereme_anchor_flow.ses.reader import ctc_windows

TIPS, N, EX, OTHER = [4, 8, 12, 16, 20], 12, 8, 20


def feature(b, h, a, e):
    x = np.concatenate(((b[a:e, 3:7] - b[a:e, 1:3].mean(1, keepdims=True)).reshape(e - a, -1), h[a:e][:, :, TIPS].reshape(e - a, -1)), 1)
    t = np.linspace(0, e - a - 1, N)
    k = np.minimum(t.astype(int), max(0, e - a - 2))
    n = np.minimum(k + 1, e - a - 1)
    return (x[k] * (1 - (t - k))[:, None] + x[n] * (t - k)[:, None]).ravel()


def paired(kept, label, key, ok):
    """difference to the first system on the signs that both have, clips drawn again"""
    kept[label] = dict(zip(key, ok))
    if len(kept) < 3:  # GT and the reference itself
        return ""
    ref, clips = list(kept.values())[1], {}
    for q in key:
        if q in ref:
            clips.setdefault(q[0], []).append(100.0 * (int(kept[label][q]) - int(ref[q])))
    t, n = np.array([sum(v) for v in clips.values()]), np.array([len(v) for v in clips.values()])
    k = np.random.default_rng(0).integers(0, len(t), (2000, len(t)))
    return "{:+.1f} [{:+.1f}, {:+.1f}]".format(t.sum() / n.sum(), *np.percentile(t[k].sum(1) / n[k].sum(1), [2.5, 97.5]))


@torch.no_grad()
def main(c, *names):
    torch.set_num_threads(5)
    va, fk = split(c), fk_model("cpu")
    d = pack(c)
    net, ix = Judge(c).net["judge"]
    rng, where = np.random.default_rng(0), {}
    for i, w in enumerate(d["windows"]):
        for g, a, e in w:
            if 4 <= e - a <= 80:
                where.setdefault(g, []).append((d["off"][i] + a, d["off"][i] + e))
    where = {g: w for g, w in where.items() if len(w) >= 2 * EX and g in ix}
    B, H = d["body"].numpy(), d["hands"].numpy()
    bank = {g: np.stack([feature(B, H, *w[k]) for k in rng.choice(len(w), EX, replace=False)]) for g, w in where.items()}
    del d
    order = sorted(where, key=lambda g: len(where[g]))
    place = {g: k for k, g in enumerate(order)}
    gloss = [x["gloss"].split() for x in va.inputs]
    other = {}
    for g in order:
        near = [order[k] for k in range(max(0, place[g] - 60), min(len(order), place[g] + 61)) if order[k] != g]
        other[g] = [near[k] for k in rng.choice(len(near), OTHER, replace=False)]
    print(f"{len(order)} signs with examples; {sum(g in bank for q in gloss for g in q)} of {sum(map(len, gloss))} signs of the split are tested", flush=True)
    print(f"{'':34s}{'recognised %':>14}{'if read':>10}{'if not read':>13}{'read %':>8}  against {names[0].split('::')[-1]} [95 % over clips]", flush=True)
    kept = {}
    for a in ("GT", *names):
        name, label = a.split("::")[0], a.split("::")[-1]
        z = outputs(c, name, va)
        ids = sorted(z)
        y = [np.asarray(z[i], np.float32) for i in ids]
        ft, ok, read, key = batched(fk, y), [], [], []
        for s in range(0, len(ids), 32):
            lp, n = net(*collate(ft[s : s + 32]))
            hyp = greedy(lp, n)
            for q, i in enumerate(ids[s : s + 32]):
                ref = [ix.get(g, -1) for g in gloss[i]]
                w = ctc_windows(lp[q, : int(n[q])].numpy(), [max(r, 1) for r in ref], len(y[s + q]))
                if w is None:
                    continue
                hit = set(align(hyp[q], ref)[1])
                b, h = (v.numpy() for v in joints(fk, torch.from_numpy(y[s + q])))
                for k, (g, (u, v)) in enumerate(zip(gloss[i], w)):
                    if g not in bank or v - u < 2:
                        continue
                    f = feature(b, h, u, v)
                    dist = [np.sort(np.sqrt(((bank[o] - f) ** 2).mean(1)))[:3].mean() for o in (g, *other[g])]
                    ok.append(dist[0] < min(dist[1:]))
                    read.append(k in hit)
                    key.append((i, k))
        ok, read = np.array(ok), np.array(read)
        print(f"{label:34s}{100 * ok.mean():14.1f}{100 * ok[read].mean():10.1f}{100 * ok[~read].mean():13.1f}{100 * read.mean():8.1f}  {paired(kept, label, key, ok)}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
