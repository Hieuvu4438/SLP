"""Can sign windows be found without frame labels? Checked on PHOENIX validation truth. (CPU)

A  CTC reader: split the clip at midpoints between forced-alignment peaks (what CSL would use).
B  Exemplar search: monotone segmentation that minimises distance to train renditions of the known
   gloss order, with free transitions (what sentences without motion would use).
Reference windows: RWTH forced alignment of the real video. Chance: equal split of the clip.
"""

import collections

import numpy as np
import torch
from common import OUT, load, split
from critical import ART, build
from joblib import Parallel, delayed
from recog import Reader, batched, collate
from signs import ARCHIVE, STEPS, spans, tracks
from configs.experiments.morae_slp.audit_rwth_gloss_alignment import alignments

from methods.chereme_anchor_flow.geometry import KinemaSMPLX

LENS = (6, 8, 10, 12, 16, 20, 25, 32)


def segment(f, order, bank, pool, skip):
    """f [T,48]; returns one (lo, hi) per gloss or None"""
    torch.set_num_threads(1)
    t = len(f)
    starts = np.arange(0, t - LENS[0], 2)
    seg = [(a, a + n) for a in starts for n in LENS if a + n <= t]
    x = np.stack([f[np.linspace(a, b - 1, STEPS).round().astype(int)] for a, b in seg]) / np.sqrt(pool)
    cost = []
    for g in order:
        e = bank[g] / np.sqrt(pool)
        d = torch.cdist(torch.as_tensor(x).flatten(1), torch.as_tensor(e).flatten(1)).square().min(1).values.numpy()
        cost.append(d / STEPS / len(ART))
    n = len(order)
    best = np.full((n + 1, t + 1), np.inf)
    best[0] = skip * np.arange(t + 1)
    back = {}
    ends = collections.defaultdict(list)
    for k, (a, b) in enumerate(seg):
        ends[b].append((a, k))
    for i in range(1, n + 1):
        for b in range(1, t + 1):
            v, q = best[i, b - 1] + skip, None
            for a, k in ends[b]:
                c = best[i - 1, a] + cost[i - 1][k] * (b - a)
                if c < v:
                    v, q = c, (a, b)
            best[i, b] = v
            back[i, b] = q
    if not np.isfinite(best[n, t]):
        return None
    out, i, b = [], n, t
    while i:
        q = back[i, b]
        if q is None:
            b -= 1
        else:
            out.append(q)
            i, b = i - 1, q[0]
    return out[::-1]


def ctc(lp, ids, t):
    """Viterbi forced alignment, one window per label from midpoints between peak centres"""
    lab = [0]
    for i in ids:
        lab += [i, 0]
    s, n = np.full((len(lp), len(lab)), -np.inf), len(lab)
    bp = np.zeros((len(lp), n), int)
    s[0, 0], s[0, 1] = lp[0, 0], lp[0, lab[1]]
    for u in range(1, len(lp)):
        for j in range(n):
            c = [j, j - 1] + ([j - 2] if j % 2 and j > 1 and lab[j] != lab[j - 2] else [])
            c = [k for k in c if k >= 0]
            k = max(c, key=lambda k: s[u - 1, k])
            s[u, j], bp[u, j] = s[u - 1, k] + lp[u, lab[j]], k
    j = n - 1 if s[-1, n - 1] > s[-1, n - 2] else n - 2
    if not np.isfinite(s[-1, j]):
        return None
    pos = collections.defaultdict(list)
    for u in range(len(lp) - 1, -1, -1):
        if j % 2:
            pos[j // 2].append(u)
        j = bp[u, j]
    c = np.array([np.mean(pos[k]) for k in range(len(ids))]) * 4 + 2
    e = np.r_[max(0, c[0] - 8), (c[1:] + c[:-1]) / 2, min(t, c[-1] + 8)]
    return [(int(a), max(int(a) + 1, int(b))) for a, b in zip(e[:-1], e[1:])]


def iou(a, b):
    x = min(a[1], b[1]) - max(a[0], b[0])
    return max(0, x) / (max(a[1], b[1]) - min(a[0], b[0]))


def main():
    torch.set_num_threads(8)
    seg = build()
    by = collections.defaultdict(list)
    for g, _, _, x in seg["train"]:
        by[g].append(x)
    pool = np.concatenate([np.full(s.stop - s.start, np.average([np.var(v, 0, ddof=1)[:, s].sum(-1).mean() for v in by.values() if len(v) >= 12], weights=[len(v) for v in by.values() if len(v) >= 12])) for s in ART.values()])
    rng = np.random.default_rng(0)
    bank = {g: np.stack(v)[rng.permutation(len(v))[:32]] for g, v in by.items() if len(v) >= 3}
    va = split("phoenix")
    lab, fr = alignments(ARCHIVE, "dev")
    sp = {i: r for i, r in spans(va, "dev", lab, fr).items() if len(r) >= 3 and all(g in bank for g, *_ in r)}
    print("clips", len(sp), "signs", sum(map(len, sp.values())), flush=True)
    ids = list(sp)
    gt = [np.asarray(va.targets[i], np.float32) for i in ids]
    f = [q for _, q in tracks(gt)]
    d = torch.load(OUT / "phoenix_reader.pt", weights_only=False)
    ix = {g: k for k, g in enumerate(d["vocab"])}
    net = Reader(81, len(ix)).eval()
    net.load_state_dict(d["state"])
    rf = batched(KinemaSMPLX().eval(), gt)
    res = {"equal split": [[(round(k * len(x) / len(sp[i])), round((k + 1) * len(x) / len(sp[i]))) for k in range(len(sp[i]))] for i, x in zip(ids, gt)]}
    hyp = []
    with torch.no_grad():
        for i, x, y in zip(ids, rf, gt):
            lp, _ = net(*collate([x]))
            hyp.append(ctc(lp[0].numpy(), [ix[g] for g, *_ in sp[i]], len(y)))
    res["CTC reader"] = hyp
    for skip in (0.6, 1.0, 1.5):
        res[f"exemplar search, skip {skip}"] = Parallel(n_jobs=8)(delayed(segment)(x, [g for g, *_ in sp[i]], bank, pool, skip) for i, x in zip(ids, f))
    for k, h in res.items():
        o = [iou(a, (b[1], b[2])) for i, p in zip(ids, h) if p for a, b in zip(p, sp[i])]
        c = [b[1] <= (a[0] + a[1]) / 2 < b[2] for i, p in zip(ids, h) if p for a, b in zip(p, sp[i])]
        print(f"{k:28s} aligned clips {sum(p is not None for p in h)}  mean IoU {np.mean(o):.2f}  IoU>=0.5 {100 * np.mean(np.array(o) >= .5):.0f}%  centre inside {100 * np.mean(c):.0f}%", flush=True)


if __name__ == "__main__":
    main()
