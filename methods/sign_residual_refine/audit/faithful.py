"""Is a generated clip closer to the real clip of its own sentence than to real clips of other sentences? (CPU, validation, diagnosis)

After Hong & Kosecka, "Conditional Collapse in Sign Language Production" (arXiv 2606.01643), appendix G: both clips are resampled to 100
frames, compared frame by frame in 3D along the best time warping path, and the mean distance to the own real clip is divided by the mean
distance to real clips of other sentences. 1 = the sentence does not matter. No reader that was trained on words takes part, and the length
of a clip cannot help. People: two real clips of the same sentence, by other signers or from other videos, take the place of generated and
real clip. The others are the same clips for every system, so systems are compared clip by clip.
usage: faithful.py <corpus> <system> [system ...]     system as in parts.outputs; `people` is added"""

import sys
from collections import defaultdict

import numba
import numpy as np
import torch
from kit import fk_model, joints, split
from parts import outputs

T, OTHERS = 100, 6


@numba.njit(cache=True, fastmath=True, parallel=True)
def warped(A, B, ia, ib):
    """mean distance along the best path between A[ia[k]] and B[ib[k]]; clips [n,T,J,3], frame distance = L2 over all joints"""
    out = np.empty(len(ia), np.float32)
    for k in numba.prange(len(ia)):
        x, y = A[ia[k]], B[ib[k]]
        n = len(x)
        c = np.full((n + 1, n + 1), np.inf)
        s = np.zeros((n + 1, n + 1))
        c[0, 0] = 0.0
        for i in range(n):
            for j in range(n):
                d = 0.0
                for q in range(x.shape[1]):
                    for r in range(3):
                        d += (x[i, q, r] - y[j, q, r]) ** 2
                d = np.sqrt(d)
                a, b, e = c[i, j], c[i, j + 1], c[i + 1, j]
                if a <= b and a <= e:
                    c[i + 1, j + 1], s[i + 1, j + 1] = a + d, s[i, j] + 1
                elif b <= e:
                    c[i + 1, j + 1], s[i + 1, j + 1] = b + d, s[i, j + 1] + 1
                else:
                    c[i + 1, j + 1], s[i + 1, j + 1] = e + d, s[i + 1, j] + 1
        out[k] = c[n, n] / s[n, n]
    return out


@torch.no_grad()
def seen(fk, clips):
    """the clips at 100 frames: all upper-body joints from the pelvis, the same without where the arms are held on average, hands from the wrists"""
    P, H = [], []
    for x in clips:
        x = np.asarray(x, np.float32)
        x = x[np.round(np.linspace(0, len(x) - 1, T)).astype(int)]
        b, h = joints(fk, torch.from_numpy(x))  # [T,12,3], [T,2,21,3]
        w = b[:, [WRIST_L, WRIST_R]][:, :, None]
        P.append(torch.cat([b, (h + w)[:, :, 1:].flatten(1, 2)], 1).numpy())
        H.append(h[:, :, 1:].flatten(1, 2).numpy())
    P, H = np.stack(P), np.stack(H)
    return dict(whole=P, movement=P - P.mean(1, keepdims=True), hands=H)


def wrists(fk):
    """which of the twelve body joints are the wrists: the ones the hands start from"""
    j, lh, rh = fk.forward_soke(torch.randn(1, 133, generator=torch.Generator().manual_seed(0)))
    from kit import BODY76

    b = j[0, BODY76]
    return [int((b - q[0, 0]).norm(dim=-1).argmin()) for q in (lh, rh)]


def report(name, own, others, base=None):
    """own [n], others [n,k] -> ratio of the means, interval over clips; base = own ratio per clip of the system to compare with"""
    rng = np.random.default_rng(0)
    o = others.mean(1)
    pick = [rng.integers(0, len(own), len(own)) for _ in range(1000)]
    r = own.mean() / o.mean()
    lo, hi = np.percentile([own[q].mean() / o[q].mean() for q in pick], [2.5, 97.5])
    t = f"{name:26s} {r:.3f} [{lo:.3f}, {hi:.3f}]  own clip nearer than another {100 * (own[:, None] < others).mean():.1f} %"
    if base is not None:
        a, b = base
        b = b.mean(1)
        lo, hi = np.percentile([own[q].mean() / o[q].mean() - a[q].mean() / b[q].mean() for q in pick], [2.5, 97.5])
        t += f"  | minus the first {r - a.mean() / b.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]"
    print(t, flush=True)


def people(c):
    """pairs of real training clips with the same sentence and other signers (CSL) or other videos (How2Sign, 5 words or more)"""
    sp = split(c, "train")
    group = defaultdict(list)
    for i, x in enumerate(sp.inputs):
        group[" ".join(x["text"].lower().split())].append(i)
    who = {"csl": lambda n: n.split("_")[1], "how2sign": lambda n: n[:11], "phoenix": lambda n: n}[c]
    pairs = []
    for t, g in sorted(group.items()):
        if len(g) < 2 or (c == "how2sign" and len(t.split()) < 5):
            continue
        q = [(a, b) for k, a in enumerate(g) for b in g[k + 1 :] if who(sp.inputs[a]["name"]) != who(sp.inputs[b]["name"])]
        if q:
            pairs.append(q[np.random.default_rng(len(pairs)).integers(len(q))])
    pick = np.random.default_rng(0).permutation(len(pairs))[:600]
    return [sp.targets[pairs[k][0]] for k in pick], [sp.targets[pairs[k][1]] for k in pick]


def strangers(n, k=OTHERS):
    rng = np.random.default_rng(1)
    return np.stack([(np.arange(n) + rng.integers(1, n, n)) % n for _ in range(k)], 1)


def compare(A, B):
    n = len(next(iter(A.values())))
    j = strangers(n)
    i = np.arange(n)
    return {k: (warped(A[k], B[k], i, i), warped(A[k], B[k], np.repeat(i, j.shape[1]), j.reshape(-1)).reshape(j.shape)) for k in A}


def main(c, *systems):
    global WRIST_L, WRIST_R
    fk, sp = fk_model("cpu"), split(c)
    WRIST_L, WRIST_R = wrists(fk)
    made = {s: outputs(c, s, sp) for s in systems}
    use = [i for i in range(len(sp.inputs)) if all(i in x for x in made.values())]  # some released outputs lack clips
    n = len(use)
    real = seen(fk, [sp.targets[i] for i in use])
    got = {s: compare(seen(fk, [x[i] for i in use]), real) for s, x in made.items()}
    a, b = people(c)
    two = compare(seen(fk, a), seen(fk, b))
    for k in ("whole", "movement", "hands"):
        print(f"{c}, {k}: distance to the own real clip / to real clips of other sentences, {n} of {len(sp.inputs)} clips; people: {len(a)} pairs")
        report("people", *two[k])
        for s in systems:
            report(s, *got[s][k], base=None if s == systems[0] else got[systems[0]][k])


if __name__ == "__main__":
    main(*sys.argv[1:])
