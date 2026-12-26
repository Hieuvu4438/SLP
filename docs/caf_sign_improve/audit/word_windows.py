"""Do the windows found for a word show the same movement? Plain geometry on real training clips, no network scores. (CPU, diagnosis)

A window is compared with 8 windows of the same word and 8 of each of 20 words of similar frequency, all from other sentences;
it counts when the three nearest of its own word are nearer than those of every other word. Chance: 1 in 21 = 4.8 %.
Control: every window is moved to a random place of its own clip.
usage: word_windows.py <corpus> ... [half=frames]      half: only so many frames on each side of the middle of a window
"""

import json
import sys

import numpy as np
import torch
from by_shape import N, OTHER, feature
from kit import fk_model, joints, split

EX, TEST, WORDS = 8, 3, 500
ARM = 12  # numbers per frame of the elbows and wrists; the finger tips follow


def corpus(c, fk, half=0):
    tr, rng = split(c, "train"), np.random.default_rng(0)
    number = {q["name"]: i for i, q in enumerate(tr.inputs[k] for k in range(len(tr.inputs)))}
    text = [tr.inputs[k]["text"].strip() for k in range(len(tr.inputs))]
    where = {}
    for name, q in json.load(open(f"outputs/caf_improve/plans/{c}.json"))["train"].items():
        i = number[name]
        n = len(tr.targets[i])
        for g, a, e in q:
            a, e = round(a * n), round(e * n)
            if 4 <= e - a <= 80:
                if half:
                    m = (a + e) // 2
                    a, e = max(0, m - half), min(n, m + half)
                where.setdefault(g, []).append((i, a, e, n))
    one = {}  # one window per sentence
    for g, w in where.items():
        s = {}
        for k in rng.permutation(len(w)):
            s.setdefault(text[w[k][0]], w[k])
        if len(s) >= EX + TEST:
            one[g] = list(s.values())
    order = sorted(one, key=lambda g: (len(one[g]), g))
    used = [order[k] for k in sorted(rng.choice(len(order), min(WORDS, len(order)), replace=False))]
    pick = {g: [one[g][k] for k in rng.choice(len(one[g]), EX + TEST, replace=False)] for g in used}
    print(f"{c}: {len(order)} words have {EX + TEST} windows in different sentences, {len(used)} are used; median length {np.median([e - a for w in pick.values() for _, a, e, _ in w]):.0f} frames", flush=True)

    def features(shift):
        r, out = np.random.default_rng(1), {}
        for g in used:
            f = []
            for i, a, e, n in pick[g]:
                if shift:
                    a, e = (lambda s: (s, s + e - a))(int(r.integers(0, n - (e - a) + 1)))
                b, h = joints(fk, torch.from_numpy(np.asarray(tr.targets[i][a:e], np.float32)))
                f.append(feature(b.numpy(), h.numpy(), 0, e - a))
            out[g] = np.stack(f)
        return out

    near = {g: [used[j] for j in range(max(0, k - 60), min(len(used), k + 61)) if j != k] for k, g in enumerate(used)}
    other = {g: [near[g][k] for k in rng.choice(len(near[g]), OTHER, replace=False)] for g in used}
    count = np.array([len(one[g]) for g in used])
    for label, shift in (("as found", False), ("moved to a random place", True)):
        F = features(shift)
        size = next(iter(F.values())).shape[1] // N
        for part, s in (("arms and hands", slice(None)), ("arms", slice(0, ARM)), ("hands", slice(ARM, None))):
            Q = {g: f.reshape(len(f), N, size)[:, :, s].reshape(len(f), -1) for g, f in F.items()}
            ok = np.array([[(lambda d: d[0] < min(d[1:]))([np.sort(np.sqrt(((Q[o][:EX] - Q[g][EX + t]) ** 2).mean(1)))[:3].mean() for o in (g, *other[g])]) for t in range(TEST)] for g in used])
            m = ok.mean(1) * 100
            third = np.array_split(np.argsort(count), 3)
            print(f"  {label:24s} {part:15s} {m.mean():5.1f} ± {1.96 * m.std() / len(m) ** 0.5:.1f}   rare / middle / frequent words " + " / ".join(f"{m[k].mean():.1f}" for k in third), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(6)
    net = fk_model("cpu")
    with torch.no_grad():
        halves = [int(a[5:]) for a in sys.argv[1:] if a.startswith("half=")] or [0]
        for name in (a for a in sys.argv[1:] if "=" not in a):
            for q in halves:
                print(f"half {q}" if q else "whole windows")
                corpus(name, net, q)
