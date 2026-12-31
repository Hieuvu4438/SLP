"""Is one recording a good teacher? Several people sign one sentence of CSL-Daily: how well does the clip of ANOTHER person, the mean of several others, or a
network that only reads the sentence, foretell a clip? (CPU, validation, diagnosis only: real clips stand in for predictions)

other   the clip of one other person, on its own time
mean k  that clip, and k-1 further people laid on its time line; rotations are averaged (consensus.py)
slow k  that clip with only its part slower than 1 Hz taken from the mean: the learning target of design_shared_path.md
All rows are scored on the same clips: those with at least k others. Validation has two people a sentence, so the means need split=train (others=2: sentences with three or more people).
usage: people.py [threads=<n>] [split=val|train] [first=600] [others=2] [<name>=<npz or run folder> ...]"""
import re
import sys
from collections import defaultdict

import kit
import numpy as np
from consensus import one, poses
from fast import body_hands, pairs
from joblib import Parallel, delayed
from kin import points

opt = dict(q.split("=", 1) for q in sys.argv[1:])
T, part, first, most = int(opt.pop("threads", 6)), opt.pop("split", "val"), int(opt.pop("first", 600)), int(opt.pop("others", 2))
va = kit.split("csl", part)
N = len(va.inputs)
gt = [np.asarray(x, np.float32) for x in va.targets]
name = [x["name"] for x in va.inputs]
who = [re.search(r"_P(\d+)_", n).group(1) for n in name]
of = defaultdict(list)
for i, x in enumerate(va.inputs):
    of[x["text"]].append(i)
print("clips by number of people for their sentence:", {k: sum(len(v) for v in of.values() if len({who[i] for i in v}) == k) for k in range(1, 11)}, flush=True)


def joints(X):
    return sum(Parallel(T)(delayed(points)(X[k:k + 40]) for k in range(0, len(X), 40)), [])


def score(X, ids):
    """X[i] against the clips ids[i]"""
    J, G = joints(X), [JG[i] for i in ids]
    o = lambda q: np.cumsum([0] + [len(b) for b, _ in q])  # noqa: E731
    k = np.arange(len(ids))
    s = body_hands(pairs(np.concatenate([b for b, _ in J]), np.concatenate([h for _, h in J]), o(J), np.concatenate([b for b, _ in G]), np.concatenate([h for _, h in G]), o(G), k, k))
    amp = np.array([[np.linalg.norm(b[:, 5:7].std(0), axis=-1).mean() / np.linalg.norm(g[:, 5:7].std(0), axis=-1).mean(),
                     np.linalg.norm(np.diff(b[:, 5:7], axis=0), axis=-1).mean() / np.linalg.norm(np.diff(g[:, 5:7], axis=0), axis=-1).mean()] for (b, _), (g, _) in zip(J, G)])
    return s, np.median(amp, 0), sum(map(len, X)) / sum(len(gt[i]) for i in ids)


rng = np.random.default_rng(0)
other = {}
for i, x in enumerate(va.inputs):
    q = [j for j in of[x["text"]] if who[j] != who[i]]
    q = [q[k] for k in rng.permutation(len(q))]
    other[i] = [j for k, j in enumerate(q) if who[j] not in {who[z] for z in q[:k]}]
keep = [i for i in range(N) if len(other[i]) >= (1 if part == "val" else most)]
keep = sorted(rng.permutation(keep)[:first].tolist()) if part != "val" else keep
need = sorted({j for i in keep for j in [i, *other[i][:most]]})
JG = dict(zip(need, joints([gt[j] for j in need])))
nets = {n: poses("csl", p, va) for n, p in opt.items()}
for least in range(1, most + 1) if part != "val" else (1,):
    ids = keep
    print(f"\n{len(ids)} clips                                            Body  Hands   wrist spread, speed   length", flush=True)

    def tell(n, X):
        s, a, l = score(X, ids)
        print(f"  {n:22s} {s[:, 0].mean():.3f} {s[:, 1].mean():.3f}   {a[0]:.2f} {a[1]:.2f}   {l:.3f}", flush=True)

    tell("other", [gt[other[i][0]] for i in ids])
    if least > 1:
        out = Parallel(T)(delayed(one)([gt[j] for j in other[i][:least]], [JG[j] for j in other[i][:least]]) for i in ids)
        tell(f"mean {least}", [q[0] for q in out])
        tell(f"slow {least}", [q[1] for q in out])
    for n, X in nets.items():
        tell(n, [X[i] for i in ids])
