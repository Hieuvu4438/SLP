"""Choose among candidate motions without any reference: smallest expected DTW to the other candidates. (CPU or GPU)

Candidates = distinct n-best sign plans of the text-to-gloss models, all rendered by one regression decoder.
Prints: first plan, the chosen one, a random one and the best possible choice (oracle, uses the reference).
usage: mbr.py <corpus> <g2m2 checkpoint> [max candidates]
"""

import collections
import json
import sys

import numpy as np
import torch
from g2m import Data
from g2m2 import Net, generate
from joblib import Parallel, delayed
from kit import DEV, ROOT, Scorer, frames, joints, save
from scipy.spatial.distance import cdist


def pool(c, k):
    """per clip: up to k distinct plans with weights; plans proposed by many models or high beams weigh more"""
    out = []
    A = [json.load(open(f)) for f in (ROOT / "plan" / f"{c}_{q}_nbest.json" for q in ("cv", "mbart")) if f.exists()]
    for i in range(len(A[0])):
        w = collections.Counter()
        for d in A:
            v = d[str(i)]
            for beams in v if isinstance(v[0][0], list) else [v]:
                for r, p in enumerate(beams):
                    w[tuple(p)] += 0.6**r
        out.append(w.most_common(k))
    return out


def pair(a, b):
    from slp.evaluation.metrics import dtw_cost

    f = lambda x, y: dtw_cost(np.mean([cdist(x[:, k], y[:, k]) for k in range(x.shape[1])], 0))[0]  # noqa: E731
    return f(a[0], b[0]), (f(a[1][:, 0], b[1][:, 0]) + f(a[1][:, 1], b[1][:, 1])) / 2


def expected(J, w):
    n = len(J)
    D = np.zeros((n, n, 2))
    for a in range(n):
        for b in range(a + 1, n):
            D[a, b] = D[b, a] = pair(J[a], J[b])
    w = np.asarray(w) / np.sum(w)
    return (D * w[None, :, None]).sum(1)  # [n,2]


@torch.no_grad()
def main(c, name, k=10):
    torch.set_num_threads(8)
    st = torch.load(ROOT / "ckpt" / f"{c}_{name}.pt", weights_only=False, map_location=DEV)
    net = Net(len(st["vocab"]), len(st["signers"]), st["args"]["d"], st["args"]["layers"], False, 0.0).to(DEV)
    net.load_state_dict(st["state"], strict=False)
    data, S, total, P = Data(c, st["vocab"], st["signers"]), Scorer(c), frames(c), pool(c, int(k))
    flat = [(i, list(p), w) for i, q in enumerate(P) for p, w in q]
    order = np.argsort([total[i] for i, *_ in flat])
    X = [None] * len(flat)
    r = generate(net, data, [(flat[o][1], None) for o in order], [total[flat[o][0]] for o in order])
    for o, x in zip(order, r):
        X[o] = x
    J = []
    for s in range(0, len(X), 200):
        b, h = joints(S.fk, torch.as_tensor(np.concatenate(X[s : s + 200])).float().to(DEV))
        e = np.cumsum([len(q) for q in X[s : s + 200]])[:-1]
        J += list(zip(np.split(b.cpu().numpy().astype(np.float64), e), np.split(h.cpu().numpy().astype(np.float64), e)))
    at = [[] for _ in P]
    for u, (i, *_) in enumerate(flat):
        at[i].append(u)
    E = Parallel(12, batch_size=4)(delayed(expected)([J[u] for u in q], [flat[u][2] for u in q]) for q in at)
    rng = np.random.default_rng(0)
    print("candidates per clip", np.mean([len(q) for q in at]))
    S(f"mbr_{name}_first", [X[q[0]] for q in at])
    S(f"mbr_{name}_random", [X[rng.choice(q)] for q in at])
    for tag, wt in (("body", (1, 0)), ("both", (1, 1))):
        pick = [q[int(np.argmin(e @ np.array(wt)))] for q, e in zip(at, E)]
        S(f"mbr_{name}_{tag}", [X[u] for u in pick])
    save(f"{c}_mbr_{name}", [X[u] for u in pick])
    G = [(b, h) for b, h in ((lambda t: (t[0].cpu().numpy().astype(np.float64), t[1].cpu().numpy().astype(np.float64)))(joints(S.fk, torch.as_tensor(g).float().to(DEV))) for g in S.gt)]
    O = Parallel(12, batch_size=4)(delayed(lambda js, g: [sum(pair(j, g)) for j in js])([J[u] for u in q], g) for q, g in zip(at, G))  # noqa: E741
    S(f"mbr_{name}_oracle", [X[q[int(np.argmin(o))]] for q, o in zip(at, O)])


if __name__ == "__main__":
    main(*sys.argv[1:])
