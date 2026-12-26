"""How long will the clip be? What V23's head tells against estimates without hand-set constants. (CPU; fitted on training clips)

  V23        the lengths used in all comparisons so far         own      those of a checkpoint without any factor (file of parts.outputs)
  signs      Poisson regression on the plan: every sign adds its own time, exp(a + b_sign), shrunk to the mean sign
  text       the same on the word pieces of the sentence        both     signs + word pieces
Poisson likelihood because its best answer is the MEAN: the clips as a whole come out as long as real ones, no factor is needed.
usage: clip_length.py <corpus>     -> ratio of the totals, mean absolute error and correlation over the clips of the validation split"""

import json
import sys
from collections import Counter

import numpy as np
import torch
from common import load, split
from scipy.optimize import minimize

from methods.articulator_flow.language import DEFAULT_QWEN_PATH, Qwen3TokenizerAdapter

c = sys.argv[1]
tr = torch.load(f"outputs/chereme_anchor_flow/v20/cache_caget/{c}/train.pt", map_location="cpu", weights_only=True)
f, va = json.load(open(f"outputs/caf_improve/plans/{c}.json")), split(c)
tok = Qwen3TokenizerAdapter(DEFAULT_QWEN_PATH, max_length=128)
real = np.array([len(x) for x in va.targets]) / 4
y = np.array([len(v) for v in tr["y"]], float)
pieces = lambda T: [["w%d" % k for k in tok._tok(t)["input_ids"]] if hasattr(tok, "_tok") else ["w%d" % k for k in tok.encode_batch([t], device="cpu")[0][0].tolist()] for t in T]
S = [[g for g, *_ in f["train"][n]] for n in tr["names"]], f["val"]
W = pieces(tr["texts"]), pieces([x["text"] for x in va.inputs])


def design(docs, vocab):
    r, k, v = [], [], []
    for i, d in enumerate(docs):
        for g, m in Counter(vocab.get(g, 0) for g in d).items():
            r.append(i), k.append(g), v.append(m)
        r.append(i), k.append(len(vocab) + 1), v.append(1)
    return torch.sparse_coo_tensor(torch.tensor([r, k]), torch.tensor(v, dtype=torch.double), (len(docs), len(vocab) + 2)).coalesce()


def fit(D, V, strong):
    """seconds per item = softplus-free: exp(shared + own); total = sum; penalty on `own`"""
    n = D.shape[1]
    t, w = torch.tensor(y), torch.zeros(n + 1, dtype=torch.double)
    w[-1] = np.log(y.sum() / D.sum().item())

    def loss(q):
        q = torch.tensor(q, requires_grad=True)
        p = torch.sparse.mm(D, (q[:-1] + q[-1]).exp()[:, None])[:, 0].clamp_min(1e-3)
        z = (p - t * p.log()).sum() + strong * q[:-1].square().sum()
        z.backward()
        return z.item(), q.grad.numpy()

    q = minimize(loss, w.numpy(), jac=True, method="L-BFGS-B", options=dict(maxiter=300)).x
    return torch.sparse.mm(V, torch.tensor(np.exp(q[:-1] + q[-1]))[:, None])[:, 0].numpy()


def show(name, p, t):
    p = np.clip(np.round(p), 10, 100)
    print(f"{c} {name:16s} total {p.sum() / t.sum():.3f}  mean error {np.abs(p - t).mean() * 4:.1f} frames ({100 * (np.abs(p - t) / t).mean():.1f} %)  correlation {np.corrcoef(p, t)[0, 1]:.3f}", flush=True)


free = load(f"{c}_free")
show("V23", np.array([len(free[i]) / 4 for i in range(len(real))]), real)
show("same for all", np.full(len(real), y.mean()), real)
for name, A in (("signs", S), ("text", W), ("both", [[a + b for a, b in zip(p, q)] for p, q in zip(S, W)])):
    many = Counter(g for d in A[0] for g in set(d))
    vocab = {g: i + 1 for i, g in enumerate(sorted(g for g, m in many.items() if m >= 3))}
    D, V = design(A[0], vocab), design(A[1], vocab)
    for strong in (1, 3, 10):
        show(f"{name}, {strong}", fit(D, V, strong), real)
