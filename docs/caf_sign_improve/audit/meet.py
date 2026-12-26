"""Hands that should meet: how near do they come? (CPU, validation, diagnosis)

For every clip the smallest wrist distance held for 3 frames, as in parts.py (meeting = below 15 cm). Reported on the clips where the
hands meet in the reference and on the others, with a paired bootstrap of the share that meets against the first system.
usage: meet.py <corpus> <output> ...
"""

import sys

import kit
import numpy as np
import torch
from joblib import Parallel, delayed
from parts import outputs

c, names = sys.argv[1], sys.argv[2:]
va = kit.split(c)
ids = list(range(len(va.targets)))
if c == "how2sign":
    ids = np.sort(np.random.default_rng(0).choice(len(ids), 600, False)).tolist()
P = {n: outputs(c, n, va) for n in names}
ids = [i for i in ids if all(i in p for p in P.values())]


@torch.no_grad()
def near(x):
    torch.set_num_threads(1)
    global FK
    if "FK" not in globals():
        FK = kit.fk_model("cpu")
    b = kit.joints(FK, torch.as_tensor(np.asarray(x, np.float32)))[0].numpy()  # the hands are given from their own wrist, so the body has the wrists
    d = np.linalg.norm(b[:, 5] - b[:, 6], axis=-1)
    return 100 * min(max(d[i : i + 3]) for i in range(max(1, len(d) - 2)))


run = lambda z: np.array(Parallel(n_jobs=10, batch_size=8)(delayed(near)(x) for x in z))  # noqa: E731
g = run([va.targets[i] for i in ids])
yes, rng = g < 15, np.random.default_rng(0)
print(f"{c}: {len(ids)} clips, hands meet in {yes.sum()} ({100 * yes.mean():.0f} %); the reference comes to {np.median(g[yes]):.1f} cm there, {np.median(g[~yes]):.1f} cm elsewhere")
first = None
for n in names:
    d = run([P[n][i] for i in ids])
    hit = (d < 15)[yes].astype(float)
    first = hit if first is None else first
    e = hit - first
    s = 100 * rng.choice(e, (4000, len(e))).mean(1)
    print(f"  {n:34s} meets there {100 * hit.mean():5.1f} % ({100 * e.mean():+.1f} [{np.percentile(s, 2.5):+.1f}, {np.percentile(s, 97.5):+.1f}]), elsewhere {100 * (d < 15)[~yes].mean():4.1f} %; nearest there {np.median(d[yes]):.1f} cm, elsewhere {np.median(d[~yes]):.1f} cm; rank correlation with the reference {np.corrcoef(g.argsort().argsort(), d.argsort().argsort())[0, 1]:.2f}; knows (AUC) {(d[yes][:, None] < d[~yes][None]).mean():.2f}; if as many of its clips met as in the reference (below {np.sort(d)[yes.sum()]:.1f} cm): {100 * (d < np.sort(d)[yes.sum()])[yes].mean():.0f} % found", flush=True)
