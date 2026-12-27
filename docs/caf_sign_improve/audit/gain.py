"""How much does it cost to enlarge the movement of trunk and arms of a stored output around the mean posture of every clip? (CPU)
The joint angles are carried on along the shortest rotation away from their mean over the clip, `g` times as far.

usage: gain.py <corpus> <name in pred/> <g>[:<Hz>] ...     g:Hz = only what is slower than so many Hz        writes <name>_gain<g>"""

import sys

import kit
import numpy as np
import torch
from scipy.spatial.transform import Rotation as R

from methods.plan_render_refine.renderer import slower

c, name, *asks = sys.argv[1:]
f = np.load(f"outputs/caf_improve/pred/{c}_{name}.npz")
p, S = [f[str(i)] for i in range(len(f.files))], kit.Scorer(c)


def enlarged(x, g, hz):
    x = kit.angles(S.fk, x)
    y = x.copy()
    for j in range(10):
        q = R.from_rotvec(x[:, 3 * j : 3 * j + 3])
        v = (q.mean().inv() * q).as_rotvec()  # way from the mean of the clip
        w = slower(torch.from_numpy(v[None].astype(np.float32)), torch.ones(1, len(v)), hz)[0].numpy() if hz else v
        y[:, 3 * j : 3 * j + 3] = (q.mean() * R.from_rotvec(v + (g - 1) * w)).as_rotvec()
    return kit.numbers(S.fk, y)


for a in asks:
    g, _, hz = a.partition(":")
    out = [enlarged(x, float(g), float(hz or 0)) for x in p]
    S(f"{name}_gain{a}", out)
    np.savez(f"outputs/caf_improve/pred/{c}_{name}_gain{a.replace(':', '_')}.npz", **{str(i): x for i, x in enumerate(out)})
