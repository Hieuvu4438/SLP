"""Which part of what a transport adds costs distance? Output = estimate + (carried - estimate) faster than f Hz, one f for trunk and arms,
one for the fingers, one for the face; "x" = nothing of it. (CPU)

usage: bands.py <corpus> <estimate in pred/> <carried in pred/> <arms>/<fingers>/<face> ...      0 = all of it; writes <carried>_b<arms>-<fingers>-<face>"""

import sys

import kit
import numpy as np
import torch

from methods.plan_render_refine.renderer import slower

c, start, end, *asks = sys.argv[1:]
A, B = (np.load(f"outputs/caf_improve/pred/{c}_{n}.npz") for n in (start, end))
PARTS, S = (slice(0, 30), slice(30, 120), slice(120, 133)), kit.Scorer(c)
for q in asks:
    out = []
    for i in range(len(A.files)):
        a, b = A[str(i)], B[str(i)]
        x = a.copy()
        for f, u in zip(q.split("/"), PARTS):
            if f != "x":
                d = (b - a)[None, :, u]
                x[:, u] = b[:, u] if not float(f) else (a[:, u] + (d - slower(torch.from_numpy(d), torch.ones(1, len(a)), float(f)).numpy())[0])
        out.append(x.astype(np.float32))
    name = f"{end}_b{q.replace('/', '-')}"
    S(name, out)
    np.savez(f"outputs/caf_improve/pred/{c}_{name}.npz", **{str(i): x for i, x in enumerate(out)})
