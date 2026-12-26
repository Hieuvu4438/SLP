"""The reference motions of validation through the codec and back: the ceiling of everything generated in its latents. (CPU, diagnosis)

usage: through_codec.py <corpus> [clips]     -> outputs/caf_improve/pred/<corpus>_codec.npz
"""

import sys

import kit
import numpy as np
import torch
from common import split

from methods.articulator_flow.infer import Generator

c, many = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 10**9
torch.set_num_threads(10)
g = Generator(f"outputs/caf_improve/ckpt/{c}/residual.pt", device="cpu")
va, out = split(c), {}
ids = list(range(len(va.targets)))
if len(ids) > many:  # the clips that parts.py and meet.py use on How2Sign
    ids = np.sort(np.random.default_rng(0).choice(len(ids), many, False)).tolist()
with torch.no_grad():
    for i in ids:
        x = torch.as_tensor(np.asarray(va.targets[i], np.float32))
        x = x[: len(x) // 4 * 4][None]
        fm = torch.ones(x.shape[:2], dtype=torch.bool)
        tm = fm[:, ::4]
        z = g.codec.encode(x, fm, g.fk)
        z = z[0] if isinstance(z, tuple) else getattr(z, "z", z)
        out[str(i)] = g.codec.decode(z, tm, g.fk).pose_133[0].numpy()
np.savez(f"outputs/caf_improve/pred/{c}_codec.npz", **out)
if len(ids) == len(va.targets):
    print(kit.Scorer(c)("codec", [out[str(i)] for i in ids]))
