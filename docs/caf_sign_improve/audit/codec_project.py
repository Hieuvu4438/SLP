"""Finished outputs through pilot A's codec and back: do poses outside the learned manifold explain their FGD? (CPU, diagnosis)

usage: codec_project.py <corpus> <name>=<system> ...     systems as in parts.outputs; -> outputs/caf_improve/pred/<corpus>_codec_<name>.npz
The last frame is repeated up to a multiple of 4 frames and cut again, so that every clip keeps its length.
"""

import sys

import numpy as np
import torch
import torch.nn.functional as F
from common import split
from parts import outputs

from methods.articulator_flow.infer import Generator

c = sys.argv[1]
torch.set_num_threads(8)
g, sp = Generator(f"outputs/caf_improve/ckpt/{c}/residual.pt", device="cpu"), split(c)
with torch.no_grad():
    for a in sys.argv[2:]:
        name, _, system = a.partition("=")
        z, out = outputs(c, system, sp), {}
        for i in sorted(z):
            x = torch.as_tensor(np.asarray(z[i], np.float32))[None]
            n = x.shape[1]
            x = F.pad(x.transpose(1, 2), (0, -n % 4), mode="replicate").transpose(1, 2)
            fm = torch.ones(x.shape[:2], dtype=torch.bool)
            y = g.codec.decode(g.codec.encode(x, fm, g.fk)[0], fm[:, ::4], g.fk).pose_133[0, :n].numpy()
            assert y.shape == z[i].shape and np.isfinite(y).all(), (name, i)
            out[str(i)] = y
        np.savez(f"outputs/caf_improve/pred/{c}_codec_{name}.npz", **out)
        print(name, len(out), "mean change of a pose value", round(float(np.mean([np.abs(out[str(i)] - z[i]).mean() for i in z])), 4), flush=True)
