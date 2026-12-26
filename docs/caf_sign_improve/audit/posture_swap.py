"""Where does a clear output lose DTW: in the posture of the clip or in the movement? (CPU)

The mean pose over the clip of some joints is taken from another output, the movement around it stays. How2Sign validation, 600 clips.
usage: posture_swap.py <clear output> <calm output> [save]      save: writes the best mix for bt_choice.py as how2sign_bare_mix_<name>.npz
"""

import sys

import kit
import numpy as np
import torch
from parts import outputs

torch.set_num_threads(10)
a, b = sys.argv[1:3]
va, fk = kit.split("how2sign"), kit.fk_model("cpu")
A, B = outputs("how2sign", a, va), outputs("how2sign", b, va)
some = np.random.default_rng(1).permutation(len(va.targets))[:600].tolist()
gt = [np.asarray(va.targets[i], np.float32) for i in some]
print("pose dims", gt[0].shape[1])
UP = list(range(0, 30))  # 10 upper-body joints: spine, collars, neck, head, shoulders, elbows, wrists
J = lambda *q: [3 * j + k for j in q for k in range(3)]  # noqa: E731
sets = {"nothing": [], "trunk, neck, collars": J(0, 1, 2, 3), "+ shoulders": J(0, 1, 2, 3, 4, 5), "+ elbows": J(0, 1, 2, 3, 4, 5, 6, 7), "+ wrists": UP, "all": list(range(133))}


def mix(i, dims):
    x, y = np.asarray(A[i], np.float32).copy(), np.asarray(B[i], np.float32)
    x[:, dims] += y[:, dims].mean(0) - x[:, dims].mean(0)
    return x


with torch.no_grad():
    for n, z in ((a, A), (b, B)):
        p, h = kit.dtw(fk, [np.asarray(z[i], np.float32) for i in some], gt)
        print(f"{n:34s} Body {p.mean():.3f} Hand {h.mean():.3f}", flush=True)
    for n, dims in sets.items():
        p, h = kit.dtw(fk, [mix(i, dims) for i in some], gt)
        print(f"clip mean of {n:21s} Body {p.mean():.3f} Hand {h.mean():.3f}", flush=True)
if len(sys.argv) > 3:
    np.savez(f"outputs/caf_improve/pred/how2sign_bare_mix_{sys.argv[3]}.npz", **{str(i): mix(i, sets[sys.argv[4] if len(sys.argv) > 4 else "+ elbows"]) for i in range(len(va.targets))})
