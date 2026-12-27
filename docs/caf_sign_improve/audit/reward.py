"""What do the training loss and the metric reward? (CSL validation, clips whose sentence was signed by somebody else too; CPU)

Each candidate is scored against the reference clip by V23's soft-DTW training loss, its envelope loss and DTW-JPE:
  another real signer of the same sentence; the model; the model with its movement about the clip mean scaled by s.
If the average-like motion scores better than real signing, the loss pays for regression to the mean.
usage: reward.py <output of the model> [clips]
"""

import sys

import kit
import numpy as np
import torch
from parts import outputs
from scipy.spatial.transform import Rotation as R

from methods.chereme_anchor_flow.codec import KinemaCheremeCodec
from methods.chereme_anchor_flow.objectives import chereme_bound_soft_dtw_divergence, full_orientation_envelope_loss

name, n = sys.argv[1], int((sys.argv[2:] + ["200"])[0])
va, fk = kit.split("csl"), kit.fk_model("cpu")
store = torch.load("outputs/chereme_anchor_flow/v20/caget/chereme_codec_caget.pt", map_location="cpu", weights_only=True)
codec = KinemaCheremeCodec(**store["codec_cfg"]).eval()
codec.load_state_dict(store["codec"])
other, model = outputs("csl", "other signer", va), outputs("csl", name, va)
ids = np.random.default_rng(0).permutation(sorted(other))[:n].tolist()


def scaled(x, s):
    z = kit.angles(fk, x)
    for k in range(40):
        q = R.from_rotvec(z[:, 3 * k : 3 * k + 3])
        m = q.mean()
        z[:, 3 * k : 3 * k + 3] = (m * R.from_rotvec(s * (m.inv() * q).as_rotvec())).as_rotvec()
    z[:, 120:] = z[:, 120:].mean(0) + s * (z[:, 120:] - z[:, 120:].mean(0))
    return kit.numbers(fk, z)


@torch.no_grad()
def state(x, t):
    """3D state of every second frame, brought to t frames of the reference as in training (same length for both)"""
    x = torch.from_numpy(np.asarray(x, np.float32))
    x = x[torch.linspace(0, len(x) - 1, t).round().long()][None]
    m = torch.ones(1, t, dtype=torch.bool)
    return {k: v[:, 0::2].float() for k, v in codec.encode(x, m, fk)[2]["state"].items()}


def show(label, p):
    L = []
    for i in ids:
        t = len(va.targets[i]) // 4 * 4
        a, b = state(p[i], t), state(va.targets[i], t)
        m = torch.ones(1, t // 2, dtype=torch.bool)
        o = chereme_bound_soft_dtw_divergence(a, b, m, gamma=0.06, band=18, hold_boost=0.45, part_aux_weight=0.55, body_aux_share=0.66, finger_aux_share=0.16, body_coupled_boost=1.65, idle_arm_weight=0.45, exact_dtw_weight=0.55, length_scale_ref=60.0)
        L.append([float(o["soft_dtw"] + 0.25 * o["dynamics"]), 0.12 * float(full_orientation_envelope_loss(a, b, m, under_weight=0.22)["total"])])
    L = np.array(L)
    b, h = kit.dtw(fk, [np.asarray(p[i], np.float32) for i in ids], [np.asarray(va.targets[i], np.float32) for i in ids])
    print(f"{label:28s} soft-DTW loss {L[:, 0].mean():.3f}  envelope loss (weighted) {L[:, 1].mean():.4f}  sum {L.sum(1).mean():.3f}  Body {b.mean():.3f}  Hand {h.mean():.3f}", flush=True)


show("another real signer", other)
for s in (0.4, 0.6, 0.8, 1.0, 1.15, 1.27, 1.5):
    show(f"model, movement x {s}", {i: scaled(model[i], s) for i in ids})
