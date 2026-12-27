"""What does changing the speed of a training clip by interpolating its latents do to the target? (CPU, training clips)

V23's batches stretch every clip by up to 8 % (methods/articulator_flow/data.py): the latents of neighbouring tokens are mixed. Printed:
spread of the mixed latents around the clip mean against the true ones, by stream; how far a mixed latent is from the true ones around it;
and how well a small network tells the decoded mixed latents from the decoded true ones (see natural.py; 50 = not at all).
Control: the same clips stretched as poses, then encoded.
usage: blur.py <corpus> <clips>"""

import sys

import numpy as np
import torch
from joblib import Parallel, delayed
from natural import PART, frames, told_apart, windows

from methods.articulator_flow.codec import KinemaCheremeCodec, LatentStandardizer
from methods.articulator_flow.data import _resample_seq_1d
from methods.articulator_flow.geometry import KinemaSMPLX

ROOT = "outputs/chereme_anchor_flow/"


def tools():
    store = torch.load(ROOT + "v20/caget/chereme_codec_caget.pt", map_location="cpu", weights_only=True)
    codec = KinemaCheremeCodec(**store["codec_cfg"]).eval().requires_grad_(False)
    codec.load_state_dict(store["codec"])
    scale = LatentStandardizer(dim=codec.latent_dim).eval()
    scale.load_state_dict(store["standardizer"])
    return codec, scale, KinemaSMPLX().eval()


if __name__ == "__main__":
    c, many = sys.argv[1], int(sys.argv[2])
    torch.set_num_threads(8)
    codec, scale, fk = tools()
    z = torch.load(ROOT + f"v20/cache_caget/{c}/train.pt", map_location="cpu", weights_only=True)
    rng = np.random.default_rng(0)
    ids = sorted(rng.choice([i for i, y in enumerate(z["y"]) if len(y) >= 12], many, replace=False).tolist())
    y = [z["y"][i].float() for i in ids]
    n = [max(10, min(100, round(len(v) * float(rng.uniform(0.92, 1.08))))) for v in y]
    mixed = [_resample_seq_1d(v, k) for v, k in zip(y, n)]
    print(f"{c}, {many} clips: {100 * np.mean([len(a) == len(b) for a, b in zip(y, mixed)]):.0f} % keep their length")
    d = np.cumsum([0, *codec.latent_dims])
    for k, name in enumerate(("body and face", "wrists", "left hand", "right hand")):
        s = slice(d[k], d[k + 1])
        spread = lambda v: float((v[:, s] - v[:, s].mean(0)).square().mean())  # noqa: E731
        near = np.concatenate([(v[1:, s] * v[:-1, s]).mean(1) / v[:, s].square().mean() for v in y])
        print(f"  {name:14s} spread {np.mean([spread(v) for v in mixed]) / np.mean([spread(v) for v in y]):.3f} of the true one; neighbours correlate by {near.mean():.2f}")

    @torch.no_grad()
    def show(vs):
        out = []
        for v in vs:
            m = torch.ones(1, len(v), dtype=torch.bool)
            out.append(codec.decode(scale.inverse(v[None], m), m, fk).pose_133[0].numpy())
        return out

    real, made = show(y), show(mixed)
    groups = [int(g) for g in rng.integers(10, size=many)]
    R, M = (Parallel(8)(delayed(frames)(x) for x in q) for q in (real, made))
    print("  told from the decoded true latents (AUC, %):", flush=True)
    for look in ("all", "movement", "slow", "fast", "poses", *PART):
        print(f"    {look:9s}{np.mean([told_apart([windows(v, look) for v in R], [windows(v, look) for v in M], groups, s) for s in (0, 1)]):6.1f}", flush=True)
