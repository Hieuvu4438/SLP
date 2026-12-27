"""Give the motions of a system back the spread of real motion, without training anything. (CPU, validation)

The output with the lowest error is an average, so its distribution is too narrow. If motion were Gaussian, the best motions for every
exchange rate between error and closeness to real motion would lie on the straight line from the averaged motion to its optimal
transport onto the distribution of real motion (Freirich et al., arXiv 2107.02555), and that transport would be a linear map:
    T(z) = m_real + A (z - m_made),   A = C_made^-1/2 (C_made^1/2 C_real C_made^1/2)^1/2 C_made^-1/2
Here z are the tokens of the codec (128 numbers, four frames); C_real comes from the training clips, C_made from the motions of the
system for the *other* half of the sentences. Written: z + share * (T(z) - z), decoded, for several shares.
usage: transport.py <corpus> <system as in caf:...> <share> ...   -> outputs/caf_improve/pred/<corpus>_<system>_ot<100 share>.npz, and scores"""

import sys

import numpy as np
import torch
from blur import ROOT, tools
from common import split
from kit import Scorer
from parts import outputs


def root(c, power):
    w, v = torch.linalg.eigh(c)
    return (v * w.clamp_min(1e-6 * w.max()) ** power) @ v.T


def transport(made, real):
    """the optimal map between the Gaussians of two sets of rows"""
    (m, c), (n, d) = ((q.mean(0), torch.cov(q.T)) for q in (made.double(), real.double()))
    up, down = root(c, 0.5), root(c, -0.5)
    a = down @ root(up @ d @ up, 0.5) @ down
    return lambda z: (n + (z.double() - m) @ a).float()


@torch.no_grad()
def encode(codec, scale, fk, xs, size=32):
    out = []
    for s in range(0, len(xs), size):
        part = [torch.as_tensor(np.asarray(x, np.float32)) for x in xs[s : s + size]]
        m = torch.nn.utils.rnn.pad_sequence([torch.ones(len(x), dtype=torch.bool) for x in part], batch_first=True)
        z, tm, _ = codec.encode(torch.nn.utils.rnn.pad_sequence(part, batch_first=True), m, fk)
        z = scale(z, tm)
        out += [v[k] for v, k in zip(z, tm)]
    return out


@torch.no_grad()
def decode(codec, scale, fk, zs, size=32):
    out = []
    for s in range(0, len(zs), size):
        part = zs[s : s + size]
        tm = torch.nn.utils.rnn.pad_sequence([torch.ones(len(z), dtype=torch.bool) for z in part], batch_first=True)
        x = codec.decode(scale.inverse(torch.nn.utils.rnn.pad_sequence(part, batch_first=True), tm), tm, fk).pose_133
        out += [v[: 4 * len(z)].float().numpy() for v, z in zip(x, part)]
    return out


if __name__ == "__main__":
    c, name, *shares = sys.argv[1:]
    torch.set_num_threads(8)
    sp, (codec, scale, fk) = split(c), tools()
    made = outputs(c, name, sp)
    made = [np.asarray(made[i], np.float32) for i in range(len(sp.inputs))]
    z = encode(codec, scale, fk, [x[: len(x) // 4 * 4] for x in made])
    real = torch.cat([v.float() for v in torch.load(ROOT + f"v20/cache_caget/{c}/train.pt", map_location="cpu", weights_only=True)["y"]])
    texts = sorted({q["text"] for q in sp.inputs})
    half = dict(zip(texts, np.random.default_rng(0).permutation(len(texts)) % 2))
    side = np.array([half[q["text"]] for q in sp.inputs])
    maps = [transport(torch.cat([v for v, s in zip(z, side) if s != k]), real) for k in (0, 1)]
    goal = [maps[s](v) for v, s in zip(z, side)]
    all_z = torch.cat(z)
    print(f"spread of the tokens against real ones: made {float((all_z.std(0) / real.std(0)).mean()):.2f}, transported {float((torch.cat(goal).std(0) / real.std(0)).mean()):.2f}", flush=True)
    S = Scorer(c)
    for a in shares:
        x = decode(codec, scale, fk, [v + float(a) * (g - v) for v, g in zip(z, goal)])
        tag = f"{name.removeprefix('caf:')}_ot{round(100 * float(a))}"
        np.savez(f"outputs/caf_improve/pred/{c}_{tag}.npz", **{str(i): v for i, v in enumerate(x)})
        S(tag, x)
