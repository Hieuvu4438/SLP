"""Does the transport take the short way? The squared length of its way from the estimates to what it makes of them, against the least that any
map could need: the Wasserstein distance between two normal distributions with the means and covariances of the estimates and of real motion
(Gelbrich's lower bound), over windows of some tokens. Per latent number, by stream; the arms at rest and the noise floor are the same for all. (CPU)
usage: way_length.py <corpus> <carried run> [clips]"""

import json
import sys

import numpy as np
import torch
from common import load, split
from scipy.linalg import sqrtm

from methods.articulator_flow.infer import Generator
from methods.articulator_flow.language import sample_smooth_gp_noise
from methods.articulator_flow.transport import carry

NAMES = ("trunk+head", "arms", "left hand", "right hand")


def least(a, b):
    """squared Wasserstein distance of the normal distributions with the moments of the rows of a and b"""
    ca, cb = np.cov(a.T), np.cov(b.T)
    r = np.real(sqrtm(ca))
    return float(((a.mean(0) - b.mean(0)) ** 2).sum() + np.trace(ca) + np.trace(cb) - 2 * np.trace(np.real(sqrtm(r @ cb @ r))))


def windows(clips, w):
    return np.concatenate([np.lib.stride_tricks.sliding_window_view(x, w, 0).reshape(-1, x.shape[1] * w) for x in clips if len(x) >= w])


if __name__ == "__main__":
    c, run, many = sys.argv[1], sys.argv[2], int((sys.argv[3:] or [0])[0])
    torch.manual_seed(0)
    g, va, free = Generator(f"outputs/caf_improve/ckpt/{c}/{run}.pt", "cpu"), split(c), load(f"{c}_free")
    d = torch.load(f"outputs/chereme_anchor_flow/v20/cache_caget/{c}/val.pt", map_location="cpu", weights_only=True)
    real = {n: y for n, y in zip(d["names"], d["y"])}
    plans = json.load(open(f"outputs/caf_improve/plans/{c}.json"))["val"]
    ids = list(range(len(va.inputs)))[: many or None]
    x = g([va.inputs[i] for i in ids], [plans[i] for i in ids], frames=[len(free[i]) for i in ids], sure="signed", latents=True)
    net, start, z, first, spent = g.carrier, [], [], [], []
    seen, ask = [], net.forward
    net.forward = lambda y, t, tok, x0: seen.append((float(t.reshape(-1)[0]), ask(y, t, tok, x0).float())) or seen[-1][1]
    for s in range(0, len(x), 32):
        q = x[s : s + 32]
        n = torch.tensor([len(a) for a in q])
        tok = torch.arange(int(n.max()))[None] < n[:, None]
        a = torch.nn.utils.rnn.pad_sequence([v.float() for v in q], batch_first=True)
        noise, _ = g.start * sample_smooth_gp_noise(a.shape, device="cpu", ell=1.15), seen.clear()
        with torch.no_grad():
            y = carry(net, a, tok, noise)
        # the energy of the flow over its whole time, by the trapezium rule over the points where it was asked; steps of Heun ask at both ends of each
        pairs = [(seen[i], seen[i + 1]) for i in range(0, len(seen) - 1, 2)]
        energy = sum((q[0] - p[0]) * (p[1] ** 2 + q[1] ** 2) / 2 for p, q in pairs) + (1 - seen[-1][0]) * seen[-1][1] ** 2
        spent += [v[:k].numpy() for v, k in zip(energy, n.tolist())]
        first += [v[:k].numpy() for v, k in zip(a + noise, n.tolist())]
        start += [v[:k].numpy() for v, k in zip(a, n.tolist())]
        z += [v[:k].numpy() for v, k in zip(y, n.tolist())]
    true = [np.asarray(real[va.inputs[i]["name"]].float()) for i in ids if va.inputs[i]["name"] in real]
    print(f"{c} {run}: {len(start)} estimates, {len(true)} real clips; squared numbers per latent number")
    way, noisy, energy = np.concatenate([(a - b) ** 2 for a, b in zip(start, z)]), np.concatenate([(a - b) ** 2 for a, b in zip(first, z)]), np.concatenate(spent)
    var = lambda L: np.concatenate(L).var(0)  # noqa: E731
    for k, name in enumerate(NAMES):
        at = slice(32 * k, 32 * k + 32)
        line = f"{name:11s} variance estimate {var(start)[at].mean():.3f} carried {var(z)[at].mean():.3f} real {var(true)[at].mean():.3f} | way {way[:, at].mean():.3f}, from the start with noise {noisy[:, at].mean():.3f}, energy {energy[:, at].mean():.3f} | least"
        for w in (1, 2, 4, 8):
            line += f"  {w} tokens {least(windows([v[:, at] for v in start], w), windows([v[:, at] for v in true], w)) / 32 / w:.3f}"
        line += f" | left to go (4 tokens) {least(windows([v[:, at] for v in z], 4), windows([v[:, at] for v in true], 4)) / 128:.3f}"
        half = np.random.default_rng(0).permutation(len(true))
        line += f" | two halves of the real clips {least(windows([true[i][:, at] for i in half[::2]], 4), windows([true[i][:, at] for i in half[1::2]], 4)) / 128:.3f}"
        print(line, flush=True)
