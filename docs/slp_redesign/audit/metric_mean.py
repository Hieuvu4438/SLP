"""Mean of the signers in joint angles or in joint positions? (CPU or GPU, validation, no refiner)

angles    what the method does: weighted mean of the pose vectors
points    weighted mean of the joint positions themselves: not a skeleton any more, a bound for the next line
fitted    the pose of trunk and arms whose joints are nearest to `points` (gradient steps from `angles`)
All without the stretching to a single signer's amplitude (gain 0) unless --gain is given.
usage: metric_mean.py <corpus> <experiment> [--gain] [steps]
"""

import logging
import sys
from pathlib import Path

import numpy as np
import torch
from kit import Scorer, save, split
from redecode import config, newest

import methods.plan_render_refine.method as M
from slp.evaluation.metrics import dtw_cost
from slp.registry import get_method
from slp.tracking.run import RunContext


def cost(a, b):
    return torch.cdist(a.transpose(0, 1).double(), b.transpose(0, 1).double()).mean(0).cpu().numpy()


def score(P, G):
    """Body and Hand from joints, as kit.dtw"""
    r = [[dtw_cost(cost(b, d))[0], np.mean([dtw_cost(cost(h[:, k], g[:, k]))[0] for k in (0, 1)])] for (b, h), (d, g) in zip(P, G)]
    return np.mean(r, 0).round(3)


def main(c, experiment, gain=0.0, steps=60):
    out = Path("/dev/shm/redecode")
    out.mkdir(exist_ok=True)
    run = newest(experiment)
    cfg = config(run)
    cfg["method"]["decode"] |= dict(refine_steps=0, gain=gain)
    m = get_method("plan_render_refine")(cfg, RunContext(out, 0, logging.getLogger("metric_mean")))
    m.load(run / "checkpoints")
    va, S, plain, kept = split(c), Scorer(c), M.restore, []

    def restore(outputs, weights, mask, g):
        y = plain(outputs, weights, mask, g)
        w = torch.tensor(weights, device=y.device)
        with torch.no_grad():
            J = [m._joints(v[..., :133].float()) for v in outputs]  # the pose while signing; rest is decided later and alike
            body, hands = (sum(a * j[k] for a, j in zip(w, J)) for k in (0, 1))
        now = [v.detach() for v in m._joints(y[..., :133].float())]
        d = torch.zeros_like(y[..., :30], requires_grad=True)
        with torch.enable_grad():
            opt = torch.optim.Adam([d], lr=0.02)
            for _ in range(steps):
                b, h = m._joints(torch.cat((y[..., :30] + d, y[..., 30:133]), -1).float())
                e = ((b - body) ** 2).sum(-1).mean(-1) * 100 + ((h - hands) ** 2).sum(-1).mean((-1, -2)) * 100 + 1e-3 * (d**2).mean(-1)
                opt.zero_grad()
                (e * mask).sum().backward()
                opt.step()
        n = mask.sum(1).tolist()
        kept.extend([[tuple(v[b, : n[b]] for v in q) for q in (now, (body, hands))] for b in range(len(n))])
        z = y.clone()
        z[..., :30] = y[..., :30] + d.detach()
        return z if main.fit else y

    M.restore = restore
    for main.fit in (False, True):
        kept.clear()
        y = m.predict([va.inputs[i] for i in range(len(va.inputs))])
        if not main.fit:  # the arms that rest are not lowered here, in neither row
            order = np.argsort([len(x) for x in y])  # as in _generate
            G = [tuple(v.float() for v in m._joints(torch.as_tensor(np.asarray(va.targets[i], np.float32), device=m.dev))) for i in order]
            assert [len(b) for (b, _), _ in kept] == [len(y[i]) for i in order]
            for name, k in (("angles", 0), ("points", 1)):
                print(f"signing pose only, mean of {name}: Body, Hand", score([q[k] for q in kept], G), flush=True)
        tag = f"{experiment} mean of {'fitted' if main.fit else 'angles'}, gain {gain:g}"
        S(tag, y)
        save(f"{c}_{tag}", y)


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    torch.set_num_threads(8)
    main(*[a for a in sys.argv[1:3]], gain=float("--gain" in sys.argv), steps=next((int(a) for a in sys.argv[3:] if a.isdigit()), 60))
