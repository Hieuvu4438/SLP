"""Renderings by one network, by the mean of several, or guided away from a weaker one, on one time line; no refiner. (CPU or GPU)

usage: nets_eval.py <corpus> <experiment> <setting> ...
setting = <net>[+<net>...][-<weak net>*<w>][:<lift>][::<label>]      result = mean of the nets + w * (mean - weak net)
net = main (the experiment's own renderer), run=<experiment> (that of another run) or <file in ckpt without .pt>/<step>/<window>, or
several steps joined by & :
<file>/2000&3000&4000/<window> = one network with the mean of these weights
lift = factor for the movement of trunk and arms, or auto<n>: what training clips have more of it, at most <n> times
"""

import logging
import sys
from pathlib import Path

import numpy as np
import torch
from final import Natural, movement, moving
from kit import ROOT, Scorer, fk_model, save, split
from lifting import added, factors
from redecode import config, newest

import methods.plan_render_refine.method as M
from methods.plan_render_refine.renderer import layout, settle
from slp.registry import get_method
from slp.tracking.run import RunContext


def render(self, net, plans, texts, n, who, hp):
    g, p, item = self._fill(plans)
    p, w = item.float(), [a for _, a in who]
    enc, key = [], tuple(texts)
    for name in [*self.use, *([self.weak] if self.weak else [])]:
        if (name, key) not in self.cache:
            r = self.nets[name]
            memory, meaning = self._read(r, texts, [q for q, _ in plans], n)
            H, D = zip(*(r.encode(g, p, item, s, meaning) for s, _ in who))
            self.cache[name, key] = memory, H, sum(a * d.float() for a, d in zip(w, D))
        enc.append(self.cache[name, key])
    ld = sum(z[2] for z in enc[: len(self.use)]) / len(self.use)
    line = layout(ld, item, n, (int(n.max()) + 3) // 4 * 4)
    out = []
    for name, (memory, H, _) in zip([*self.use, self.weak], enc):
        r = self.nets[name]
        out.append([r.split(r(h, *line, s, memory).float()) for h, (s, _) in zip(H, who)])
    Y, C = zip(*(z for o in out[: len(self.use)] for z in o))
    W = [a / len(self.use) for _ in self.use for a in w]
    y = M.restore(list(Y), W, line[3], hp["gain"])
    score = sum(a * k.softmax(-1) for a, k in zip(W, C))
    if self.weak:
        less, few = sum(a * z for a, (z, _) in zip(w, out[-1])), sum(a * k.softmax(-1) for a, (_, k) in zip(w, out[-1]))
        y[..., :133] += self.push * (sum(a * z for a, z in zip(W, Y)) - less)[..., :133]
        score = score + self.push * (score - few)
    x, gone = settle(y, line[3], self.flat, hp["cut"])
    return x + added(y, line[3], self.flat, hp["cut"], hp["lift"]), gone, line, (g, p, item), score.clamp_min(1e-6).log()


def main(c, experiment, *settings):
    out = Path("/dev/shm/nets_eval")
    out.mkdir(exist_ok=True)
    run = newest(experiment)
    m = get_method("plan_render_refine")(config(run), RunContext(out, 0, logging.getLogger("nets")))
    m.load(run / "checkpoints")
    m.nets, m.cache, files = dict(main=m.renderer), {}, {}
    M.Method._render = render
    va, S, fk = split(c), Scorer(c), fk_model("cpu")
    gt = [np.asarray(t, np.float32) for t in va.targets]
    natural, ref = Natural(c, fk, gt), {i: movement(fk, x) for i, x in enumerate(gt)}
    for s in settings:
        s, _, label = s.partition("::")
        body, _, lift = s.partition(":")
        strong, _, weak = body.partition("-")
        m.use, (m.weak, _, w) = strong.split("+"), weak.partition("*")
        m.push = float(w or 0)
        for name in [*m.use, *([m.weak] if m.weak else [])]:
            if name.startswith("run=") and name not in m.nets:
                m.nets[name] = m._network()
                m.nets[name].load_state_dict(torch.load(newest(name[4:]) / "checkpoints" / "model.pt", map_location="cpu", weights_only=False)["renderer"])
                m.nets[name].eval().requires_grad_(False)
            if name not in m.nets:
                f, step, window = name.rsplit("/", 2)
                files.setdefault(f, torch.load(ROOT / "ckpt" / f"{f}.pt", map_location="cpu", weights_only=False))
                net = m._network()
                some = [files[f][int(t), float(window)] for t in step.split("&")]
                net.load_state_dict({k: sum(z[k].float() for z in some) / len(some) if v.is_floating_point() else v for k, v in some[0].items()})
                m.nets[name] = net.eval().requires_grad_(False)
        m.hparams["decode"] |= dict(refine_steps=0, shape=0.7, lift=1)
        if lift.startswith("auto"):
            lift = factors(m, split(c, "train"), [x["text"] for x in va.inputs], float(lift[4:]))
            print("lift", [round(v, 2) for v in lift], flush=True)
        m.hparams["decode"]["lift"] = lift if isinstance(lift, list) else float(lift or 1)
        y = m.predict(va.inputs)
        S(label or s, y)
        save(f"{c}_{label or s}".replace("/", "_"), y)
        print("      ", {k: round(float(v), 3) for k, v in (natural(range(len(y)), y) | moving(fk, dict(enumerate(y)), ref)).items()}, flush=True)


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    torch.set_num_threads(8)
    main(*sys.argv[1:])
