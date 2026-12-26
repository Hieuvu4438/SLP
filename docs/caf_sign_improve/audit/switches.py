"""Which parts of V23 matter at inference: switch one off, same lengths, same noise, same checkpoints (validation only).

usage: switches.py <corpus> ...      results are appended to outputs/caf_improve/switches.jsonl
The networks were trained with these parts, so a loss here is an upper bound of what the part contributes.
"""

import json
import sys
from unittest.mock import patch

import kit
import numpy as np
import torch
from common import CKPT, bundle, forced_frames, load, split

import methods.chereme_anchor_flow.method as V

OUT = "outputs/caf_improve/switches.jsonl"


def zeros(shape, *, device, ell=0, generator=None):
    return torch.zeros(shape, device=device)


def white(shape, *, device, ell=0, generator=None):
    return torch.randn(shape, device=device, generator=generator)


def main(c):
    va = split(c)
    free = load(f"{c}_free")
    frames = [len(free[i]) for i in range(len(va.inputs))]
    b = bundle(CKPT[c])
    lpa, prop = b.llm.lpa_in, b.llm.prop_in
    s = kit.Scorer(c)
    first = None

    def run(name, noise=None, lexical=True, feedback=True, uniform=False, **kw):
        nonlocal first
        b.llm.lpa_in, b.llm.prop_in, b.uniform = lpa if lexical else None, prop if feedback else None, uniform
        with forced_frames(b, frames), patch.object(V, "sample_smooth_gp_noise", noise or V.sample_smooth_gp_noise):
            p = b.generate(va.inputs, **kw)
        r = s(f"switch_{name}", p)
        now = {k: np.asarray(v, float) for k, v in s.last.items()}
        first = first or now
        rng = np.random.default_rng(0)
        i = rng.integers(0, len(p), (2000, len(p)))
        for k, v in now.items():  # paired difference to V23 with a 95% interval over clips; signs in points of recall
            d = v - first[k]
            q = d[i].sum(1) / s.n[i].sum(1) * 100 if k in ("judge", "reader") else d[i].mean(1)
            r[f"d_{k}"] = [float(np.quantile(q, z)) for z in (0.025, 0.975)]
        with open(OUT, "a") as f:
            f.write(json.dumps(r) + "\n")

    run("V23")
    run("no_lexical_phase", lexical=False)
    run("no_feedback", feedback=False)
    run("uniform_steps", uniform=True)
    run("zero_noise", noise=zeros)
    run("white_noise", noise=white)
    run("steps_1", ode_steps=1)
    run("steps_3", ode_steps=3)
    run("steps_12", ode_steps=12)
    run("guidance_1.5", cfg_scale=1.5)
    run("bare_3", ode_steps=3, lexical=False, feedback=False, uniform=True, noise=zeros)


if __name__ == "__main__":
    for c in sys.argv[1:]:
        main(c)
