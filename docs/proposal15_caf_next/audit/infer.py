"""Extra V23 generations: train clips, eight draws, fewer solver steps, and the Stage-2 parent."""

import collections

import numpy as np
import torch
from common import CKPT, NAMES, S2B, bundle, forced_frames, load, save, split


@torch.no_grad()
def main():
    torch.set_num_threads(3)
    torch.cuda.set_per_process_memory_fraction(0.20)
    for c in NAMES:
        b = bundle(CKPT[c])
        tr = split(c, "train")
        # One clip per distinct sentence, preferring repeated sentences on CSL
        groups = collections.defaultdict(list)
        for i, x in enumerate(tr.inputs):
            groups[x["text"]].append(i)
        rng = np.random.default_rng(15)
        keys = sorted(k for k, v in groups.items() if c != "csl" or len(v) >= 3)
        keys = [keys[i] for i in rng.permutation(len(keys))[:300]]
        idx = [groups[k][0] for k in keys]
        save(f"{c}_train300", idx, b.generate([tr.inputs[i] for i in idx]))

        va = split(c)
        free = load(f"{c}_free")
        sub = np.linspace(0, len(va.inputs) - 1, 150, dtype=int)
        items, frames = [va.inputs[i] for i in sub], [len(free[i]) for i in sub]
        for d in range(8):
            with forced_frames(b, frames):
                save(f"{c}_draw{d}", sub, b.generate(items, draw=d))
        for k in (1, 2, 3):
            with forced_frames(b, frames):
                save(f"{c}_ode{k}", sub, b.generate(items, ode_steps=k))
        del b
        torch.cuda.empty_cache()
    b = bundle(S2B)
    for c in NAMES:
        va, tr = split(c), split(c, "train")
        free, t300 = load(f"{c}_free"), load(f"{c}_train300")
        sub = np.linspace(0, len(va.inputs) - 1, 150, dtype=int)
        for d in range(2):
            with forced_frames(b, [len(free[i]) for i in sub]):
                save(f"{c}_s2draw{d}", sub, b.generate([va.inputs[i] for i in sub], draw=d))
        with forced_frames(b, [len(x) for x in t300.values()]):
            save(f"{c}_s2train300", list(t300), b.generate([tr.inputs[i] for i in t300]))


if __name__ == "__main__":
    main()
