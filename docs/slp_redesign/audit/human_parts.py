"""How near does another real signer of the same sentence come, part by part? (CPU, CSL validation)

A ceiling for what a sentence decides: the systems are compared on the clips whose sentence was signed by somebody else too, along
the warping path of the body as in `parts.py`. Intervals: 95 % for system minus other signer, clips drawn again.
usage: human_parts.py <corpus> <system> ...
"""

import sys

import numpy as np
from joblib import Parallel, delayed
from kit import ROOT, split
from parts import clip, outputs

SHOW = [f"{m}_{k}" for m in ("shape_acc", "finger_cm", "palm_deg", "wrist_cm", "zone_acc", "elbow_cm") for k in "RL"] + ["hands_used_acc", "two_hand_rel_cm"]


def main(c, *names):
    sp, book = split(c), np.load(ROOT / "cache" / f"book_{c}.npy")
    outs = {n: outputs(c, n, sp) for n in ("other signer", *names)}
    ids = sorted(set.intersection(*(set(o) for o in outs.values())))
    R = Parallel(n_jobs=8, batch_size=4)(delayed(clip)(sp.targets[i], {n: np.asarray(o[i], np.float32) for n, o in outs.items()}, book) for i in ids)
    draw = np.random.default_rng(0).integers(0, len(ids), (1000, len(ids)))
    print(f"{c}: {len(ids)} clips\n{'':18s}" + "".join(f"{n[:26]:>30s}" for n in outs))
    for m in SHOW:
        z = {n: np.array([r[n][m] for r in R], float) for n in outs}
        mean = lambda a, i=slice(None): a[i, 0].sum() / a[i, 1].sum()
        line = f"{m:18s}{mean(z['other signer']):30.1f}"
        for n in names:
            d = [mean(z[n], i) - mean(z["other signer"], i) for i in draw]
            line += f"{mean(z[n]):10.1f} [{np.quantile(d, .025):+6.1f}, {np.quantile(d, .975):+6.1f}]  "
        print(line)


if __name__ == "__main__":
    main(*sys.argv[1:])
