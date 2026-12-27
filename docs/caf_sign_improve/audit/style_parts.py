"""How much of the way a clip is signed does the signer's name tell, and how many numbers describe it? (CPU, training clips)

Of every training clip: the mean pose of trunk + arms over its signing part, and how far and how fast the wrists move. Printed: share of
the variance between clips that the signer explains, and the share kept by the first principal components.
usage: style_parts.py <corpus> ...
"""

import sys

import kit
import numpy as np

from methods.plan_render_refine.clips import signers
from slp.config import load_yaml
from slp.paths import CONFIGS_DIR, PROJECT_ROOT

for c in sys.argv[1:]:
    tr = kit.split(c, "train")
    name = "how2sign_smplx_soke" if c == "how2sign" else f"{c}_smplx"
    root = PROJECT_ROOT / load_yaml(CONFIGS_DIR / "data" / f"{name}.yaml")["data"]["root"]
    who = np.array(signers(c, [x["name"] for x in tr.inputs], root))
    M, A = [], []
    for y in tr.targets:
        y = np.asarray(y, np.float32)[:, :30]
        k = max(1, len(y) // 10)
        z = y[k:-k] if len(y) > 2 * k + 4 else y
        M.append(z.mean(0))
        A.append(np.log(np.r_[z[:, 12:].std(0).mean(), np.abs(np.diff(z[:, 12:], axis=0)).mean()] + 1e-4))
    M, A = np.stack(M), np.stack(A)
    names, count = np.unique(who, return_counts=True)

    def explained(x):
        total = ((x - x.mean(0)) ** 2).sum()
        inside = sum(((x[who == w] - x[who == w].mean(0)) ** 2).sum() for w in names)
        return 1 - inside / total

    v = np.linalg.svd(M - M.mean(0), compute_uv=False) ** 2
    print(f"{c}: {len(M)} clips, {len(names)} signers (largest {count.max() / len(M):.0%}) | signer explains: mean pose {explained(M):.0%}, trunk {explained(M[:, :12]):.0%}, arms {explained(M[:, 12:]):.0%}, "
          f"amplitude {explained(A[:, :1]):.0%}, speed {explained(A[:, 1:]):.0%} | components keep: " + ", ".join(f"{k}: {v[:k].sum() / v.sum():.0%}" for k in (2, 4, 6, 8, 12)), flush=True)
