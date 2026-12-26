"""Are there left-handed signers, and how many clips do they sign? (CPU, training clips only)

Share of the movement of the two wrists that the right one makes, by signer. usage: handed.py <corpus> ..."""

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import yaml

from methods.articulator_flow.data import CORPORA
from methods.articulator_flow.plans import signers

for c in sys.argv[1:]:
    t = torch.load(f"outputs/chereme_anchor_flow/v20/cache_caget/{c}/train.pt", map_location="cpu", weights_only=True, mmap=True)
    who = signers(c, t["names"], yaml.safe_load(Path(CORPORA[c][0]).read_text())["data"]["root"])
    from methods.articulator_flow.geometry import unpack_chereme_state
    share = defaultdict(list)
    for i, (x, w) in enumerate(zip(t["state3d"], who, strict=True)):
        q = unpack_chereme_state(x[None].float())
        body = q["body"][0]
        L, R = body[:, 5], body[:, 6]  # joints 20 and 21 of SMPL-X, see UPPER_BODY_IDX
        smooth = lambda x: x.unfold(0, min(7, len(x)), 1).mean(-1)  # without the shaking of the fits
        l, r = smooth(L).diff(dim=0).norm(dim=-1).sum(), smooth(R).diff(dim=0).norm(dim=-1).sum()
        share[w].append((float(r / (l + r).clamp_min(1e-6)), float((R[:, 1] > L[:, 1] + 0.05).float().mean()), float((L[:, 1] > R[:, 1] + 0.05).float().mean())))
    n = sum(map(len, share.values()))
    for w, v in sorted(share.items(), key=lambda z: -len(z[1])):
        v = np.array(v)
        v, up, down = v.T
        print(f"   {c} signer {w:>10s}: {len(v):6d} clips ({100 * len(v) / n:4.1f} %)  right wrist makes {100 * np.median(v):.0f} % of the movement (10-90 %: {100 * np.percentile(v, 10):.0f}-{100 * np.percentile(v, 90):.0f}); left dominant {100 * (v < 0.5).mean():.0f} % of the clips; right wrist 5 cm higher {100 * up.mean():.0f} % of the time, left {100 * down.mean():.0f} %")
