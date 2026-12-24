"""Averaging the signers lowers DTW but also amplitude. Can the average keep one signer's liveliness? (CPU)

All variants use the same plan and time line, and nothing from the reference:
avg      mean over signers of the poses (weights = share of training clips)
gain     avg, then every pose dimension is stretched around the clip mean to the mean amplitude of the single signers
dyn-<s>  clip mean of avg + movement of signer s around their own clip mean
usage: blend.py <corpus> <g2m2 checkpoint>
"""

import sys

import numpy as np
import torch
from g2m import Data
from g2m2 import Net, val_plan
from kit import DEV, ROOT, Scorer, frames, save
from marginal import render


def main(c, name):
    st = torch.load(ROOT / "ckpt" / f"{c}_{name}.pt", weights_only=False, map_location=DEV)
    net = Net(len(st["vocab"]), len(st["signers"]), st["args"]["d"], st["args"]["layers"], False, 0.0).to(DEV).eval()
    net.load_state_dict(st["state"], strict=False)
    data, S, total, plan = Data(c, st["vocab"], st["signers"]), Scorer(c), frames(c), val_plan(c, "mbart")
    V = len(data.signers)
    share = np.array([data.d["signer"].count(k) for k in data.signers], float)
    share /= share.sum()
    f = ROOT / "cache" / f"{c}_{name}_signers.pt"
    if not f.exists():  # every signer on the common time line: weight 1 on the pose, shares on the durations
        X = []
        for k in range(V):
            X.append([x.astype(np.float16) for x in render(net, data, plan, total, np.eye(V + 1)[k].tolist(), ld_weights=np.r_[share, 0].tolist())])
            print("rendered", data.signers[k], flush=True)
        torch.save(X, f)
    X = torch.load(f, weights_only=False)
    n = len(X[0])
    A = [sum(share[k] * X[k][i].astype(np.float32) for k in range(V)) for i in range(n)]
    S("blend_avg", A)
    M = [a.mean(0) for a in A]
    G = []
    for i in range(n):
        one = np.sqrt(sum(share[k] * X[k][i].astype(np.float32).var(0) for k in range(V)))
        G.append(M[i] + (A[i] - M[i]) * np.clip(one / np.maximum(A[i].std(0), 1e-3), 1, 2))
    S("blend_gain", G)
    save(f"{c}_blend_gain", G)
    for k in np.argsort(-share)[:4]:
        D = [M[i] + X[k][i].astype(np.float32) - X[k][i].astype(np.float32).mean(0) for i in range(n)]
        S(f"blend_dyn_{data.signers[k]}", D)
        save(f"{c}_blend_dyn_{data.signers[k]}", D)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
