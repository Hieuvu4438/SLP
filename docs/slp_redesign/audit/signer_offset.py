"""Is the cost of choosing one signer a constant pose offset? (CPU)

Renders the predicted plans in the style of one signer, then replaces that signer's mean pose by the mean pose of the
signer-free output. usage: signer_offset.py <corpus> <g2m2 checkpoint> <signer index> [...]
"""

import sys

import numpy as np
import torch
from g2m import Data
from g2m2 import Net, generate, val_plan
from kit import DEV, ROOT, Scorer, frames


def main(c, name, ks):
    st = torch.load(ROOT / "ckpt" / f"{c}_{name}.pt", weights_only=False, map_location=DEV)
    net = Net(len(st["vocab"]), len(st["signers"]), st["args"]["d"], st["args"]["layers"], False, 0.0).to(DEV)
    net.load_state_dict(st["state"], strict=False)
    data, S, total, plan = Data(c, st["vocab"], st["signers"]), Scorer(c), frames(c), val_plan(c, "mbart")
    free = generate(net, data, plan, total)
    m0, sd0 = np.concatenate(free).mean(0), np.concatenate(free).std(0)
    S("offset_free", free)
    for k in ks:
        x = generate(net, data, plan, total, signer=int(k))
        m, sd = np.concatenate(x).mean(0), np.concatenate(x).std(0)
        print(st["signers"][int(k)], "offset body %.2f hands %.2f" % (np.abs(m - m0)[:30].mean(), np.abs(m - m0)[30:120].mean()), "spread ratio %.2f" % np.median(sd / sd0))
        S(f"offset_{k}", x)
        S(f"offset_{k}_moved", [q - m + m0 for q in x])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
