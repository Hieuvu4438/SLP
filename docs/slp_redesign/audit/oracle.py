"""What each piece of unknown information costs: the sign plan, the signer, the clip's constant pose. (CPU, validation)

These are oracles for the diagnosis only: a text-only system knows none of them.
usage: oracle.py <corpus> <g2m2 checkpoint>
"""

import sys

import torch
from g2m import Data
from g2m2 import Net, generate, val_plan
from kit import DEV, ROOT, Scorer, frames, pack, save
from signer_text import val_signers


def per_signer(f, sig, n):
    """f(ids, signer index) called once per signer, results put back in clip order"""
    out = [None] * n
    for k in sorted(set(sig)):
        ids = [i for i in range(n) if sig[i] == k]
        for i, x in zip(ids, f(ids, k)):
            out[i] = x
    return out


def main(c, name):
    st = torch.load(ROOT / "ckpt" / f"{c}_{name}.pt", weights_only=False, map_location=DEV)
    net = Net(len(st["vocab"]), len(st["signers"]), st["args"]["d"], st["args"]["layers"], False, 0.0).to(DEV)
    net.load_state_dict(st["state"], strict=False)
    data, S, total = Data(c, st["vocab"], st["signers"]), Scorer(c), frames(c)
    va = pack(c, "val")
    norm = {str(k).lstrip("0") or "0": i for i, k in enumerate(st["signers"])}
    sig = [data.si.get(k, norm.get(str(k).lstrip("0") or "0", len(st["signers"]))) for k in val_signers(c, va["names"])]
    plans = {"pred": val_plan(c, "mbart"), "gt": [(g, None) for g in va["gloss"]]}
    for p, plan in plans.items():
        S(f"oracle_{name}_{p}", generate(net, data, plan, total))
        x = per_signer(lambda ids, k: generate(net, data, [plan[i] for i in ids], [total[i] for i in ids], signer=int(k)), sig, len(plan))
        S(f"oracle_{name}_{p}_signer", x)
        save(f"{c}_oracle_{name}_{p}_signer", x)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
