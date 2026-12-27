"""One network from several training runs: the weighted mean of their weights (CPU).

usage: soup.py <corpus> <out> <run>[:share] <run>[:share] [...]     without shares: the plain mean
"""

import sys

import torch

c, out, *runs = sys.argv[1:]
runs, shares = zip(*[(r.split(":") + ["1"])[:2] for r in runs])
shares = [float(w) / sum(map(float, shares)) for w in shares]
S = [torch.load(f"outputs/caf_improve/ckpt/{c}/{r}.pt", map_location="cpu", weights_only=True) for r in runs]
a = S[0]
for s in S[1:]:
    for k in ("names", "phases", "spread", "residual", "surety", "planned"):
        assert a.get(k) == s.get(k), k
    assert a["net"].keys() == s["net"].keys()
far = [sum((s["net"][k].float() - a["net"][k].float()).square().sum() for k in a["net"]) for s in S]
size = sum(v.float().square().sum() for v in a["net"].values())
print("distance to the first run / size of the weights", [round(float((f / size).sqrt()), 4) for f in far], "shares", [round(w, 3) for w in shares])
a["net"] = {k: sum(w * s["net"][k].double() for w, s in zip(shares, S)).to(v.dtype) if v.is_floating_point() else v for k, v in a["net"].items()}
a["args"] = {"soup": " ".join(f"{r}:{w:.3f}" for r, w in zip(runs, shares))}
torch.save(a, f"outputs/caf_improve/ckpt/{c}/{out}.pt")
