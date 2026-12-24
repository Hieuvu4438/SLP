"""Check dominance rate against filtering, edge frames and fitted zero poses."""

from prepare import split, load, HERE
from diagnose import norm, MU, STD
from scipy.ndimage import gaussian_filter1d
import numpy as np
import json


def rates(x, mask):
    w = x[:, 5:7] - x[:, :1]
    out = []
    for sigma in [0, 1, 2, 4]:
        filtered = gaussian_filter1d(w, sigma, axis=0) if sigma else w
        v = norm(np.diff(filtered, axis=0))
        out.append(float(v[:, 0].mean() > v[:, 1].mean()))
        if sigma == 2:
            a, b = v[len(v) // 5 : len(v) - len(v) // 5].mean(0)
            out.extend([float(a > b), float(v[:, 0].mean() > 1.5 * v[:, 1].mean())])
            if mask is not None:
                good = mask[:-1] & mask[1:]
                out.append(
                    float(v[good, 0].mean() > v[good, 1].mean())
                    if good.sum() >= 16
                    else float("nan")
                )
    return out


def main(ds):
    sp = split(ds)
    g, p = load(ds, "gt"), load(ds, "pred")
    bad = [
        ((x[:, 30:120] == (-MU / STD)[30:120]).reshape(len(x), 2, 45).all(2)).any(1)
        for x in sp.targets
    ]
    keep = np.array([not x.any() for x in bad])
    stage = {}
    for arm, z in [("gt", g), ("pred", p)]:
        mat = np.array([rates(x, None) for x in z])
        stage[arm] = dict(
            zip(["s0", "s1", "s2", "central60", "ratio15", "s4"], mat.mean(0).tolist())
        )
        stage[arm]["no_zero_n"] = int(keep.sum())
        stage[arm]["no_zero_s2"] = float(mat[keep, 2].mean()) if keep.any() else None
    return stage


if __name__ == "__main__":
    result = {k: main(k) for k in ["how2sign", "csl", "phoenix"]}
    (HERE / "sensitivity.json").write_text(json.dumps(result, indent=2))
    print(result)
