"""CSL validation only. Fix geometric correspondence to base for all comparisons."""

from pathlib import Path
import json
import numpy as np
from scipy.spatial.distance import cdist
from binding import features, split, ci
from geometry import extract
from slp.evaluation.smplx_fk import SMPLXJoints


def rep(x):
    x = x.numpy()
    x = x[np.linspace(0, len(x) - 1, 48).round().astype(int)]
    w, n = features(x)[:2]
    h = x[:, 12:].reshape(48, 2, 21, 3)
    a = h[:, :, 6::4] - h[:, :, 5::4]
    b = h[:, :, 7::4] - h[:, :, 6::4]
    angle = np.degrees(
        np.arccos(
            (
                (a * b).sum(-1)
                / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)).clip(1e-9)
            ).clip(-1, 1)
        )
    )
    return np.concatenate([w / 0.14, n / 0.85], -1).reshape(48, -1), angle


def main():
    root = Path("outputs/motion_alignment/bind/csl")
    sp = split("csl")
    fk = SMPLXJoints(device="cuda")
    gt = list(map(rep, extract(fk, list(sp.targets))))
    labels = [x["text"].strip() for x in sp.inputs]
    values = {}
    for arm in ["base", "bind", "shift", "self"]:
        with np.load(root / f"{arm}_600_0/val_predictions.npz") as z:
            f = list(map(rep, extract(fk, [z[it["name"]] for it in sp.inputs])))
        if arm == "base":
            mask = np.abs(np.arange(48)[:, None] - np.arange(48)) > 6
            idx = [(cdist(g[0], p[0]) + 1e6 * mask).argmin(1) for g, p in zip(gt, f)]
        values[arm] = np.array(
            [np.abs(g[1] - p[1][k]).mean() for g, p, k in zip(gt, f, idx, strict=True)]
        )
    res = {k: [float(v.mean()), ci(v - values["base"], labels)[0]] for k, v in values.items()}
    print(res)
    (root / "pip.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
