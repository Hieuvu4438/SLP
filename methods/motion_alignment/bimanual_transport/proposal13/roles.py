"""Full-cohort role metrics, clustered paired CI and exact counterexample at loss input."""

import torch
import numpy as np
import json
import csv
from prepare import load, split, HERE, ROOT
from diagnose import groups, ci
from transport import normalize, gram
from methods.motion_alignment.unipropflow.anti_collapse import (
    _masked_temporal_std,
    _masked_peak90,
    _masked_stroke_energy,
)
from torch.nn.utils.rnn import pad_sequence


def verify(g):
    x = pad_sequence([torch.as_tensor(a, dtype=torch.float64) for a in g], batch_first=True)
    m = torch.arange(x.shape[1])[None] < torch.tensor(list(map(len, g)))[:, None]
    mid = x[:, :, 5:7].mean(2)
    half = (x[:, :, 5] - x[:, :, 6]) * 0.5

    def measurements(delta):
        left, r = mid + delta, mid - delta
        w = torch.stack(
            [left - x[:, :, 0], r - x[:, :, 0], left - r, left - x[:, :, 11], r - x[:, :, 11]], 2
        )
        return torch.stack(
            [
                _masked_temporal_std(w, m),
                _masked_peak90(w, m),
                _masked_stroke_energy(w, m, 1),
                _masked_stroke_energy(w, m, 3),
            ],
            1,
        )

    normal = measurements(half)
    return {
        k: (measurements(v) - normal).abs().max(0).values.tolist()
        for k, v in [("exchange", -half), ("rotate", half.roll(1, -1))]
    }


def main(ds):
    with (ROOT / f"{ds}.csv").open() as f:
        rows = list(csv.DictReader(f))

    def col(k):
        return np.array([float(x[k]) for x in rows])

    labels = groups(ds, split(ds))
    g, p = load(ds, "gt"), load(ds, "pred")
    a, b = [np.stack([normalize(gram(x[:, 5:7] - x[:, :1])) for x in arr]) for arr in [g, p]]
    fg, fp = [(col("Lw_speed_" + s) > col("Rw_speed_" + s)).astype(float) for s in ["g", "p"]]
    vals = dict(
        gt_fast=fg,
        pred_fast=fp,
        delta_fast=fp - fg,
        gt_L_energy=a[:, 0, 0],
        pred_L_energy=b[:, 0, 0],
        gt_cross=a[:, 0, 1],
        pred_cross=b[:, 0, 1],
        gt_energy_fast=a[:, 0, 0] > 0.5,
        pred_energy_fast=b[:, 0, 0] > 0.5,
        gt_close=col("gap_low_g"),
        pred_close=col("gap_low_p"),
        gt_far=col("gap_g"),
        pred_far=col("gap_p"),
        gt_shortfall=col("pred") - col("n"),
    )
    for side in "LR":
        for stat in ["low", "high", "nose", "w_amp", "w_speed", "c_amp", "c_speed"]:
            vals[side + stat + "_delta"] = col(side + stat + "_p") - col(side + stat + "_g")
    data = dict(zip(vals, ci(np.stack(list(vals.values()), axis=1), labels)))
    data["invariance"] = verify(g)
    data["by_GT_speed"] = {}
    for h, mask in [("left", fg == 1), ("right_or_tie", fg == 0)]:
        data["by_GT_speed"][h] = dict(
            n=int(mask.sum()),
            pred_left=float(fp[mask].mean()),
            body_step=float(col("body_step")[mask].mean()),
            L=float(col("Lstep")[mask].mean()),
            R=float(col("Rstep")[mask].mean()),
        )
    data["timing"] = dict(
        r=float(np.corrcoef(col("n"), col("pred"))[0, 1]), over40=int((col("mae") >= 40).sum())
    )
    data["row_ids"] = dict(clip_count=len(g), groups=len(set(labels)))
    print(
        ds,
        data["gt_fast"],
        data["pred_fast"],
        data["gt_L_energy"],
        data["pred_L_energy"],
        data["invariance"],
        flush=True,
    )
    (HERE / f"{ds}_roles.json").write_text(json.dumps(data, indent=2))


if __name__ == "__main__":
    for ds in ["how2sign", "csl", "phoenix"]:
        main(ds)
