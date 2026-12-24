"""Uncropped val fit audit. Compare EXACT repeats to low wrist positions, never diagnose missing data solely from values."""

from generate_val import split, DATA
from geometry import HERE, load
import json
import numpy as np

result = {}
for ds in DATA:
    raw = split(ds).targets
    raw.crop = False
    xs = list(raw)
    cropped = list(split(ds).targets)
    neck = [x[:, 0] for x in load(ds, "GT")]
    joints = load(ds, "GT")
    row = {"frames": sum(map(len, xs))}
    for k, name in enumerate(["L", "R"]):
        s = slice(30 + 45 * k, 75 + 45 * k)
        masks = [(np.diff(x[:, s], axis=0) == 0).all(1) for x in xs]
        m = np.concatenate(masks)
        below = np.concatenate(
            [(x[:, 12 + k * 21, 1] - n[:, 1] < -0.35)[1:] for x, n in zip(joints, neck)]
        )
        rep = np.concatenate([(np.diff(x[:, s], axis=0) == 0).all(1) for x in cropped])
        vals = np.concatenate([x[1:, s] for x in xs])
        _, cnt = np.unique(vals[m], axis=0, return_counts=True)
        run = [max(np.diff(np.where(~np.r_[False, z, False])[0]) - 1) for z in masks]
        row[name] = dict(
            pairs=len(m),
            repeat=int(m.sum()),
            modal_repeat=int(max(cnt, default=0)),
            run_ge8=int((np.array(run) >= 8).sum()),
            static_clip=int(sum(f.all() for f in masks)),
            cropped_low_given_repeat=float(below[rep].mean()),
            cropped_repeat_given_low=float(rep[below].mean()),
            cropped_repeat_given_high=float(rep[~below].mean()),
        )
    result[ds] = row
(HERE / "quality.json").write_text(json.dumps(result, indent=2))
