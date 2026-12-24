"""Post-hoc negative controls for exact zero fits and paired dependency estimates."""

import json
import numpy as np
import pickle
from generate_val import DATA, split
from binding import (
    load,
    features,
    gram,
    center,
    ci,
    make_pairs,
    matches,
    held_out_recordings,
    group_key,
    HERE,
    yaml,
    Path,
)
from slp.data.sign_smplx import fps24_indices, madis_crop


def zeros(ds, s):
    masks = []
    for i, path in enumerate(s.targets.files):
        with open(path, "rb") as f:
            item = pickle.load(f)
        z = np.column_stack(
            [
                (np.asarray(item[f"smplx_{side}hand_pose"]).reshape(-1, 45) == 0).all(1)
                for side in ["l", "r"]
            ]
        )
        if ds == "how2sign" and s.targets.fps[i] > 24:
            z = z[fps24_indices(len(z), s.targets.fps[i], "soke")]
        masks.append(z)
    return masks


def score(p, q, mode):
    def sub(x):
        z = np.linspace(0, len(x[0]) - 1, 48).round().astype(int)
        return [v[z, 1:] if mode == "R" else v[z] for v in x[:3]]

    a, b = sub(p), sub(q)
    k, left, h = [
        gram(u, v, s * np.sqrt(u.shape[1] * (15 if j == 2 else 1)))
        for j, (u, v, s) in enumerate(zip(a, b, [0.14, 0.85, 0.025]))
    ]
    k = k * left
    return [
        1000 * (center(k) * center(h)).mean(),
        k.mean(),
        h.mean(),
        (k * h).mean(),
        1000 * (center(k) * center(np.roll(h, 16, axis=1))).mean(),
    ]


def audit(ds):
    sp = split(ds)
    mask = zeros(ds, sp)
    seq = np.concatenate(mask)
    row = dict(
        zero_frames=seq.sum(0).tolist(),
        total=len(seq),
        zero_to_zero=np.sum([np.sum(z[:-1] & z[1:], axis=0) for z in mask], axis=0).tolist(),
    )
    masks = [madis_crop(z) for z in mask]
    if ds == "phoenix":
        return row
    gt = [features(x) for x in load(ds, "GT")]
    assert all(len(x[0]) == len(z) for x, z in zip(gt, masks, strict=True))
    lengths = {i: len(z) for i, z in enumerate(masks)}
    if ds == "csl":
        pairs = make_pairs(split(ds, "train"), sp)
        neg = matches(sp, lengths, pairs)

        def cluster(i):
            return sp.inputs[i]["text"]
    else:
        _, rows, recs, pairs = held_out_recordings(
            yaml.safe_load(Path("configs/data/how2sign_smplx_soke.yaml").read_text())
        )
        neg = {}
        for i, j in pairs:
            pool = [
                k for k in recs[rows[j]["VIDEO_NAME"]] if group_key(rows[k]) != group_key(rows[j])
            ]
            if pool:
                neg[j] = min(
                    pool,
                    key=lambda k: (
                        abs(np.log(lengths[k] / lengths[j])),
                        abs(
                            len(group_key(rows[k])[1].split()) - len(group_key(rows[j])[1].split())
                        ),
                        k,
                    ),
                )
        pairs = [(i, j) for i, j in pairs if j in neg]

        def cluster(i):
            return rows[i]["VIDEO_ID"]

    for mode in ["all", "R", "nozero"]:
        data = gt
        if mode == "nozero":
            data = [[v[~z.any(1)] for v in x] for x, z in zip(gt, masks)]
        ids = [(i, j) for i, j in pairs if min(len(data[r][0]) for r in [i, j, neg[j]]) >= 16]
        groups = [cluster(i) for i, j in ids]
        a = np.array([score(data[i], data[j], mode) for i, j in ids])
        b = np.array([score(data[i], data[neg[j]], mode) for i, j in ids])
        row[mode] = dict(
            n=len(a),
            clusters=len(set(groups)),
            delta=ci(a - b, groups),
            win=ci(a > b, groups),
            paired_vs_rotation=ci(a[:, 0] - a[:, 4], groups)[0],
        )
    return row


out = {ds: audit(ds) for ds in DATA}
(HERE / "stress.json").write_text(json.dumps(out, indent=2))
