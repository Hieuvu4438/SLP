"""Cross-recording specificity. Same cohorts as Proposal 12."""

import torch
import json
import yaml
import numpy as np
from pathlib import Path
from torch.nn.utils.rnn import pad_sequence
from prepare import load, split, HERE
from binding import ci, make_pairs, matches, held_out_recordings, group_key
from pair_loss import signature


def signals(xs):
    res = []
    for i in range(0, len(xs), 64):
        batch = xs[i : i + 64]
        w = pad_sequence(
            [torch.tensor(x[:, 5:7] - x[:, :1], dtype=torch.float64) for x in batch],
            batch_first=True,
        )
        w = w.reshape(len(batch), -1, 2, 2, 3).mean(2)
        m = torch.arange(w.shape[1])[None] < torch.tensor([len(x) // 2 for x in batch])[:, None]
        res.append(torch.stack([signature(w, m, k)[0] for k in (1, 3)], 1).numpy())
    return np.concatenate(res)


def run(ds):
    sp = split(ds)
    gt = load(ds, "gt")
    size = {i: len(x) for i, x in enumerate(gt)}
    if ds == "csl":
        pairs = make_pairs(split(ds, "train"), sp)
        decoy = matches(sp, size, pairs)
        groups = [sp.inputs[i]["text"] for i, j in pairs]
    else:
        _, rows, recs, pairs = held_out_recordings(
            yaml.safe_load(Path("configs/data/how2sign_smplx_soke.yaml").read_text())
        )
        decoy = {}
        for i, j in pairs:
            pool = [
                k for k in recs[rows[j]["VIDEO_NAME"]] if group_key(rows[k]) != group_key(rows[j])
            ]
            if pool:
                decoy[j] = min(
                    pool,
                    key=lambda k: (
                        abs(np.log(size[k] / size[j])),
                        abs(
                            len(group_key(rows[k])[1].split()) - len(group_key(rows[j])[1].split())
                        ),
                        k,
                    ),
                )
        pairs = [(i, j) for i, j in pairs if j in decoy]
        groups = [rows[i]["VIDEO_ID"] for i, j in pairs]
    out = dict(n=len(pairs), clusters=len(set(groups)))

    g = signals(gt)
    i, j = np.array(pairs).T
    other = np.array([decoy[k] for k in j])
    for name, arr in [("GT", g), ("bind", signals(load(ds, "pred")))]:
        r = {}
        for label, ix in [
            ("all", [0, 1, 2]),
            ("amount", [0]),
            ("side", [1]),
            ("sync", [2]),
            ("side_sync", [1, 2]),
        ]:

            def loss(q):
                return np.mean((g[i][..., ix] - arr[q][..., ix]) ** 2, (1, 2, 3))

            a, b = loss(j), loss(other)
            r[label] = dict(win=ci(a < b, groups)[0], gain=ci(b - a, groups)[0])
        out[name] = r
    return out


if __name__ == "__main__":
    x = {ds: run(ds) for ds in ["csl", "how2sign"]}
    (HERE / "replicas.json").write_text(json.dumps(x, indent=2))
    for ds, r in x.items():
        for arm in ["GT", "bind"]:
            print(ds, arm, [(k, round(row["win"][0], 3), row["gain"]) for k, row in r[arm].items()])
