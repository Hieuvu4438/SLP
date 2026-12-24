"""Cross-recording and same-frame diagnostics, operating on cached validation FK."""

import json
from pathlib import Path
import numpy as np
import yaml
from scipy.spatial.distance import cdist
from geometry import DATA, CACHE, split, load, HERE, ARMS
from configs.experiments.morae_slp.probe_shared_clock import make_pairs, matches
from configs.experiments.morae_slp.probe_how2sign_clock import (
    held_out_recordings,
    group_key,
    metadata,
)


def features(x):
    hands = x[:, 12:].reshape(-1, 2, 21, 3).astype(float)
    wrist = hands[:, :, 0] - x[:, None, 0]
    normal = np.cross(hands[:, :, 5] - hands[:, :, 0], hands[:, :, 17] - hands[:, :, 0])
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True).clip(1e-8)
    pts = hands[:, :, ::4]
    i, j = np.triu_indices(6, 1)
    shape = np.linalg.norm(pts[:, :, i] - pts[:, :, j], axis=-1)
    sep = np.linalg.norm(pts[:, 0, 1:, None] - pts[:, 1, None, 1:], axis=-1).min((1, 2))
    return wrist, normal, shape, sep


def ci(x, groups):
    """Vectorized paired cluster bootstrap, clip-weighted."""
    x = np.asarray(x, dtype=float).reshape(len(groups), -1)
    _, label = np.unique(groups, return_inverse=True)
    n = 1 + label.max()
    sums = np.zeros((n, x.shape[1]))
    np.add.at(sums, label, x)
    weights = np.random.default_rng(42).multinomial(n, np.full(n, 1 / n), size=4000)
    b = (weights @ sums) / (weights @ np.bincount(label))[:, None]
    return np.stack([x.mean(0), *np.quantile(b, [0.025, 0.975], axis=0)], axis=1).round(7).tolist()


def gram(a, b, scale):
    return np.exp(
        -0.5 * cdist(a.reshape(len(a), -1), b.reshape(len(b), -1), "sqeuclidean") / scale**2
    )


def center(k):
    return k - k.mean(0) - k.mean(1, keepdims=True) + k.mean()


def cov(p, g, scale=1.0):
    # Each sequence sampled on 48 phases. No pairing of their time indices.
    def sub(a):
        return [x[np.linspace(0, len(x) - 1, 48).round().astype(int)] for x in a[:3]]

    a, b = sub(p), sub(g)
    w, o, h = [
        gram(u, v, s * scale * np.sqrt(u.shape[1] * (15 if j == 2 else 1)))
        for j, (u, v, s) in enumerate(zip(a, b, [0.14, 0.85, 0.025]))
    ]
    left, r = [gram(a[0][:, k], b[0][:, k], 0.14 * scale) for k in [0, 1]]
    return (
        np.array([(center(x) * center(y)).mean() for x, y in [(w * o, h), (w, o), (left, r)]])
        * 1000
    )


def cover(p, g, return_detail=False):
    # Local support only. Candidate frames can be reused. Evaluate 25 reference phases.
    ix = np.linspace(0.08, 0.92, 25)
    bins = np.round(ix * (len(g[0]) - 1)).astype(int)
    ok = np.abs(ix[:, None] - np.linspace(0, 1, len(p[0]))[None]) <= 0.12
    w, o, h = [u[bins, None] - v[None] for u, v in zip(g[:3], p[:3])]
    loc = np.linalg.norm(w, axis=-1) / 0.12
    ori = np.linalg.norm(o, axis=-1) / (2 * np.sin(np.pi / 8))
    shp = np.sqrt((h * h).mean(-1)) / 0.025
    rel = np.linalg.norm(w[:, :, 1] - w[:, :, 0], axis=-1) / 0.15
    errors = np.stack([loc.max(2), ori.max(2), shp.max(2), rel], 2)
    errors[~ok] = np.inf
    separate = errors.min(1)
    worst = errors.max(-1)
    same = worst.min(1)
    if return_detail:
        return bins, errors, separate, same

    def lowmask(q):
        return (q[0][:, 0, 1] < -0.35).mean()

    def spread(q):
        return q[0].var(0).sum() ** 0.5

    def var(q):
        return q[2].var(0).mean() ** 0.5

    row = [
        *list((separate <= 1).mean(0)),
        (separate.max(-1) <= 1).mean(),
        (same <= 1).mean(),
        (same <= 0.8).mean(),
        (same <= 1.25).mean(),
        same.mean(),
        lowmask(p),
        (p[3] < 0.06).mean(),
        spread(p),
        var(p),
    ]
    for hand in (0, 1):
        row.append(
            (ok & (loc[:, :, hand] <= 1) & (ori[:, :, hand] <= 1) & (shp[:, :, hand] <= 1))
            .any(1)
            .mean()
        )
    return np.array(row)


def repeats(ds, sp, sets):
    gt = sets["GT"]
    size = {i: len(x[0]) for i, x in enumerate(gt)}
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
    for scale in [0.7, 1.0, 1.4]:

        def measure(arm, neg=False):
            return np.stack(
                [cov(sets[arm][decoy[j] if neg else j], gt[i], scale) for i, j in pairs]
            )

        good, bad = measure("GT"), measure("GT", True)
        row = dict(
            real=good.mean(0).tolist(),
            decoy=bad.mean(0).tolist(),
            difference=ci(good - bad, groups),
            win=ci(good > bad, groups),
        )
        if scale == 1.0:
            for arm in ("A4", "P5", "B", "B_freeze", "GT_delay"):
                pos, neg = measure(arm), measure(arm, True)
                row[arm] = dict(
                    raw=pos.mean(0).tolist(),
                    delta=ci(pos - neg, groups),
                    vs_real=ci(pos - good, groups),
                )
            for arm in ("GT", "B", "P5"):
                for neg in (True, False):
                    x = np.stack(
                        [cover(sets[arm][decoy[j] if neg else j], gt[i]) for i, j in pairs]
                    )
                    row[f"{arm}_cover_{'neg' if neg else 'pos'}"] = x.mean(0).tolist()
        out[str(scale)] = row
    return out


def audit(ds):
    s = split(ds)
    ids = [i["name"] for i in s.inputs]
    texts = [i["text"].strip() for i in s.inputs]
    train = split(ds, "train")
    tt = [i["text"].strip() for i in train.inputs]
    tr = set(tt)
    groups = texts if ds == "csl" else [i.rsplit("-", 1)[0] for i in ids]
    if ds == "how2sign":
        meta = metadata(Path("data/processed/madis/How2Sign"), "val")
        groups = [meta[i]["VIDEO_ID"] for i in ids]
    raw = s.targets
    from copy import copy

    uncropped = copy(raw)
    uncropped.crop = False
    sizes = np.array([len(x) for x in uncropped])
    arrays = list(raw)

    def dup(a):
        return int(sum((np.diff(x[:, a], axis=0) == 0).all(1).sum() for x in arrays))

    info = dict(
        n=len(s.inputs),
        n_clusters=len(set(groups)),
        train=len(tt),
        unique_train=len(tr),
        unique_val=len(set(texts)),
        val_seen_text=sum(t in tr for t in texts),
        short=int((sizes < 40).sum()),
        long=int((sizes > 400).sum()),
        transitions=sum(len(x) - 1 for x in arrays),
        exact_repeat=[
            dup(a) for a in (slice(None), slice(30, 75), slice(75, 120), slice(120, 133))
        ],
    )
    score = json.loads((CACHE / f"control_{ds}/siclip.json").read_text())
    b = score["batch_size"]
    upper = sum(len(set(texts[i : i + b])) for i in range(0, len(texts), b)) / len(texts)
    info.update(batch=b, unique_text_fraction_by_batch=upper)
    hit = {k: (np.array(v["ranks_zero_based"]) == 0) * 100.0 for k, v in score["scores"].items()}
    info["R1_pp_delta"] = {
        a: ci(h - hit[a.split("_")[0]], np.arange(len(ids)) // b)[0] for a, h in hit.items()
    }
    feat = {arm: [features(x) for x in load(ds, arm)] for arm in ARMS}
    tab = {}
    for arm, X in feat.items():
        arr = np.stack([cover(p, g) for p, g in zip(X, feat["GT"], strict=True)])
        assert np.allclose(arr[:, :8], 1) if arm == "GT" else True
        if arm != "GT":
            jpe = np.load(CACHE / f"{ds}_{arm}_jpe.npy")
            arr = np.c_[arr, jpe]
            if arm == "B":
                base = arr
        row = dict(mean=arr.mean(0).tolist())
        if arm not in ["GT", "B"]:
            row.update(vs_B=ci(arr - base, groups))
        tab[arm] = row
        np.save(CACHE / f"{ds}_{arm}_audit.npy", arr)
    info["arms"] = tab
    if ds != "phoenix":
        info["repeats"] = repeats(ds, s, feat)
    return info


if __name__ == "__main__":
    for ds in DATA:
        d = audit(ds)
        (HERE / f"{ds}.json").write_text(json.dumps(d, indent=2))
        print(ds, d["arms"]["B"]["mean"], flush=True)
