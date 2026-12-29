from audit_setup import fk
import numpy as np


from scipy.spatial import cKDTree
from eval_sgnify_official_mesh import load_eval_meta, build_central_cache
from audit_v7_master_benchmark import _pred_pkl_dir
from intersection import strict
from collections import defaultdict

meta = load_eval_meta()
cache = build_central_cache(meta)
tags = [
    "soke_repro",
    "signspark_repro",
    "blanc_repro",
    "m3t_repro",
    "keepsign_repro",
    "signgeofit_v5_world",
    "signgeofit_v5_canon",
]


def geometry(v):
    # Cross-hand relation needs no translation or scale fitting. Ground truth is a fitted surface.
    L, R = [v[:, meta[s]] for s in ["lh", "rh"]]
    sep = np.array([cKDTree(left).query(right)[0].min() * 1000 for left, right in zip(L, R)])
    fingers = v[:, [5361, 4933, 5058, 5169, 5286]] - v[:, [8079, 7669, 7794, 7905, 8022]]
    delta = L.mean(1) - R.mean(1)
    return sep, delta, fingers, strict(v)


stats = defaultdict(list)
for sign, cls in meta["sign_cls"].items():
    if cls == "0":
        continue
    i = cache[f"{sign}__idx"]
    gt = np.zeros((len(i), 10475, 3), "f")
    gt[:, meta["ub"]] = cache[f"{sign}__v"]
    gtsep, gtdelta, gtfinger, gtcross = geometry(gt)
    for t in tags:
        sep, delta, fingers, cross = geometry(_pred_pkl_dir(fk, t)(sign, i))
        stats[t].append(
            np.column_stack(
                (
                    gtsep,
                    sep,
                    np.linalg.norm(delta - gtdelta, axis=1) * 1000,
                    np.linalg.norm(fingers - gtfinger, axis=2).mean(1) * 1000,
                    gtcross,
                    cross,
                )
            )
        )
for t in tags:
    a = np.vstack(stats[t])
    if t == tags[0]:
        print(
            "Signs/frames, GT crossing %, GT proximity positives at 5/10/20mm",
            len(stats[t]),
            len(a),
            100 * a[:, 4].mean(),
            [(a[:, 0] < x).sum().item() for x in (5, 10, 20)],
        )
    print(
        t,
        "centroid-vector / paired fingertip-vector error mm, crossing %, F1@5/10/20, P/R@10",
        np.round(
            [
                a[:, 2].mean(),
                a[:, 3].mean(),
                100 * a[:, 5].mean(),
                *[200 * (a[:, :2] < x).all(1).sum() / (a[:, :2] < x).sum() for x in (5, 10, 20)],
                100 * (a[a[:, 1] < 10, 0] < 10).mean(),
                100 * (a[a[:, 0] < 10, 1] < 10).mean(),
            ],
            2,
        ),
    )
rng = np.random.default_rng(209)
weights = rng.multinomial(len(stats[t]), np.ones(len(stats[t])) / len(stats[t]), 10000)


def boot(t):
    n, err, tp, den = (
        weights
        @ np.array(
            [
                [len(a), a[:, 2].sum(), (a[:, :2] < 10).all(1).sum(), (a[:, :2] < 10).sum()]
                for a in stats[t]
            ]
        )
    ).T
    return np.array([err / n, 200 * tp / den])


for t in tags:
    if t != "signgeofit_v5_world":
        print(
            "v5 world minus",
            t,
            "95% CI centroid error (mm) / F1@10 (pp)",
            np.round(
                np.percentile(boot("signgeofit_v5_world") - boot(t), [2.5, 97.5], axis=1).T, 2
            ).tolist(),
        )
