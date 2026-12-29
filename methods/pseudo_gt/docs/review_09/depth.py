import audit_setup  # noqa: F401
import numpy as np
from clips import OUT, how2sign_signer


from against_two_cameras import names, reference
from audit_v6_full_benchmark import BAD
from audit_ticket4 import extract_detailed_tracks, summarize_tracks
from kin_fuse_v2 import UB_COCO, load_train_rows, UNIT, extract_nlf_ub, smooth_nlf
from collections import Counter, defaultdict
from scipy.stats import spearmanr

tr = load_train_rows(phys_weight=False)
print("train before calibration", len(tr), Counter(r["signer"] for r in tr))
by = defaultdict(set)
for r in tr:
    by[r["signer"]].add(r["video"])
rng = np.random.default_rng(42)
cal = set()
for s, vs in sorted(by.items()):
    if len(vs) >= 4:
        cal.update(rng.choice(sorted(vs), max(1, round(0.1 * len(vs))), replace=False))
train = [r for r in tr if r["video"] not in cal]
print(
    "train, calibration",
    len(train),
    len(tr) - len(train),
    "videos",
    len({r["video"] for r in train}),
    len(cal),
    "frames",
    sum(len(r["x"]) for r in train),
)
clips = [c for c in names() if c["name"] != BAD and how2sign_signer(c["name"]) in (1, 2, 3)]
print(
    "train incl calib vs eval common videos",
    len({r["video"] for r in tr} & {r["signer"] for r in clips}),
)
o = OUT / "observations/how2sign/val"
tags = [
    "NLF",
    "NLF_SG7",
    "kinv2_s0",
    "kinv2_s1",
    "kinv2_s2",
    "kinv2_no_zmean",
    "kinv2_no_nlf",
    "kinv2_shuffled_nlf_shuffled",
    "kinv2_no_phys_w",
    "kinv2_final_s1",
    "kinv2_final_s2",
]
rows = defaultdict(list)
risk = []
for c in clips:
    nm = c["name"]
    file = nm + ".npz"
    k = np.load(o / "points" / file)
    n = len(k["points"])
    nlf = extract_nlf_ub(np.load(o / "body" / file), n)[0]
    for t in tags:
        if t.startswith("NLF"):
            X = (nlf if t == "NLF" else smooth_nlf(nlf, 7)) * UNIT
        else:
            obs = np.load(o / t / file)
            X = obs["points"][:, UB_COCO]
        rr = extract_detailed_tracks(nm, X.astype(float), np.arange(len(X)))[0]
        rows[t].extend(rr)
        if t == "kinv2_no_phys_w":
            # Same camera axes and shoulder-relative coordinates as eval_calib, without GT alignment.
            f, Y, ok = reference(nm)
            pred = X[f] - X[f, :2].mean(1, keepdims=True)
            gt = Y - Y[:, :2].mean(1, keepdims=True)
            for w in [4, 5]:
                good = ok[:, [0, 1, w]].all(1)
                if good.sum() > 24:
                    risk.append(
                        np.column_stack(
                            [
                                abs(pred[good, w] - gt[good, w]),
                                obs["doubt"][f[good], UB_COCO[w]].astype(float),
                            ]
                        )
                    )
for t in tags:
    q = summarize_tracks(rows[t])
    print(t, q["n_tracks"], np.round([q["depth"]["expl"], q["depth"]["r_med"], q["err3d"]], 5))
a = np.vstack(risk)
print("Unaligned shoulder-relative wrist risk, N", len(a))
for i in range(3):
    err, d = a[:, i] * 100, a[:, 3 + i] * 100
    idx = np.argsort(d)
    print(
        "xyz"[i],
        "MAE cm, mean predicted, P(err<=d), rho, MAE quintiles",
        np.round(
            [
                err.mean(),
                d.mean(),
                (err <= d).mean(),
                spearmanr(err, d).statistic,
                *[err[q].mean() for q in np.array_split(idx, 5)],
            ],
            4,
        ),
    )
