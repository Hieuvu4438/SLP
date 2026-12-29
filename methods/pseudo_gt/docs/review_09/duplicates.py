"""Sensitivity of every H2S family to the two same-view validation pairs."""

import audit_setup
import numpy as np
import pickle
import cv2
from how2sign import (
    names,
    how2sign_signer,
    OUT,
    body,
    extract_detailed_tracks,
    SMPLX,
    compare,
    proximity,
    reference,
)
from audit_ticket4 import summarize_tracks
from intersection import strict, run_smplx_verts

fk = audit_setup.fk
clips = [c for c in names() if how2sign_signer(c["name"]) in (1, 2, 3)]


def equal_points(c):
    p = c["name"] + ".npz"
    k, q = [
        np.load(OUT / "observations" / v / "val/points" / p)["points"]
        for v in ["how2sign", "how2sign_side"]
    ]
    return np.array_equal(k, q)


bad = [c for c in clips if equal_points(c)]
for c in bad:
    nm = c["name"]
    files = [c["video"], OUT / "h2s_side/clips" / (nm.replace("rgb_front", "rgb_side") + ".mp4")]
    cams = [cv2.VideoCapture(str(f)) for f in files]
    diffs = []
    while True:
        a, b = [v.read()[1] for v in cams]
        if a is None or b is None:
            break
        diffs.append(float(cv2.absdiff(a, b).mean()))
    print(
        nm,
        "frame count",
        *[int(v.get(cv2.CAP_PROP_FRAME_COUNT)) for v in cams],
        "max per-frame mean absolute RGB delta",
        max(diffs),
    )
    for v in cams:
        v.release()
    x = body(fk, pickle.loads(c["fit"].read_bytes()))
    X = x[0][:, SMPLX].astype(float)
    rr, stats = extract_detailed_tracks(nm, X, np.arange(len(X)))
    print(
        stats,
        "wrists",
        [(r["side"], r["n_frames"]) for r in rr if r["part"] == "wrist"],
        "hands",
        [(r[0], len(r[1])) for r in compare(nm, np.stack(x[1:], 1), np.arange(len(X)))],
    )
    f, Y, ok = reference(nm)
    print(
        "valid contact candidates face/HH",
        *[
            int(np.sum(ok[:, i] & ok[:, j] & (np.linalg.norm(Y[:, i] - Y[:, j], axis=1) < d)))
            for i, j, d in [(4, 6, 0.18), (5, 6, 0.18), (4, 5, 0.15)]
        ],
        "jitter",
        ok[:, [0, 1, 4, 5]].all(1).sum() > 24,
    )
excluded = {c["name"] for c in bad}
keep = [c for c in clips if c["name"] not in excluded]
print("original", len(clips), "clean", len(keep), "source videos", len({c["signer"] for c in keep}))
assert len(keep) == 83
tags = [
    "NSA",
    "signspark_repro",
    "blanc_repro",
    "m3t_repro",
    "keepsign_repro",
    "ours_v4",
    "signgeofit_v5",
]
for tag in tags:
    rows = []
    for c in keep:
        nm = c["name"]
        d = pickle.loads(
            (
                c["fit"] if tag == "NSA" else OUT / "poses" / tag / "how2sign/val" / f"{nm}.pkl"
            ).read_bytes()
        )
        X = body(fk, d)[0][:, SMPLX].astype(float)
        rows += extract_detailed_tracks(nm, X, np.arange(len(X)))[0]
    q = summarize_tracks(rows)
    r = summarize_tracks([row for row in rows if row["side"] == "right_far"])
    print(
        tag,
        "Nclip Ntracks Nsamples expl explR wrist3D",
        q["n_clips"],
        q["n_tracks"],
        q["n_frames"],
        q["depth"]["expl"],
        r["depth"]["expl"],
        q["err3d"],
    )
    nm = next(n for n in excluded if "_14-" in n)
    c = next(c for c in bad if c["name"] == nm)
    d = pickle.loads(
        (
            c["fit"] if tag == "NSA" else OUT / "poses" / tag / "how2sign/val" / f"{nm}.pkl"
        ).read_bytes()
    )
    V = run_smplx_verts(
        fk,
        *[
            np.asarray(d["smplx_" + k][::4], np.float32)
            for k in (
                "root_pose",
                "body_pose",
                "lhand_pose",
                "rhand_pose",
                "jaw_pose",
                "expr",
                "shape",
            )
        ],
    )
    print(
        "subtract from 84-frame statistics",
        len(V),
        "proxy",
        proximity(d).sum(0),
        "strict",
        strict(V).sum(),
    )
