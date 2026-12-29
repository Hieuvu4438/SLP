"""Do the released fits put the hands where the video shows them? (CPU, validation, after watch_videos.py)

For each clip: SMPL-X joints of the fit (own root, own betas) are laid on the image with a similarity (scale, shift) fitted per frame to the
shoulders, ears, eyes and nose found by an outside detector. This is generous to the fit: camera error is removed. Hand errors are then given in
centimetres of the fitted body. The mirror of CSL trimming (the released fits cover part of the video) is found by the best time shift.
usage: place_in_image.py <csl|how2sign> [minimum hand confidence]
"""

import sys as _sys; from pathlib import Path as _Path; _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if p.name == 'src' and (p / '_paths.py').exists()))); import _paths  # noqa: E402,F401
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shape_noise import ROOT, clips, default_hand  # noqa: E402

from slp.evaluation.smplx_fk import SMPLXJoints  # noqa: E402

KEY = ROOT / "outputs/pseudo_gt/keypoints"
# (COCO body index, SMPL-X output joint): nose, eyes, ears, shoulders
ANCHOR = [(0, 55), (1, 57), (2, 56), (3, 59), (4, 58), (5, 16), (6, 17)]
TIPS = [4, 8, 12, 16, 20]


def body(fk, d, betas=None):
    n = len(d["smplx_shape"])
    t = lambda k: torch.as_tensor(np.asarray(d[k]), dtype=torch.float32)  # noqa: E731
    out = [[], [], []]
    with torch.no_grad():
        for s in range(0, n, 128):
            q = slice(s, s + 128)
            m = len(t("smplx_shape")[q])
            b = t("smplx_shape")[q] if betas is None else betas.expand(m, -1)
            o = fk.layer(betas=b, global_orient=t("smplx_root_pose")[q], body_pose=t("smplx_body_pose")[q], left_hand_pose=t("smplx_lhand_pose")[q],
                         right_hand_pose=t("smplx_rhand_pose")[q], jaw_pose=t("smplx_jaw_pose")[q], leye_pose=torch.zeros(m, 3), reye_pose=torch.zeros(m, 3),
                         expression=t("smplx_expr")[q])
            out[0].append(o.joints)
            out[1].append(torch.einsum("jv,tvc->tjc", fk.lreg, o.vertices))
            out[2].append(torch.einsum("jv,tvc->tjc", fk.rreg, o.vertices))
    return [torch.cat(o).numpy() for o in out]


def similarity(P, Q, W):
    """least-squares scale and shift with Q ~ s P + t for every frame; P, Q [T,K,2], W [T,K]"""
    w = W / W.sum(1, keepdims=True)
    mp, mq = (w[..., None] * P).sum(1), (w[..., None] * Q).sum(1)
    p, q = P - mp[:, None], Q - mq[:, None]
    s = (w[..., None] * p * q).sum((1, 2)) / (w[..., None] * p * p).sum((1, 2))
    return s, mq - s[:, None] * mp


def compare(fk, corpus, name, path, least):
    k = np.load(KEY / corpus / f"{name}.npz")
    pts, conf, step = k["points"], k["conf"], int(k["step"])
    d = pickle.load(open(path, "rb"))
    B, L, R = body(fk, d)
    # the detector's hand points run wrist, thumb..little finger, base to tip; so do SOKE's 21 joints
    video, best = np.arange(len(pts)) * step, None
    for shift in [0] if corpus == "how2sign" else range(0, max(1, video[-1] - len(B) + 2)):
        f = video - shift
        ok = (f >= 0) & (f < len(B))
        if ok.sum() < 5:
            continue
        g = f[ok]
        A = [a for a, _ in ANCHOR]
        s, t = similarity(B[g][:, [b for _, b in ANCHOR], :2], pts[ok][:, A], np.maximum(conf[ok][:, A], 1e-3))
        e, use = [], []
        for hand, sl in ((L, slice(91, 112)), (R, slice(112, 133))):
            q = (pts[ok][:, sl] - t[:, None]) / s[:, None, None]  # the detector, in metres of the fitted body
            e.append(np.linalg.norm(q - hand[g][..., :2], axis=-1))
            use.append(conf[ok][:, sl].mean(1))
        e, use = np.stack(e, 1), np.stack(use, 1)
        m = np.median(e[..., 0][use > least]) if (use > least).any() else np.inf
        if best is None or m < best[0]:
            best = (m, shift, g, ok, s, t, e, use)
    if best is None or not np.isfinite(best[0]):
        return None
    _, shift, g, ok, s, t, e, use = best
    q = [(pts[ok][:, sl] - t[:, None]) / s[:, None, None] for sl in (slice(91, 112), slice(112, 133))]
    miss = np.stack([default_hand(np.asarray(d[f"smplx_{z}hand_pose"]))[1][g] for z in "lr"], 1)
    out = []
    for z, H in enumerate((L, R)):
        P, Q = H[g][..., :2], q[z]
        v = np.linalg.norm(np.gradient(Q[:, 0], axis=0), axis=-1) * (30 if corpus == "csl" else 24) / step if len(Q) > 2 else np.zeros(len(Q))
        a, b = P - P[:, :1], Q - Q[:, :1]  # finger layout with the wrist removed
        face = np.linalg.norm(Q[:, TIPS].mean(1) - (pts[ok][:, 0] - t) / s[:, None], axis=-1)
        # signed offset of the finger tips, and the two hands' gap in the image
        out.append(np.stack([np.full(len(g), z), e[:, z, 0], np.linalg.norm(P[:, TIPS] - Q[:, TIPS], axis=-1).mean(1),
                             np.linalg.norm(a[:, TIPS] - b[:, TIPS], axis=-1).mean(1), v, use[:, z], miss[:, z], face], 1))
    gap = np.linalg.norm(q[0][:, 9] - q[1][:, 9], axis=-1), np.linalg.norm(L[g][:, 9, :2] - R[g][:, 9, :2], axis=-1)
    return shift, len(video) * step, len(B), np.concatenate(out), np.stack([*gap, use.min(1)], 1)


def main(corpus, least):
    torch.set_num_threads(8)
    fk, rows, gaps, who = SMPLXJoints("cpu", load_stats=False), [], [], []
    for name, signer, path in clips(corpus):
        if (KEY / corpus / f"{name}.npz").exists():
            r = compare(fk, corpus, name, path, least)
            if r is None:
                continue
            rows.append(r[3])
            gaps.append(r[4])
            who.append((name, signer, r[0], r[1], r[2], np.median(r[3][r[3][:, 5] > least, 2])))
    X, G = np.concatenate(rows), np.concatenate(gaps)
    np.savez(ROOT / f"outputs/pseudo_gt/place_{corpus}.npz", rows=X, gaps=G, clip=np.repeat(np.arange(len(rows)), [len(r) for r in rows]))
    seen = X[:, 5] > least
    print(f"{corpus}: {len(rows)} clips, {len(X)} hands in frames, detector sure of {100 * seen.mean():.0f} %")
    print("time shifts", [w[2] for w in who][:20], "worst clips", sorted([(round(float(w[5]) * 100, 1), w[0]) for w in who])[-4:])
    s = X[seen]
    say = lambda n, m: print(f"  {n:44s} n={m.sum():6d}  wrist {100 * np.median(s[m, 1]):5.2f} / {100 * np.percentile(s[m, 1], 90):5.2f} cm   finger tips {100 * np.median(s[m, 2]):5.2f} / {100 * np.percentile(s[m, 2], 90):5.2f}   tips, wrist removed {100 * np.median(s[m, 3]):5.2f} / {100 * np.percentile(s[m, 3], 90):5.2f}")  # noqa: E731
    print("median / 90th percentile")
    say("all", np.ones(len(s), bool))
    for z, n in enumerate(("left", "right")):
        say(n, s[:, 0] == z)
    cut = np.percentile(s[:, 4], [50, 90])
    say("slow hand (below median speed)", s[:, 4] < cut[0])
    say(f"fast hand (top tenth, > {cut[1]:.2f} m/s)", s[:, 4] > cut[1])
    say("hand near the face (< 12 cm from the nose)", s[:, 7] < 0.12)
    say("default hand pose although a hand is seen", s[:, 6] > 0)
    say("fitted hand", s[:, 6] == 0)
    print(f"  share of frames where the detector sees the hand but the fit holds the default pose: left {100 * s[s[:, 0] == 0, 6].mean():.1f} %, right {100 * s[s[:, 0] == 1, 6].mean():.1f} %")
    g = G[G[:, 2] > least]
    near = g[:, 0] < 0.08
    print(f"  hands within 8 cm in the video ({near.sum()} frames): the fit has them within 8 cm in {100 * (g[near, 1] < 0.08).mean():.0f} %, median gap {100 * np.median(g[near, 1]):.1f} cm against {100 * np.median(g[near, 0]):.1f} cm in the video")


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 3.0)
