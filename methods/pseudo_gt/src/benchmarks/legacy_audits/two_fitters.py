"""Noise floor of the reference: two fitting pipelines, one video. (CPU, How2Sign validation)

NSA fits (the How2Sign reference of SOKE, MaDiS, SEEL, SignNMFlow) against the public How2Sign-MV3D fits (AiOS + WiLoR, frontal and side view).
Both are scored with the published metric. MV3D frames are matched to video frames with its own source_frame_index, so clips that MV3D pruned are
compared on the frames both kept.
usage: two_fitters.py [clips]
"""

import sys as _sys; from pathlib import Path as _Path; _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if p.name == 'src' and (p / '_paths.py').exists()))); import _paths  # noqa: E402,F401
import csv
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from second_signer import dtw  # noqa: E402
from shape_noise import D, ROOT, default_hand  # noqa: E402

from slp.data.sign_smplx import feats133, fps24_indices  # noqa: E402
from slp.evaluation.smplx_fk import UPPER_BODY_IDX, SMPLXJoints  # noqa: E402

M = ROOT / "outputs/pseudo_gt/mv3d/val/val"


def as133(z):
    """finger angles are stored relative to the mean hand, as in the SOKE layer (checked: 1.9 cm against 3.1 cm for the flat-hand reading)"""
    p = z["poses"].astype(np.float32)  # root 0, body 1:22, jaw 22, eyes 23:25, left 25:40, right 40:55
    e = z["smplx_expr"][:, :10] if "smplx_expr" in z else np.zeros((len(p), 10), np.float32)
    return np.concatenate([p[:, 12:22].reshape(len(p), 30), p[:, 25:40].reshape(len(p), 45), p[:, 40:55].reshape(len(p), 45), p[:, 22], e], 1)


def parts(fk, x):
    j, l, r = (v.numpy() for v in fk(x, normalised=False))
    b = j[:, UPPER_BODY_IDX]
    return b - b[:, :1], np.concatenate([l - l[:, :1], r - r[:, :1]], 1)


def cost(a, b, mean=False):
    one = np.ones((len(a), a.shape[1]), np.float32), np.ones((len(b), b.shape[1]), np.float32)
    return dtw(a.reshape(len(a), -1).astype(np.float32), b.reshape(len(b), -1).astype(np.float32), *one, 3, mean)


def lag(a, b, src, ok):
    """The two releases cut some clips at different times. Best shift of b's source frames, by the correlation of both wrists' speed-free tracks"""
    best = (-1, 0)
    for sh in range(-int(src[ok].max()), len(a)):
        s = src + sh
        k = ok & (s >= 0) & (s < len(a))
        if k.sum() < max(24, 0.6 * min(ok.sum(), len(a))):
            continue
        x, y = (v - v.mean(0) for v in (a[s[k]], b[k]))
        r = (x * y).sum() / np.sqrt((x * x).sum() * (y * y).sum() + 1e-12)
        best = max(best, (r, sh))
    return best


def main(n):
    torch.set_num_threads(8)
    fk = SMPLXJoints("cpu", load_stats=False)
    rows = list(csv.DictReader(open(D / "How2Sign/val/re_aligned/how2sign_realigned_val_preprocessed_fps.csv", newline="")))
    rng, R, F, tried, late, keep = np.random.default_rng(0), [], [], 0, [], []
    for i in rng.permutation(len(rows)):
        r = rows[i]
        p, m = D / "How2Sign/poses_video_level/val/poses" / f"{r['SENTENCE_NAME']}.pkl", M / (r["SENTENCE_NAME"].replace("-rgb_front", "") + ".npz")
        if not (p.exists() and m.exists()):
            continue
        d, z = pickle.load(open(p, "rb")), np.load(m)
        a, src = feats133(d), z["source_frame_index"].astype(int)
        if abs(float(z["mocap_framerate"]) - float(r["fps"])) > 1:
            continue
        ok = (src >= 0) & ~z["synthetic_bridge_mask"].astype(bool) & ~z["source_padding_mask"].astype(bool)
        if ok.sum() < 24:
            continue
        tried += 1
        A, B = parts(fk, a), parts(fk, as133(z))
        c, sh = lag(A[0][:, 5:7].reshape(len(a), -1), B[0][:, 5:7].reshape(len(src), -1), src, ok)
        late.append(sh)
        if c < 0.9:  # not the same stretch of signing, or one fit is broken: left out, which makes the disagreement look smaller
            continue
        s = src + sh
        k = ok & (s >= 0) & (s < len(a))
        x, y = [v[s[k]] for v in A], [v[k] for v in B]
        seen = np.stack([~default_hand(np.asarray(d[f"smplx_{q}hand_pose"]))[1] for q in "lr"], 1)[s[k]] & z["wilor_hand_valid_mask"][k].astype(bool)
        e = [np.linalg.norm(u - v, axis=-1) for u, v in zip(x, y)]
        q = e[1].reshape(-1, 2, 21).mean(-1)
        f = fps24_indices(int(k.sum()), float(r["fps"]))
        swap = R[-1][-1] if R else None  # another clip of the same length class, as a yardstick
        keep.append((x, y, f))
        R.append([cost(x[0][f], y[0][f]), cost(x[1][f], y[1][f]), len(f), len(a), [x[0][f], x[1][f]]])
        F.append([e[0].mean(), e[0][:, 5:7].mean(), q.mean(), q[seen].mean() if seen.any() else np.nan] + ([np.nan] * 2 if swap is None else [cost(R[-1][-1][j], swap[j], True) for j in (0, 1)]) + [cost(x[j][f], y[j][f], True) for j in (0, 1)])
        if len(R) == n:
            break
    N, F = np.array([q[:4] for q in R]), np.array(F)
    print(f"How2Sign validation: {len(N)} clips fitted by both pipelines and aligned in time (of {tried}; {np.mean(np.abs(late) > 2) * 100:.0f} % of clips were cut at different times)")
    print(f"published DTW-JPE of one reference against the other: Body {N[:, 0].mean():.2f}  Hand {N[:, 1].mean():.2f}, over {N[:, 2].mean():.0f} shared frames (whole clips: {N[:, 3].mean():.0f})")
    print(f"scaled to whole clips                                 Body {(N[:, 0] * N[:, 3] / N[:, 2]).mean():.2f}  Hand {(N[:, 1] * N[:, 3] / N[:, 2]).mean():.2f}")
    print(f"per step of the DTW path: same video, other fitter    Body {100 * F[:, 6].mean():.2f} cm Hand {100 * F[:, 7].mean():.2f} cm;  another sentence, same fitter Body {100 * np.nanmean(F[:, 4]):.2f} cm Hand {100 * np.nanmean(F[:, 5]):.2f} cm")
    print(f"frame by frame: body joints {100 * F[:, 0].mean():.2f} cm, wrists {100 * F[:, 1].mean():.2f} cm, hand joints from the wrist {100 * F[:, 2].mean():.2f} cm, both hands surely seen {100 * np.nanmean(F[:, 3]):.2f} cm")
    # a habit shared by all clips can be learned from the training references; what changes from clip to clip cannot
    bias = [np.concatenate([x[j] - y[j] for x, y, _ in keep]).mean(0) for j in (0, 1)]
    for what, fix in (("as released", lambda x, y, j: y), ("without the constant difference of the two fitters", lambda x, y, j: y + bias[j]), ("without each clip's own constant difference", lambda x, y, j: y + (x - y).mean(0))):
        q = np.array([[cost(x[j][f], fix(x[j], y[j], j)[f], m) for j in (0, 1)] for x, y, f in keep for m in (True,)])
        w = np.array([[cost(x[j][f], fix(x[j], y[j], j)[f]) * 160 / len(f) for j in (0, 1)] for x, y, f in keep])
        print(f"  {what:52s} per step {100 * q[:, 0].mean():.2f} / {100 * q[:, 1].mean():.2f} cm; DTW-JPE for a clip of 160 frames {w[:, 0].mean():.2f} / {w[:, 1].mean():.2f}")
    # where the camera can see (across the image) against where it cannot (towards the camera)
    for what, get in (("wrists from the pelvis", lambda v: v[0][:, 5:7]), ("wrists from the shoulders' middle", lambda v: v[0][:, 5:7] - v[0][:, 1:3].mean(1, keepdims=True)), ("elbows from the shoulders' middle", lambda v: v[0][:, 3:5] - v[0][:, 1:3].mean(1, keepdims=True)), ("finger tips from the wrist", lambda v: v[1][:, [4, 8, 12, 16, 20, 25, 29, 33, 37, 41]])):
        D3 = [get(x) - get(y) for x, y, _ in keep]
        c = np.concatenate([d - d.mean(0) for d in D3])
        a = np.concatenate(D3)
        spread = np.concatenate([get(x) - get(x).mean(0) for x, _, _ in keep])
        rms = lambda v: " / ".join(f"{100 * np.sqrt((v[..., i] ** 2).mean()):.2f}" for i in range(3))  # noqa: E731
        print(f"  {what:36s} difference across, up, depth (root mean square, cm): {rms(a)};  constant part of each clip removed: {rms(c)};  movement itself: {rms(spread)}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 10**9)
