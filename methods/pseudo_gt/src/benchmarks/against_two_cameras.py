"""How good is a 3D pose of real signing? Judged by the two-camera skeleton (two_camera.py), in centimetres and per axis. (CPU, validation)

Every clip gets one rotation, scale and shift (the pose is laid on the reference with all its joints), so constant tilt, size and place are forgiven.
usage: against_two_cameras.py            compares the sources below; import `score` to judge another one
"""

import sys as _sys; from pathlib import Path as _Path; _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if p.name == 'src' and (p / '_paths.py').exists()))); import _paths  # noqa: E402,F401
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from clips import OUT, corpus, how2sign_signer  # noqa: E402

REF = OUT / "observations/how2sign/val/two_camera"
# order of the joints a source has to give: shoulders, elbows, wrists (left, right), nose
COCO = [5, 6, 7, 8, 9, 10, 0]
SMPLX = [16, 17, 18, 19, 20, 21, 55]
LEAST = 3.5


def reference(name):
    z = np.load(REF / f"{name}.npz")
    p, c, g = z["points"][:, COCO].astype(float), z["conf"][:, COCO].astype(float), z["gap"][:, COCO]
    return z["frame"], p, (c > LEAST) & (g < 0.03)


def lay(X, Y, W):
    """one similarity for the clip, X -> Y"""
    w = W / W.sum()
    mx, my = (w[..., None] * X).sum((0, 1)), (w[..., None] * Y).sum((0, 1))
    A, B = (X - mx) * np.sqrt(w[..., None]), (Y - my) * np.sqrt(w[..., None])
    U, S, V = np.linalg.svd(A.reshape(-1, 3).T @ B.reshape(-1, 3))
    d = np.array([1, 1, np.sign(np.linalg.det(U @ V))])
    R = (U * d) @ V
    return ((X - mx) @ R) * ((S * d).sum() / (A**2).sum()) + my


def tracks(name, X, frame, given=None):
    """X [T,7,3] pose at video frames `frame` -> [(part, reference, pose)] for the clip"""
    f, Y, ok = reference(name)
    at = {int(v): i for i, v in enumerate(f)}
    keep = np.array([i for i, v in enumerate(frame) if int(v) in at and (given is None or given[i])], int)
    if len(keep) < 30:
        return []
    j = np.array([at[int(frame[i])] for i in keep])
    X, Y, ok = X[keep], Y[j], ok[j]
    if ok.mean() < 0.3:
        return []
    X = lay(X, Y, ok.astype(float))
    both, out = ok[:, :2].all(1), []
    x, y = X - X[:, :2].mean(1, keepdims=True), Y - Y[:, :2].mean(1, keepdims=True)
    for part, idx in (("elbow", (2, 3)), ("wrist", (4, 5)), ("nose", (6,))):
        for i in idx:
            m = ok[:, i] & both
            if m.sum() > 24:
                out.append((part, y[m, i], x[m, i]))
    return out


def score(rows, title):
    print(title)
    out = {}
    for part in ("wrist", "elbow", "nose"):
        t = [r for r in rows if r[0] == part]
        if not t:
            continue
        T, P = np.concatenate([a - a.mean(0) for _, a, _ in t]), np.concatenate([b - b.mean(0) for _, _, b in t])
        raw = np.concatenate([a - b for _, a, b in t])
        line = []
        for a, n in ((0, "across"), (1, "up"), (2, "DEPTH")):
            r = np.median([np.corrcoef(u[:, a], v[:, a])[0, 1] for _, u, v in t if u[:, a].std() > 0.004 and v[:, a].std() > 1e-6] or [0])
            e = 1 - ((T - P)[:, a] ** 2).mean() / (T[:, a] ** 2).mean()
            out[part, n] = (r, e, 100 * raw[:, a].std())
            line.append(f"{n} r {r:5.2f} explained {e:5.2f} error {100 * np.sqrt((raw[:, a] ** 2).mean()):5.2f} cm")
        out[part, "3D"] = 100 * np.linalg.norm(raw, axis=-1).mean()
        print(f"   {part:6s} {len(t):4d} tracks | " + " | ".join(line) + f" | 3D {out[part, '3D']:5.2f} cm")
    return out


def names():
    return [c for c in corpus("how2sign", "val") if (REF / f"{c['name']}.npz").exists()]


def main():
    import torch
    from place_in_image import body
    from side_view import joints133
    from two_fitters import M, feats133, lag, parts

    from slp.evaluation.smplx_fk import SMPLXJoints

    torch.set_num_threads(8)
    fk, rows = SMPLXJoints("cpu", load_stats=False), {}
    add = lambda k, v: rows.setdefault(k, []).extend(v)  # noqa: E731
    for c in names():
        if not c["fit"].exists():
            continue
        d = pickle.load(open(c["fit"], "rb"))
        A = body(fk, d)[0][:, SMPLX]
        t = np.arange(len(A))
        add("NSA fits released for How2Sign (references of SOKE, MaDiS, SEEL)", tracks(c["name"], A, t))
        B = fk(feats133(d), normalised=False)[0].numpy()[:, SMPLX]
        add("the same as the 133 numbers a generator learns and is scored with", tracks(c["name"], B, t))
        m = M / (c["name"].replace("-rgb_front", "") + ".npz")
        if m.exists():
            z = np.load(m)
            src = z["source_frame_index"].astype(int)
            ok = (src >= 0) & ~z["synthetic_bridge_mask"].astype(bool) & ~z["source_padding_mask"].astype(bool)
            X = joints133(fk, z)
            Z = body(fk, dict(smplx_shape=np.repeat(np.asarray(z["betas"]).reshape(1, -1)[:, :10], len(X), 0), smplx_root_pose=z["poses"].reshape(len(X), -1)[:, :3],
                              smplx_body_pose=z["poses"].reshape(len(X), -1)[:, 3:66], smplx_lhand_pose=np.zeros((len(X), 45)), smplx_rhand_pose=np.zeros((len(X), 45)),
                              smplx_jaw_pose=np.zeros((len(X), 3)), smplx_expr=np.zeros((len(X), 10))))[0][:, SMPLX]
            rel = lambda v: (v[:, 4:6] - v[:, :2].mean(1, keepdims=True)).reshape(len(v), -1)  # noqa: E731
            if ok.sum() > 24:
                r, sh = lag(rel(A), rel(Z), src, ok)
                if r > 0.9:
                    add("How2Sign-MV3D (2611.07811, used both cameras)", tracks(c["name"], Z, src + sh, ok))
    for f in sorted(p for p in (OUT / "observations/how2sign/val").glob("*") if p.name.startswith("lifter")):  # our reader of depth
        for c in names():
            q = f / f"{c['name']}.npz"
            if q.exists():
                p = np.load(q)["points"][:, COCO].astype(float)
                new = how2sign_signer(c["name"]) in (1, 2, 3)
                add(f"{f.name}, all persons", tracks(c["name"], p, np.arange(len(p))))
                add(f"{f.name}, " + ("signers 1-3" if new else "signers 5 and 8"), tracks(c["name"], p, np.arange(len(p))))
    for f in [OUT / "observations/how2sign/val/body"]:  # NLF-L, free joints; found by name because its joint list is longer
        for c in names():
            q = f / f"{c['name']}.npz"
            if q.exists():
                j = np.load(q)["joints"].astype(float)
                p = np.concatenate([j[:, SMPLX[:6]], j[:, 23:25].mean(1, keepdims=True)], 1)  # no nose: the middle of the eyes
                add("NLF-L (front view)", tracks(c["name"], p, np.arange(len(p))))
                for other in sorted(k.name for k in (OUT / "observations/how2sign/val").glob("lifter*")):
                    z = np.load(OUT / "observations/how2sign/val" / other / f"{c['name']}.npz")["points"][:, COCO].astype(float)
                    add(f"{other}, the clips of NLF-L", tracks(c["name"], z, np.arange(len(z))))
    for k, v in rows.items():
        score(v, k)


if __name__ == "__main__":
    main()
