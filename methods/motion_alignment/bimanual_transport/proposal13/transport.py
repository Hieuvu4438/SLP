"""Train-only fixed ridge pilot. No ground truth is used for prediction."""

import json
import sys
import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from prepare import split, ROOT, HERE, load
from diagnose import norm, score, groups, ci, tr, decompose, MU, STD, speed
from intervene import fk_all
from methods.motion_alignment.core.geometry import DifferentiableSMPLXFK
from binding import cover, features


def gram(x):
    # stride-2 pair means for all sources
    p = x.reshape(-1, 2, 2, 3).mean(1)
    delta = np.diff(gaussian_filter1d(p, 1, axis=0), axis=0)
    return np.einsum("thk,tjk->hj", delta, delta) / len(delta)


def fn(a, f):
    eigenvalues, V = np.linalg.eigh(a)
    return (V * f(eigenvalues.clip(1e-10))) @ V.T


def normalize(g):
    g = g + np.eye(2) * 1e-5
    return g / g.trace()


def logm(g):
    return fn(normalize(g), np.log)


def expm(x):
    eigenvalues, V = np.linalg.eigh(x)
    A = (V * np.exp(eigenvalues)) @ V.T
    return A / A.trace()


def fit(ds, items):
    train = torch.load(
        ROOT.parent / ds / "train.pt", weights_only=True, map_location="cpu", mmap=True
    )
    assert [a["name"] for a in split(ds, "train").inputs] == train["name"]

    def target(t):
        w = t[:, 162:168].numpy().astype(float).reshape(-1, 2, 3)
        d = np.diff(gaussian_filter1d(w, 1, axis=0), axis=0)
        return logm(np.einsum("thk,tjk->hj", d, d) / len(d)).flatten()

    y = np.stack([target(t) for t in train["state3d"]])
    tf = TfidfVectorizer(
        analyzer="char", ngram_range=(1, 4), min_df=4, max_features=40000, sublinear_tf=True
    )
    X = tf.fit_transform(train["texts"])
    m = Ridge(alpha=4.0, solver="lsqr", tol=1e-5).fit(X, y)
    pred = m.predict(tf.transform([i["text"] for i in items]))
    return np.stack([expm(row.reshape(2, 2)) for row in pred]), expm(y.mean(0).reshape(2, 2))


def skew(u):
    a, b, c = u.T
    z = np.zeros(len(u))
    return np.stack([z, -c, b, c, z, -a, -b, a, z], -1).reshape(-1, 3, 3)


def correct(x, b, target, band=False):
    b = b.astype(float)
    w = b[:, 5:7] - b[:, :1]
    source = normalize(gram(w))
    S = fn(source, np.sqrt)
    J = np.linalg.inv(S)
    A = J @ fn(S @ target @ S, np.sqrt) @ J
    assert np.max(abs(A @ source @ A - target)) < 1e-5
    disp = np.einsum("ij,tjk->tik", A - np.eye(2), w - w.mean(0)) * 0.5
    disp *= np.minimum(1.0, 0.08 / norm(disp).clip(1e-9))[..., None]
    q = x * STD + MU
    a = Rotation.from_rotvec(q[:, :30].reshape(-1, 3)).as_matrix().reshape(-1, 10, 3, 3)
    y = a.copy()
    for k in range(2):
        wrist = b[:, 5 + k]
        shoulder = b[:, 1 + k]
        elbow = b[:, 3 + k]
        M = np.concatenate([-skew(wrist - shoulder), -skew(wrist - elbow)], -1)
        change = tr(M) @ np.linalg.solve(M @ tr(M) + 0.12**2 * np.eye(3), disp[:, k, :, None])
        if band:
            change = gaussian_filter1d(change, 2.0, axis=0)
        axis = change.reshape(-1, 3)
        U, V = Rotation.from_rotvec(axis).as_matrix().reshape(-1, 2, 3, 3).transpose(1, 0, 2, 3)
        C = a[:, 1 + k]
        P = C @ a[:, 4 + k]
        E = P @ a[:, 6 + k]
        y[:, 4 + k] = tr(C) @ U @ P
        y[:, 6 + k] = tr(P) @ V @ E

    def encode():
        z = x.copy()
        z[:, :30] = (
            Rotation.from_matrix(y.reshape(-1, 3, 3)).as_rotvec().reshape(-1, 30) - MU[:30]
        ) / STD[:30]
        return z

    naive = encode()
    R = a[:, 1:3] @ a[:, 4:6] @ a[:, 6:8] @ a[:, 8:10]
    F = y[:, 1:3] @ y[:, 4:6] @ y[:, 6:8]
    y[:, 8:10] = tr(F) @ R
    assert abs(F @ y[:, 8:10] - R).max() < 1e-6
    return naive, encode()


def evaluate(ds, fk):
    sp = split(ds)
    ids = np.sort(np.random.default_rng(1313).choice(len(sp.inputs), 192, replace=False))
    labs = np.array(groups(ds, sp))[ids]
    raw = load(ds, "pose")
    pts = load(ds, "pred")
    gt = load(ds, "gt")
    y, prior = fit(ds, sp.inputs)
    np.savez(ROOT / f"{ds}_ridge.npz", y=y, prior=prior)
    g = np.array([normalize(gram(b[:, 5:7] - b[:, :1])) for b in gt])
    p = np.array([normalize(gram(b[:, 5:7] - b[:, :1])) for b in pts])
    full = {}
    for name, z in [("prior", np.broadcast_to(prior, g.shape)), ("text", y), ("generated", p)]:
        full[name] = dict(
            mse=float(np.square(z - g).sum((1, 2)).mean()),
            corr=float(np.corrcoef(z[:, 0, 0], g[:, 0, 0])[0, 1]) if name != "prior" else None,
        )
    full["text_minus_prior"] = ci(
        np.square(y - g).sum((1, 2)) - np.square(prior - g).sum((1, 2)), groups(ds, sp)
    )[0]
    rows = {}
    for arm in ("raw", "prior", "naive", "comp"):
        if arm == "raw":
            output = [raw[i] for i in ids]
            geom = [pts[i] for i in ids]
        else:
            output = [
                correct(raw[i], pts[i], prior if arm == "prior" else y[i])[int(arm != "naive")]
                for i in ids
            ]
            geom = fk_all(fk, output)
        tab = []
        for i, z, b in zip(ids, output, geom):
            B = decompose(b, z)
            G = decompose(gt[i], sp.targets[int(i)])
            d = score(B, G)
            w = B[2]
            vel = speed(w)
            d["faster"] = float(vel[0] > vel[1])
            d["energy_err"] = np.square(normalize(gram(w)) - g[i]).sum()
            d["coverage"] = cover(features(b), features(gt[i]))[5]
            d["jerk"] = norm(np.diff(w, n=3, axis=0)).mean() * 100
            d["joint_max"] = float(norm((z * STD + MU)[:, 24:30].reshape(-1, 3)).max())
            d["world_diff"] = deg_max(B[3], decompose(pts[i], raw[i])[3])
            tab.append(list(d.values()))
        mat = np.array(tab)
        if arm == "raw":
            base = mat
        rows[arm] = dict(
            mean=dict(zip(d, mat.mean(0).tolist())), delta=dict(zip(d, ci(mat - base, labs)))
        )
        print(
            ds,
            arm,
            *[
                round(rows[arm]["mean"][k], 5)
                for k in ["body", "left", "right", "energy_err", "faster", "world_diff"]
            ],
            flush=True,
        )
    (HERE / f"{ds}_pilot.json").write_text(json.dumps(dict(fit=full, arms=rows), indent=2))


def deg_max(a, b):
    from diagnose import deg

    return deg(tr(a) @ b).max()


if __name__ == "__main__":
    fk = DifferentiableSMPLXFK().cuda().eval()
    for ds in sys.argv[1:]:
        evaluate(ds, fk)
