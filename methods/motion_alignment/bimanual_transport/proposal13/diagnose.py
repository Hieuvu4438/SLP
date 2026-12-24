"""Full val anatomy, independent part costs and single shared clock. Coordinates in metres."""

import numpy as np
from numba import njit
from scipy.spatial.transform import Rotation
from scipy.ndimage import gaussian_filter1d
from prepare import load, split, HERE, ROOT
from slp.evaluation.smplx_fk import soke_stats
from slp.evaluation.metrics import dtw_cost, dtw_path
from binding import ci, metadata
from pathlib import Path
import json
import csv
from gallery import choose


@njit(cache=True)
def distance(x, y):
    a = np.zeros((len(x), len(y)))
    for i in range(len(x)):
        for j in range(len(y)):
            for k in range(x.shape[1]):
                a[i, j] += (
                    (x[i, k, 0] - y[j, k, 0]) ** 2
                    + (x[i, k, 1] - y[j, k, 1]) ** 2
                    + (x[i, k, 2] - y[j, k, 2]) ** 2
                ) ** 0.5
    return a / x.shape[1]


@njit(cache=True)
def path(x):
    n, m = x.shape
    d = np.full((n + 1, m + 1), np.inf)
    d[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = x[i - 1, j - 1] + min(d[i - 1, j - 1], d[i - 1, j], d[i, j - 1])
    k = 0
    a = np.empty(n + m, np.int64)
    b = a.copy()
    i, j = n, m
    while i > 0 or j > 0:
        a[k], b[k] = i - 1, j - 1
        k += 1
        diag, up, left = d[i - 1, j - 1], d[i - 1, j], d[i, j - 1]
        if diag <= min(up, left):
            i, j = i - 1, j - 1
        elif up <= left:
            i -= 1
        else:
            j -= 1
    return a[:k][::-1], b[:k][::-1]


def norm(a):
    return np.linalg.norm(a, axis=-1)


def unit(a):
    return a / norm(a)[..., None].clip(1e-10)


def deg(R):
    return np.degrees(np.arccos(((R.trace(axis1=-2, axis2=-1) - 1) / 2).clip(-1, 1)))


MU, STD = soke_stats()


def decompose(x, f):
    p = x.astype("d")
    h = p[:, 12:].reshape(-1, 2, 21, 3)
    h = h - h[:, :, :1]
    ang = (
        Rotation.from_rotvec((f[:, :30] * STD[:30] + MU[:30]).reshape(-1, 3))
        .as_matrix()
        .reshape(-1, 10, 3, 3)
    )
    parent = ang[:, 1:3] @ ang[:, 4:6] @ ang[:, 6:8]
    local = ang[:, 8:10]
    R = parent @ local
    w = p[:, 5:7] - p[:, :1]
    return p[:, :12], h, w, R, h @ R, parent, local


def tr(R):
    return R.swapaxes(-2, -1)


def speed(x):
    return norm(np.diff(gaussian_filter1d(x, 2, axis=0), axis=0)).mean(0)


def score(p, g, check=False):
    b, h, w, r, c, pa, lo = p
    B, H, W, R, C, PA, LO = g
    d = dict(n=len(B), pred=len(b), mae=abs(len(b) - len(B)))
    body = distance(b, B)
    left, rh = [distance(h[:, k], H[:, k]) for k in (0, 1)]
    d["body"], d["left"], d["right"] = [dtw_cost(x)[0] for x in [body, left, rh]]
    u, v = path(body)
    d["body_step"] = 100 * body[u, v].mean()
    if check:
        for x in (body, left, rh):
            ix = path(x)
            assert np.isclose(x[ix].sum(), dtw_cost(x)[0]) and np.array_equal(ix, dtw_path(x))
    err = norm(b[u] - B[v])
    for name, ix in [
        ("neck", [0]),
        ("shoulders", [1, 2]),
        ("elbowL", [3]),
        ("elbowR", [4]),
        ("wristL", [5]),
        ("wristR", [6]),
        ("face", list(range(7, 12))),
    ]:
        d[name] = 100 * err[:, ix].mean()
        d[name + "_mass"] = err[:, ix].sum() / 12
    d["gap_cm"] = 100 * norm((w[u, 0] - w[u, 1]) - (W[v, 0] - W[v, 1])).mean()
    d["gap_p"] = norm(w[:, 0] - w[:, 1]).mean() * 100
    d["gap_g"] = norm(W[:, 0] - W[:, 1]).mean() * 100
    d["gap_low_p"] = (norm(w[:, 0] - w[:, 1]) < 0.15).mean()
    d["gap_low_g"] = (norm(W[:, 0] - W[:, 1]) < 0.15).mean()
    for k, (side, cost) in enumerate(zip("LR", [left, rh])):
        i, j = path(cost)

        def add(name, x):
            d[side + name] = float(np.mean(x))

        add("step", 100 * cost[i, j])
        add("body_clock", 100 * cost[u, v])
        add("palm_deg", deg(tr(r[i, k]) @ R[j, k]))
        add("palm_body_clock", deg(tr(r[u, k]) @ R[v, k]))
        add("local_deg", deg(tr(lo[i, k]) @ LO[j, k]))
        add("parent_deg", deg(tr(pa[i, k]) @ PA[j, k]))
        # exact algebra on the 21 point clouds; hybrid states are diagnostics
        E = norm(h[i, k] - H[j, k]).mean(1) * 100
        E_shape = norm(c[i, k] - C[j, k]).mean(1) * 100
        E_rotation = norm(C[j, k] @ tr(r[i, k]) - H[j, k]).mean(1) * 100
        add("fix_orientation", E_shape)
        add("fix_shape", E_rotation)
        add("rotation_mass", ((E - E_shape) + E_rotation).sum() / 200)
        add("shape_mass", ((E - E_rotation) + E_shape).sum() / 200)
        add("fix_parent", norm(c[i, k] @ tr(PA[j, k] @ lo[i, k]) - H[j, k]) * 100)
        add("fix_local", norm(c[i, k] @ tr(pa[i, k] @ LO[j, k]) - H[j, k]) * 100)
        add("tipshape", norm(c[i, k, 4::4] - C[j, k, 4::4]) * 100)
        for nm, a, z in [("w", w[:, k], W[:, k]), ("c", c[:, k, 4::4], C[:, k, 4::4])]:
            for tag, q in [("p", a), ("g", z)]:
                add(nm + "_amp_" + tag, 100 * np.sqrt(q.var(0).sum(-1)))
                add(nm + "_speed_" + tag, 100 * speed(q))
        for tag, q in [("p", w), ("g", W)]:
            add("low_" + tag, q[:, k, 1] < -0.35)
            add("high_" + tag, q[:, k, 1] > 0)
            add(
                "nose_" + tag,
                norm(q[:, k] - (b if tag == "p" else B)[:, 11] + (b if tag == "p" else B)[:, 0])
                < 0.20,
            )
        for axis, nm in enumerate("xyz"):
            add("bias_" + nm, 100 * (w[u, k, axis] - W[v, k, axis]))
        add("low_fn", ((w[u, k, 1] >= -0.35) & (W[v, k, 1] < -0.35)).sum() / len(u))
        add("low_gt", (W[v, k, 1] < -0.35).mean())
        add("wrist_mae", norm(w[u, k] - W[v, k]) * 100)
    return d


def groups(ds, sp):
    if ds == "how2sign":
        meta = metadata(Path("data/processed/madis/How2Sign"), "val")
        return [meta[it["name"]]["VIDEO_ID"] for it in sp.inputs]
    return [it["text"].strip() if ds == "csl" else it["name"].rsplit("-", 1)[0] for it in sp.inputs]


def main(ds):
    sp = split(ds)
    gt = load(ds, "gt")
    pred = load(ds, "pred")
    pose = load(ds, "pose")
    rows = []
    for i, (a, b, p, x) in enumerate(zip(pred, gt, pose, sp.targets, strict=True)):
        rows.append(score(decompose(a, p), decompose(b, x), i < 2))
    keys = list(rows[0])
    M = np.array([list(row.values()) for row in rows])
    assert np.isfinite(M).all()
    info = dict(zip(keys, ci(M, groups(ds, sp))))
    info["render_ids"] = choose(ds, gt)
    info["by_length"] = {}
    for name, sel in [
        ("short", M[:, 0] <= 80),
        ("mid", (M[:, 0] > 80) & (M[:, 0] <= 160)),
        ("long", M[:, 0] > 160),
    ]:
        info["by_length"][name] = dict(
            count=int(sel.sum()), **dict(zip(keys, M[sel].mean(0).tolist()))
        )
    ref = json.loads((HERE.parent.parent / "sign_binding/validation.json").read_text())[ds + "_bind"]["metrics"]
    assert abs(info["body"][0] - ref["soke_dtw_jpe_body"]) < 1e-4
    assert abs((info["left"][0] + info["right"][0]) / 2 - ref["soke_dtw_jpe_hand"]) < 1e-4
    with (ROOT / f"{ds}.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    (HERE / f"{ds}.json").write_text(json.dumps(info, indent=2))
    print(ds, info["body"], info["left"], info["right"], flush=True)


if __name__ == "__main__":
    import sys

    for ds in sys.argv[1:]:
        main(ds)
