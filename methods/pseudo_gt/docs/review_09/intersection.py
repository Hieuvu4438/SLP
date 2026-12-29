"""Strict hand/hand surface crossings on the same 1:4 frame samples as the H2S proximity proxy."""

from how2sign import names, how2sign_signer, BAD, OUT, fk, meta, np, pickle, run_smplx_verts
from numba import njit


@njit
def crosses(p, q, a, b, c):
    # Open segment through the interior of a triangle. Ignore tangencies and coplanarity.
    dx, dy, dz = q[0] - p[0], q[1] - p[1], q[2] - p[2]
    ux, uy, uz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
    vx, vy, vz = c[0] - a[0], c[1] - a[1], c[2] - a[2]
    hx, hy, hz = dy * vz - dz * vy, dz * vx - dx * vz, dx * vy - dy * vx
    det = ux * hx + uy * hy + uz * hz
    if abs(det) < 1e-14:
        return False
    sx, sy, sz = p[0] - a[0], p[1] - a[1], p[2] - a[2]
    u = (sx * hx + sy * hy + sz * hz) / det
    if u <= 0 or u >= 1:
        return False
    rx, ry, rz = sy * uz - sz * uy, sz * ux - sx * uz, sx * uy - sy * ux
    v = (dx * rx + dy * ry + dz * rz) / det
    if v <= 0 or u + v >= 1:
        return False
    t = (vx * rx + vy * ry + vz * rz) / det
    return 0 < t < 1


@njit
def contact(v, edges, faces):
    # Sweep by intersecting bounding boxes, then run the segment-triangle test.
    tri = v[faces.ravel()].reshape(len(faces), 3, 3)
    lo = np.empty((len(faces), 3))
    hi = np.empty_like(lo)
    for j in range(len(faces)):
        for k in range(3):
            lo[j, k] = min(tri[j, 0, k], tri[j, 1, k], tri[j, 2, k])
            hi[j, k] = max(tri[j, 0, k], tri[j, 1, k], tri[j, 2, k])
    bboxlo = np.array([lo[:, k].min() for k in range(3)])
    bboxhi = np.array([hi[:, k].max() for k in range(3)])
    for i in range(len(edges)):
        p, q = v[edges[i, 0]], v[edges[i, 1]]
        x, y, z = min(p[0], q[0]), min(p[1], q[1]), min(p[2], q[2])
        X, Y, Z = max(p[0], q[0]), max(p[1], q[1]), max(p[2], q[2])
        if (
            x > bboxhi[0]
            or X < bboxlo[0]
            or y > bboxhi[1]
            or Y < bboxlo[1]
            or z > bboxhi[2]
            or Z < bboxlo[2]
        ):
            continue
        for j in range(len(faces)):
            if (
                x > hi[j, 0]
                or X < lo[j, 0]
                or y > hi[j, 1]
                or Y < lo[j, 1]
                or z > hi[j, 2]
                or Z < lo[j, 2]
            ):
                continue
            if crosses(p, q, tri[j, 0], tri[j, 1], tri[j, 2]):
                return True
    return False


def parts(ids):
    f = meta["faces"][np.isin(meta["faces"], ids).all(1)]
    e = np.unique(np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1), axis=0)
    return e, f


el, fl = parts(meta["lh"])
er, fr = parts(meta["rh"])
assert not np.intersect1d(el, er).size
assert np.array_equal(fk.layer.faces, meta["faces"])
print("L/R edges, triangles", len(el), len(er), len(fl), len(fr))
test = np.array(
    [[0.0, 0, 0], [1.0, 0, 0], [0.0, 1, 0], [0.2, 0.3, 1], [0.2, 0.3, -1], [0.2, 0.3, 2]]
)
for pair, expected in [([3, 4], True), ([4, 3], True), ([3, 5], False), ([0, 3], False)]:
    assert contact(test, np.array([pair]), np.array([[0, 1, 2]])) == expected


def strict(V):
    A, B = [V[:, meta[s]] for s in ["lh", "rh"]]
    ok = ((A.max(1) > B.min(1)) & (B.max(1) > A.min(1))).all(1)
    hit = np.zeros(len(V), bool)
    for i in np.flatnonzero(ok):
        v = V[i].astype(float)
        hit[i] = contact(v, el, fr) or contact(v, er, fl)
    return hit


if __name__ == "__main__":
    clips = [c for c in names() if c["name"] != BAD and how2sign_signer(c["name"]) in (1, 2, 3)]
    vids = sorted({c["signer"] for c in clips})
    tags = [
        "ours_v4",
        "signgeofit_v5",
        "NSA",
        "keepsign_repro",
        "m3t_repro",
        "blanc_repro",
        "signspark_repro",
    ]
    by_source = {}
    for tag in tags:
        results = []
        per = np.zeros((len(vids), 2))
        for c in clips:
            nm = c["name"]
            path = c["fit"] if tag == "NSA" else OUT / "poses" / tag / "how2sign/val" / f"{nm}.pkl"
            d = pickle.loads(path.read_bytes())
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
            L, R = [V[:, meta[s][::8]] for s in ["lh", "rh"]]
            proxy = (np.linalg.norm(L[:, :, None] - R[:, None, :], axis=-1).min(2) < 0.012).mean(
                1
            ) > 0.15
            hit = strict(V)
            results.extend(zip(proxy, hit))
            per[vids.index(c["signer"])] += [hit.sum(), len(hit)]
        by_source[tag] = per
        x, y = np.array(results).T
        print(
            tag,
            "N proxy strict both, %, precision, recall",
            len(x),
            x.sum(),
            y.sum(),
            (x & y).sum(),
            np.round([100 * y.mean(), y[x].mean(), x[y].mean()], 4),
        )
    weights = np.random.default_rng(209).multinomial(
        len(vids), np.ones(len(vids)) / len(vids), size=10000
    )

    def pct(tag):
        a, b = (weights @ by_source[tag]).T
        return 100 * a / b

    for tag in tags:
        if tag != "signgeofit_v5":
            print(
                "v5 minus",
                tag,
                "95% CI pp",
                np.round(np.percentile(pct("signgeofit_v5") - pct(tag), [2.5, 97.5]), 3),
            )
