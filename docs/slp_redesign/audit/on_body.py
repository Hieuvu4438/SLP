"""Where do the hands touch the face and the trunk, and do they go into them? (CPU, validation, stored outputs)

The surface of head and trunk is a signed-distance grid in the rest pose; the 21 joints of a hand are carried into it with
the transform of the head joint or of the upper spine. A joint sits about 1 cm under the skin of the hand, so
touch   = the nearest joint of a hand is within 2 cm of the skin of the head (trunk)
inside  = a joint is more than 1 cm below the skin of the head or of the trunk, i.e. the finger is hidden in the body
Frames are paired along the warping path of the body, as in touch.py; F1 of touching frames, left and right hand together.
clips: a touch of the head for at least 3 frames; found = share of the reference's clips, right = share of the system's.
usage: on_body.py <corpus> <system> ...
"""

import sys

import numpy as np
import torch
from kit import BODY76, ROOT, fk_model, split
from parts import outputs
from scipy import ndimage
from scipy.spatial import cKDTree
from smplx.lbs import batch_rigid_transform

from slp.evaluation.metrics import _pairwise_jpe, dtw_path

HEAD, TRUNK = [12, 15, 22, 23, 24], [0, 1, 2, 3, 6, 9, 13, 14]
STEP = 0.005


def winding(q, tri, chunk=2000):
    """winding number of the points q [N,3] with respect to the closed surface tri [F,3,3]"""
    out = []
    for p in q.split(chunk):
        a, b, c = (tri[None, :, k] - p[:, None] for k in range(3))
        x, y, z = a.norm(dim=-1), b.norm(dim=-1), c.norm(dim=-1)
        num = (a * torch.linalg.cross(b, c, dim=-1)).sum(-1)
        den = x * y * z + (a * b).sum(-1) * z + (b * c).sum(-1) * x + (c * a).sum(-1) * y
        out.append(torch.atan2(num, den).sum(1) / (2 * np.pi))
    return torch.cat(out)


def grids(fk):
    """{part: (origin, signed distance [X,Y,Z])}, negative inside; from the neutral mesh in the rest pose"""
    f = ROOT / "cache" / "body_sdf.pt"
    if f.exists():
        return torch.load(f, weights_only=False)
    from slp.evaluation.smplx_fk import SMPLXJoints

    L = SMPLXJoints("cpu")
    v = (L.layer.v_template + torch.einsum("l,mkl->mk", L.shape, L.layer.shapedirs)).float()
    faces = torch.as_tensor(np.asarray(L.layer.faces, np.int64))
    top = L.layer.lbs_weights.argmax(1)
    out = {}
    for part, own in (("head", HEAD), ("trunk", TRUNK)):
        pick = v[torch.isin(top, torch.tensor(own))]
        lo, hi = pick.min(0)[0] - 0.08, pick.max(0)[0] + 0.08
        n = ((hi - lo) / STEP).long() + 1
        grid = torch.stack(torch.meshgrid(*(lo[k] + STEP * torch.arange(int(n[k])) for k in range(3)), indexing="ij"), -1)
        # arms and legs are not part of the trunk: faces that touch them are left out of the distance, not of the inside test
        tri = v[faces]
        near = (tri.mean(1) > lo - 0.3).all(1) & (tri.mean(1) < hi + 0.3).all(1) if part == "head" else torch.ones(len(tri), dtype=torch.bool)
        mine = torch.isin(top[faces], torch.tensor(own)).all(1)
        rough = cKDTree(tri[mine].mean(1).numpy())
        q = grid.reshape(-1, 3)
        dist = rough.query(q.numpy(), workers=8)[0]
        close = torch.as_tensor(dist < 0.06)  # farther away the sign is the sign of the neighbourhood
        w = torch.zeros(len(q))
        w[close] = winding(q[close], tri if part == "trunk" else tri[near])
        solid = ndimage.binary_fill_holes((w > 0.5).reshape(tuple(n)).numpy())
        away, deep = ndimage.distance_transform_edt(~solid) * STEP, ndimage.distance_transform_edt(solid) * STEP
        out[part] = (lo, torch.as_tensor(np.where(solid, STEP / 2 - deep, away - STEP / 2), dtype=torch.float32))
        print(part, tuple(n.tolist()), f"inside {solid.mean():.3f}, deepest {deep.max():.3f} m", flush=True)
    torch.save(out, f)
    return out


def look_up(grid, q):
    lo, d = grid
    n = torch.tensor(d.shape)
    u = ((q - lo) / STEP).round().long()
    ok = ((u >= 0) & (u < n)).all(-1)
    u = torch.minimum(u.clamp_min(0), n - 1)
    return torch.where(ok, d[u[..., 0], u[..., 1], u[..., 2]], torch.tensor(1.0))


@torch.no_grad()
def distance(fk, sdf, x):
    """body [T,12,3], signed distance of the nearest joint of each hand to head and trunk [T,2,2]"""
    rot, _, expr, _ = fk.soke_to_rotmats_and_expr(torch.as_tensor(np.asarray(x, np.float32)))
    j, lh, rh = fk.forward_from_rotmats(rot, expr)
    n = len(rot)
    full = torch.cat([fk._static_rot12.expand(n, -1, -1, -1), rot[:, 0:10], rot[:, 40:41], fk._static_rot_eyes.expand(n, -1, -1, -1), rot[:, 10:40]], 1)
    _, A = batch_rigid_transform(full, fk._j_shaped.expand(n, -1, -1), fk._parents)
    H = torch.stack((lh, rh), 1)  # [T,2,21,3]
    out = []
    for part, k in (("head", 15), ("trunk", 9)):
        R, t = A[:, k, :3, :3], A[:, k, :3, 3]
        q = torch.einsum("tba,thjb->thja", R, H - t[:, None, None])
        out.append(look_up(sdf[part], q).min(-1)[0])
    return (j[:, BODY76] - j[:, :1]).numpy(), torch.stack(out, -1).numpy()


def held(u):
    return any(u[i : i + 3].all() for i in range(max(1, len(u) - 2)))


def main(c, *names):
    torch.set_num_threads(6)
    va, fk = split(c), fk_model("cpu")
    sdf = grids(fk)
    G = [distance(fk, sdf, x) for x in va.targets]
    print(f"{'':44s}{'head: clips':>12}{'found':>8}{'right':>8}{'frames':>9}{'F1':>7}{'trunk frames':>14}{'F1':>7}{'in head':>9}{'in trunk':>10}")
    for name in ("GT", *names):
        y = outputs(c, name, va)
        t, deep, A, B = np.zeros((2, 3)), [], [], []
        for i in sorted(y):
            b, d = G[i] if name == "GT" else distance(fk, sdf, y[i])
            p, q = dtw_path(_pairwise_jpe(b, G[i][0])) if name != "GT" else (np.arange(len(d)),) * 2
            for k in (0, 1):
                u, v = d[p, :, k] < 0.02, G[i][1][q][:, :, k] < 0.02
                t[k] += [(u & v).sum(), v.sum(), u.sum()]
            deep.append((d < -0.01).any(1))
            A.append(any(held(d[:, h, 0] < 0.02) for h in (0, 1)))
            B.append(any(held(G[i][1][:, h, 0] < 0.02) for h in (0, 1)))
        A, B, deep = np.array(A), np.array(B), np.concatenate(deep)
        own = np.concatenate([(G[i][1] if name == "GT" else distance(fk, sdf, y[i])[1]) < 0.02 for i in sorted(y)]).any(1).mean(0)
        F = [200 * a / max(1, v + u) for a, v, u in t]
        print(f"{name:44s}{A.sum():12d}{100 * (A & B).sum() / B.sum():8.1f}{100 * (A & B).sum() / max(1, A.sum()):8.1f}{100 * own[0]:9.1f}{F[0]:7.1f}{100 * own[1]:14.1f}{F[1]:7.1f}{100 * deep[:, 0].mean():9.2f}{100 * deep[:, 1].mean():10.2f}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
