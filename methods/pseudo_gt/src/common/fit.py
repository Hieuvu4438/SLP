"""3D points of a signer -> SMPL-X on the body every benchmark replays (one shape, upright trunk), in the released file format.

The replay body has other proportions than the signer. Copying joint angles would move the hands off the face and off each other. Here the hands are put
where they were: relative to the shoulders, and, when they come near, relative to the face and to the other hand. Every target is weighted by the error
expected for it, per axis, so depth that the front view does not show is decided by its neighbours in time and by the usual poses of signing.
"""

import sys as _sys; from pathlib import Path as _Path; _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if p.name == 'src' and (p / '_paths.py').exists()))); import _paths  # noqa: E402,F401
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from slp.evaluation.smplx_fk import SOKE_SHAPE, SMPLXJoints, soke_stats  # noqa: E402

COCO = dict(nose=0, eyes=(1, 2), ears=(3, 4), shoulders=(5, 6), elbows=(7, 8), wrists=(9, 10))
CAMERA = torch.tensor([1.0, -1.0, -1.0])  # camera axes (right, down, away) -> body axes (left of the signer, up, forward)


def rotation(v):
    """rotation vectors [...,3] -> matrices"""
    a = v.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    x, y, z = (v / a).unbind(-1)
    o = torch.zeros_like(x)
    K = torch.stack([o, -z, y, z, o, -x, -y, x, o], -1).view(*v.shape[:-1], 3, 3)
    a = a[..., None]
    return torch.eye(3, device=v.device, dtype=v.dtype) + a.sin() * K + (1 - a.cos()) * K @ K


def vector(R):
    """matrices -> rotation vectors, through quaternions"""
    from scipy.spatial.transform import Rotation

    s = R.shape[:-2]
    return torch.from_numpy(Rotation.from_matrix(R.reshape(-1, 3, 3).cpu().numpy()).as_rotvec().reshape(*s, 3)).to(R)


class Arms(torch.nn.Module):
    """joints of the replay body without its mesh: neck, collars, head, shoulders, elbows, wrists; face points ride on the head"""

    def __init__(self, device):
        super().__init__()
        fk = SMPLXJoints("cpu", load_stats=False)
        z = lambda n: torch.zeros(1, n)  # noqa: E731
        o = fk.layer(betas=torch.tensor([SOKE_SHAPE]), global_orient=z(3), body_pose=z(63), left_hand_pose=z(45), right_hand_pose=z(45), jaw_pose=z(3), leye_pose=z(3), reye_pose=z(3), expression=z(10))
        J = o.joints[0].detach()
        J = J - J[[16, 17]].mean(0)
        self.register_buffer("J", J.to(device))
        self.arm = float((J[18] - J[16]).norm() + (J[20] - J[18]).norm())

    def forward(self, R):
        """R [T,10,3,3] local rotations of joints 12..21 -> points [T,11,3]: nose, eyes, ears, shoulders, elbows, wrists relative to the resting shoulders;
        and the global rotation of both wrists"""
        J, g, p = self.J, {}, {}
        for k, up in ((12, None), (13, None), (14, None), (15, 12), (16, 13), (17, 14), (18, 16), (19, 17), (20, 18), (21, 19)):
            if up is None:
                p[k], g[k] = J[k].expand(len(R), 3), R[:, k - 12]
            else:
                p[k] = p[up] + g[up] @ (J[k] - J[up])
                g[k] = g[up] @ R[:, k - 12]
        face = [p[15] + g[15] @ (J[i] - J[15]) for i in (55, 57, 56, 59, 58)]  # nose, left eye, right eye, left ear, right ear
        return torch.stack([*face, p[16], p[17], p[18], p[19], p[20], p[21]], 1), torch.stack([g[20], g[21]], 1)


def trunk(points, doubt, fps):
    """camera axes -> the signer's own axes: the line of the shoulders gives turn and roll, smoothed over a quarter of a second"""
    d = points[:, 5] - points[:, 6]  # right shoulder -> left shoulder; body axes
    k = max(1, int(0.25 * fps)) * 2 + 1
    w = torch.hann_window(k + 2, device=d.device)[1:-1]
    f = lambda x: torch.nn.functional.conv1d(torch.nn.functional.pad(x.T[:, None], (k // 2, k // 2), mode="replicate"), (w / w.sum())[None, None])[:, 0].T  # noqa: E731
    d = f(d)
    x = d / d.norm(dim=-1, keepdim=True)
    up = torch.tensor([0.0, 1.0, 0.0], device=d.device).expand_as(x)
    z = torch.linalg.cross(x, up)
    z = z / z.norm(dim=-1, keepdim=True)
    y = torch.linalg.cross(z, x)
    return torch.stack([x, y, z], 1)  # rows: maps body axes of the camera frame to the trunk frame


def fit(body, points, doubt, palm=None, palm_doubt=None, fps=25.0, steps=250, unit=0.53):
    """points [T,11,3] (COCO body order) relative to the middle of the shoulders in camera axes, metres with arm length `unit`; doubt [T,11,3] expected error
    palm [T,2,3,3] global wrist rotation in camera axes (matrices of the SMPL-X wrist); palm_doubt [T,2] radians
    -> rotation vectors [T,10,3] of joints 12..21, fitted points"""
    dev = body.J.device
    X, S = points.to(dev).float() * CAMERA.to(dev) * (body.arm / unit), doubt.to(dev).float() * (body.arm / unit)
    M = trunk(X, S, fps)
    X = torch.einsum("tij,tkj->tki", M, X)
    S = torch.einsum("tij,tkj->tki", M.abs(), S).clamp(0.004, 1.0)
    if palm is not None:
        flip = torch.diag(CAMERA).to(dev)
        G = M[:, None] @ flip @ palm.to(dev).float()
    mean, std = (torch.from_numpy(np.asarray(a[:30], np.float32)).to(dev).view(10, 3) for a in soke_stats())
    v = mean.expand(len(X), 10, 3).clone().requires_grad_(True)
    opt = torch.optim.Adam([v], 0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, 0.002)
    use = torch.tensor([0, 3, 4, 7, 8, 9, 10], device=dev)
    face, W = X[:, 0], X[:, 9:11]
    near_face = torch.exp(-((W - face[:, None]).norm(dim=-1) / 0.15) ** 2)
    near_hand = torch.exp(-((W[:, 0] - W[:, 1]).norm(dim=-1) / 0.15) ** 2)
    c = lambda e: torch.sqrt(1 + e**2) - 1  # noqa: E731
    for _ in range(steps):
        p, g = body(rotation(v))
        loss = c((p[:, use] - X[:, use]) / S[:, use]).sum((1, 2)).mean()
        rel = (p[:, 9:11] - p[:, :1]) - (W - face[:, None])
        loss = loss + (near_face * c(rel / S[:, 9:11]).sum(-1)).sum(-1).mean() + (near_hand * c(((p[:, 9] - p[:, 10]) - (W[:, 0] - W[:, 1])) / S[:, 9]).sum(-1)).mean()
        if palm is not None:
            loss = loss + (((g - G) ** 2).sum((-1, -2)) / 2 / palm_doubt.to(dev) ** 2).clamp(max=50).sum(-1).mean()
        loss = loss + 0.05 * (((v - mean) / std) ** 2).sum((1, 2)).mean()
        if len(v) > 2:  # smooth in the units of ordinary signing speed: weak, only decides what the data leave open
            a = v[2:] - 2 * v[1:-1] + v[:-2]
            loss = loss + 40.0 * (a**2).sum((1, 2)).mean() * (fps / 25) ** 2
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    with torch.no_grad():
        p, _ = body(rotation(v))
    return v.detach(), p, X


if __name__ == "__main__":  # ceiling of this step: the two-camera skeleton itself as input, judged after the detour over the replay body
    sys.path.insert(0, str(Path(__file__).resolve().parent / "audit"))
    from against_two_cameras import REF, names, score, tracks

    dev = "cuda" if len(sys.argv) > 1 and sys.argv[1] == "cuda" else "cpu"
    torch.set_num_threads(8)
    body, rows, raw = Arms(dev), [], []
    for c in names()[:40]:
        z = np.load(REF / f"{c['name']}.npz")
        P, C, g = torch.from_numpy(z["points"][:, :11]), z["conf"][:, :11], z["gap"][:, :11]
        ok = (C > 3.5) & (g < 0.03)
        if not ok[:, 5:7].all(1).mean() > 0.9 or len(P) < 40:
            continue
        P = P - P[:, 5:7].mean(1, keepdim=True)
        S = torch.from_numpy(np.where(ok, 0.01, 0.5)[..., None].repeat(3, -1).astype(np.float32))
        v, p, X = fit(body, P, S, fps=24.0)
        q = (p[:, [5, 6, 7, 8, 9, 10, 0]].cpu() * CAMERA).numpy()
        rows += tracks(c["name"], q, z["frame"])
    score(rows, "two-camera skeleton after the detour over the replay body (ceiling of the format)")
