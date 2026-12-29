"""Observation 2: finger rotations and palm orientation of both hands with their spread over several crops. (one GPU process, env wilor)

The hand box comes from the 2D points of observe_points.py, so a hand is always looked at; how far it can be trusted is stored, not decided here.
Every hand is read K times (crop size, small in-plane turn). The centre is the rotation average, the spread is the mean angle to it.
usage: python observe_hands.py <corpus> <split> [K=3] [step=1] [first] [last]
"""

import sys as _sys; from pathlib import Path as _Path; _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if p.name == 'src' and (p / '_paths.py').exists()))); import _paths  # noqa: E402,F401
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from clips import OUT, corpus, frames  # noqa: E402

WILOR = Path(os.environ.get("WILOR", "/home/haipd/DexAvatar/WiLoR"))
VIEWS = [(1.0, 0.0), (1.25, 0.2), (0.85, -0.2), (1.1, -0.35), (0.95, 0.35)]  # crop size factor, turn in radians
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def log_so3(R):
    """[...,3,3] -> axis-angle; safe near 0 and pi through quaternions"""
    m = R.reshape(-1, 3, 3)
    t = m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2]
    q = torch.stack([1 + t, 1 + 2 * m[:, 0, 0] - t, 1 + 2 * m[:, 1, 1] - t, 1 + 2 * m[:, 2, 2] - t], -1)
    a, b, c = m[:, 2, 1] - m[:, 1, 2], m[:, 0, 2] - m[:, 2, 0], m[:, 1, 0] - m[:, 0, 1]
    d, e, f = m[:, 1, 0] + m[:, 0, 1], m[:, 0, 2] + m[:, 2, 0], m[:, 2, 1] + m[:, 1, 2]
    rows = torch.stack([torch.stack([q[:, 0], a, b, c], -1), torch.stack([a, q[:, 1], d, e], -1), torch.stack([b, d, q[:, 2], f], -1), torch.stack([c, e, f, q[:, 3]], -1)], 1)
    q = F.normalize(rows[torch.arange(len(m), device=m.device), q.argmax(-1)], dim=-1)
    q = q * torch.where(q[:, :1] < 0, -1.0, 1.0)
    n = q[:, 1:].norm(dim=-1, keepdim=True)
    return (q[:, 1:] / n.clamp_min(1e-8) * 2 * torch.atan2(n, q[:, :1])).reshape(*R.shape[:-2], 3)


def average(R):
    """[K,...,3,3] -> chordal mean on SO(3) and the mean angle to it (degrees)"""
    u, _, v = torch.linalg.svd(R.mean(0).float())
    s = torch.ones_like(u[..., 0])
    s[..., 2] = torch.det(u @ v)
    M = u @ (s[..., None] * v)
    c = (torch.einsum("k...ij,...ij->k...", R.float(), M) - 1) / 2
    return M, torch.rad2deg(torch.acos(c.clamp(-1, 1))).mean(0)


def boxes(points, conf):
    """square hand boxes [T,2,3] (centre x, y, side) from the 21 points; the side is smoothed because a hand does not change size quickly"""
    out = np.zeros((len(points), 2, 3), np.float32)
    for z, s in enumerate((slice(91, 112), slice(112, 133))):
        p = points[:, s]
        lo, hi = p.min(1), p.max(1)
        side = (hi - lo).max(1)
        body = np.linalg.norm(points[:, 5] - points[:, 6], axis=-1)  # shoulder width in pixels
        side = np.clip(side, 0.18 * np.median(body), 0.75 * np.median(body))
        k = 9
        q = np.pad(side, k // 2, mode="edge")
        side = np.maximum(side, np.median(np.lib.stride_tricks.sliding_window_view(q, k), -1))
        out[:, z] = np.concatenate([(lo + hi) / 2, side[:, None]], 1)
    return out


def crops(x, box, scale, turn, flip):
    """x [h,w,3] uint8 on the GPU per item is avoided: x [n,3,h,w] float, box [n,3] -> [n,3,256,256]"""
    n, _, h, w = x.shape
    a = (torch.arange(256, device=x.device) + 0.5) / 256 - 0.5
    v, u = torch.meshgrid(a, a, indexing="ij")
    if flip:
        u = -u
    c, s = np.cos(turn), np.sin(turn)
    X, Y = c * u - s * v, s * u + c * v
    side = box[:, 2] * scale
    gx = (box[:, 0, None, None] + side[:, None, None] * X) / w * 2 - 1
    gy = (box[:, 1, None, None] + side[:, None, None] * Y) / h * 2 - 1
    return F.grid_sample(x, torch.stack([gx, gy], -1).to(x.dtype), mode="bilinear", align_corners=False)


def load():
    cwd = os.getcwd()
    os.chdir(WILOR)
    sys.path.insert(0, str(WILOR))
    from wilor.models import load_wilor

    model, cfg = load_wilor("./pretrained_models/wilor_final.ckpt", "./pretrained_models/model_config.yaml")
    os.chdir(cwd)
    return model.cuda().eval(), cfg


@torch.no_grad()
def clip(model, f, box, K, chunk=96):
    """f list of BGR frames -> pose [T,2,15,3], palm orientation [T,2,3], spreads, 2D points in pixels"""
    T, mean, std = len(f), MEAN.cuda(), STD.cuda()
    pose, turn, sp, so, kp, xyz = (np.zeros((T, 2, *s), np.float32) for s in ((15, 3), (3,), (15,), (), (21, 2), (21, 3)))
    for a in range(0, T, 32):
        x = torch.from_numpy(np.stack(f[a : a + 32])).cuda().permute(0, 3, 1, 2).flip(1).float() / 255
        for z in (0, 1):
            b, H, G, P, X3 = torch.from_numpy(box[a : a + 32, z]).cuda(), [], [], [], []
            for scale, t in VIEWS[:K]:
                y = (crops(x, b, 2.0 * scale, t if z else -t, z == 0) - mean) / std
                with torch.autocast("cuda", dtype=torch.float16):
                    o = model.forward_step({"img": y}, train=False)
                H.append(o["pred_mano_params"]["hand_pose"].reshape(-1, 15, 3, 3).float())
                g = o["pred_mano_params"]["global_orient"].reshape(-1, 3, 3).float()
                c, s = np.cos(t), np.sin(t)
                back = torch.tensor([[c, -s, 0], [s, c, 0], [0, 0, 1]], device=g.device, dtype=g.dtype)
                G.append(back @ g)
                p = o["pred_keypoints_2d"].float() * 2.0 * scale * b[:, 2, None, None]  # crop units, in the flipped and turned crop
                p = p @ back[:2, :2].T
                if z == 0:
                    p = p * torch.tensor([-1.0, 1.0], device=p.device)
                P.append(p + b[:, None, :2])
                q3 = o["pred_keypoints_3d"].float() @ back.T  # camera axes: right, down, away; metres
                X3.append((q3 - q3[:, :1]) * torch.tensor([1.0 if z else -1.0, 1.0, 1.0], device=q3.device))
            M, d = average(torch.stack(H))
            N, e = average(torch.stack(G))
            m = torch.tensor([1.0, 1.0, 1.0] if z else [1.0, -1.0, -1.0], device=M.device)  # the left hand was mirrored
            q = slice(a, a + len(x))
            pose[q, z], turn[q, z] = (log_so3(M) * m).cpu(), (log_so3(N) * m).cpu()
            sp[q, z], so[q, z], kp[q, z] = d.cpu(), e.cpu(), torch.stack(P).mean(0).cpu()
            xyz[q, z] = torch.stack(X3).mean(0).cpu()
    return pose, turn, sp, so, kp, xyz


def main(name, split, K=3, step=1, lo=0, hi=10**9):
    out, src = OUT / "observations" / name / split / f"hands{K}", OUT / "observations" / name / split / "points"
    out.mkdir(parents=True, exist_ok=True)
    todo = [c for c in corpus(name, split)[lo:hi] if (src / f"{c['name']}.npz").exists() and not (out / f"{c['name']}.npz").exists()]
    only = os.environ.get("ONLY")  # e.g. two_camera: only the clips that have this other result
    todo = [c for c in todo if not only or (src.parent / only / f"{c['name']}.npz").exists()]
    print(len(todo), "clips to do", flush=True)
    model, _ = load()
    t0, done, ahead, k = time.time(), 0, [], 0
    with ThreadPoolExecutor(6) as pool:
        while k < len(todo) or ahead:
            while k < len(todo) and len(ahead) < 8:
                ahead.append((todo[k], pool.submit(frames, todo[k]["video"], step)))
                k += 1
            c, f = ahead.pop(0)
            f, p = f.result(), np.load(src / f"{c['name']}.npz")
            box = boxes(p["points"], p["conf"])[::step]
            n = min(len(f), len(box))
            pose, turn, sp, so, kp, xyz = clip(model, f[:n], box[:n], K)
            np.savez(out / f"{c['name']}.npz", pose=pose.astype(np.float16), palm=turn.astype(np.float16), pose_spread=sp.astype(np.float16), palm_spread=so.astype(np.float16), points=kp.astype(np.float32), xyz=xyz.astype(np.float32), step=step)
            done += n
            if k % 20 == 0:
                print(k, "clips", done, "frames", round(done / (time.time() - t0), 1), "frames/s", flush=True)
    print("done", done, "frames", round(done / max(1e-9, time.time() - t0), 1), "frames/s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], *map(int, sys.argv[3:7]))
