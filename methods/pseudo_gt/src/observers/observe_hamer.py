"""Observation: HaMeR 3D Hand Pose & Palm Orientation Extractor (1 GPU process, conda env `hamer`).

Uses the exact same RTMW-derived square hand bounding boxes, left-hand horizontal flip & rotation averaging API as
`observe_hands.py` (WiLoR) so HaMeR and WiLoR are 100% directly comparable and fuseable on SO(3)!

Usage:
  conda activate hamer && python observe_hamer.py <corpus: sgnify|how2sign_pair|ehf> <split> [K=1] [step=1]
"""

import sys as _sys; from pathlib import Path as _Path; _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if p.name == 'src' and (p / '_paths.py').exists()))); import _paths  # noqa: E402,F401
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from clips import OUT, corpus, frames  # noqa: E402
from observe_hands import MEAN, STD, VIEWS, average, boxes, crops, log_so3  # noqa: E402

HAMER_ROOT = Path("/home/haipd/DexAvatar/hamer")
EHF_DIR = Path("/home/haipd/DexAvatar/data/EHF/EHF")


def load_hamer_model():
    cwd = os.getcwd()
    os.chdir(HAMER_ROOT)
    sys.path.insert(0, str(HAMER_ROOT))
    from hamer.models import DEFAULT_CHECKPOINT, load_hamer

    model, cfg = load_hamer(DEFAULT_CHECKPOINT)
    os.chdir(cwd)
    return model.cuda().eval(), cfg


@torch.no_grad()
def run_clip(model, f, box, K=1):
    T, mean, std = len(f), MEAN.cuda(), STD.cuda()
    pose, turn, sp, so, kp, xyz = (np.zeros((T, 2, *s), np.float32) for s in ((15, 3), (3,), (15,), (), (21, 2), (21, 3)))
    for a in range(0, T, 24):
        x = torch.from_numpy(np.stack(f[a : a + 24])).cuda().permute(0, 3, 1, 2).flip(1).float() / 255.0
        for z in (0, 1):
            b, H, G, P, X3 = torch.from_numpy(box[a : a + 24, z]).cuda(), [], [], [], []
            for scale, t in VIEWS[:K]:
                y = (crops(x, b, 2.0 * scale, t if z else -t, z == 0) - mean) / std
                with torch.autocast("cuda", dtype=torch.float16):
                    o = model.forward_step({"img": y}, train=False)
                H.append(o["pred_mano_params"]["hand_pose"].reshape(-1, 15, 3, 3).float())
                g = o["pred_mano_params"]["global_orient"].reshape(-1, 3, 3).float()
                c, s = np.cos(t), np.sin(t)
                back = torch.tensor([[c, -s, 0], [s, c, 0], [0, 0, 1]], device=g.device, dtype=g.dtype)
                G.append(back @ g)
                p = o["pred_keypoints_2d"].float() * 2.0 * scale * b[:, 2, None, None]
                p = p @ back[:2, :2].T
                if z == 0:
                    p = p * torch.tensor([-1.0, 1.0], device=p.device)
                P.append(p + b[:, None, :2])
                q3 = o["pred_keypoints_3d"].float() @ back.T
                X3.append((q3 - q3[:, :1]) * torch.tensor([1.0 if z else -1.0, 1.0, 1.0], device=q3.device))
            M, d = average(torch.stack(H))
            N, e = average(torch.stack(G))
            m = torch.tensor([1.0, 1.0, 1.0] if z else [1.0, -1.0, -1.0], device=M.device)
            q = slice(a, a + len(x))
            pose[q, z], turn[q, z] = (log_so3(M) * m).cpu(), (log_so3(N) * m).cpu()
            sp[q, z], so[q, z], kp[q, z] = d.cpu(), e.cpu(), torch.stack(P).mean(0).cpu()
            xyz[q, z] = torch.stack(X3).mean(0).cpu()
    return pose, turn, sp, so, kp, xyz


def main():
    name = sys.argv[1]
    split = sys.argv[2] if len(sys.argv) > 2 else "val"
    K = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    step = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    cname = name.replace("_pair", "")
    model, _ = load_hamer_model()

    out = OUT / "observations" / cname / split / f"hamer{K}"
    src = OUT / "observations" / cname / split / "points"
    out.mkdir(parents=True, exist_ok=True)
    todo = [c for c in corpus(name, split) if (src / f"{c['name']}.npz").exists() and not (out / f"{c['name']}.npz").exists()]
    print(f"observe_hamer {cname}/{split} K={K} step={step}: {len(todo)} clips to do", flush=True)
    t0, done, ahead, k = time.time(), 0, [], 0
    with ThreadPoolExecutor(6) as pool:
        while k < len(todo) or ahead:
            while k < len(todo) and len(ahead) < 8:
                ahead.append((todo[k], pool.submit(frames, todo[k]["video"], step)))
                k += 1
            c, fut = ahead.pop(0)
            f, p = fut.result(), np.load(src / f"{c['name']}.npz")
            box = boxes(p["points"], p["conf"])[::step]
            n = min(len(f), len(box))
            pose, turn, sp, so, kp, xyz = run_clip(model, f[:n], box[:n], K)
            np.savez(
                out / f"{c['name']}.npz",
                pose=pose.astype(np.float16), palm=turn.astype(np.float16),
                pose_spread=sp.astype(np.float16), palm_spread=so.astype(np.float16),
                points=kp.astype(np.float32), xyz=xyz.astype(np.float32), step=step,
            )
            done += n
            if k % 20 == 0 or (k == len(todo) and not ahead):
                print(f"  {k}/{len(todo)} clips | {done} frames | {done / max(time.time()-t0, 1e-6):.1f} fps", flush=True)


if __name__ == "__main__":
    main()
