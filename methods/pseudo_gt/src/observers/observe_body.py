"""Observation 3: whole-body SMPL-X pose, shape, metric joints and per-joint uncertainty from NLF-L. (one GPU process)

The person box comes from observe_points.py. Stored: body rotations, betas, translation, the free (non-parametric) joints and their uncertainty.
usage: observe_body.py <corpus> <split> [step=1] [first] [last]
"""

import sys as _sys; from pathlib import Path as _Path; _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if p.name == 'src' and (p / '_paths.py').exists()))); import _paths  # noqa: E402,F401
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torchvision  # noqa: F401  (registers the operators inside the exported model)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from clips import OUT, corpus, frames  # noqa: E402

MODEL = "/home/haipd/nlf_data/models/nlf_l_multi_0.3.2.torchscript"


@torch.inference_mode()
def clip(model, f, box, chunk=48):
    got, h, w = {}, *f[0].shape[:2]
    r = max(1, round(max(h, w) / 960))
    for a in range(0, len(f), chunk):
        x = torch.from_numpy(np.stack([g[..., ::-1] for g in f[a : a + chunk]])).cuda().permute(0, 3, 1, 2)
        b = torch.tensor([[box[0], box[1], box[2] - box[0], box[3] - box[1]]], dtype=torch.float32, device="cuda")
        p = model.estimate_smpl_batched(x, [b] * len(x), model_name="smplx", num_aug=1, internal_batch_size=chunk, antialias_factor=r)
        for k, v in p.items():
            if isinstance(v, (list, tuple)) and "vertices" not in k:
                got.setdefault(k, []).append(torch.stack([q[0] for q in v]).float().cpu().numpy())
    return {k: np.concatenate(v) for k, v in got.items()}


def main(name, split, step=1, lo=0, hi=10**9):
    out, src = (OUT / "observations" / name / split / k for k in ("body", "points"))
    out.mkdir(parents=True, exist_ok=True)
    todo = [c for c in corpus(name, split)[lo:hi] if (src / f"{c['name']}.npz").exists() and not (out / f"{c['name']}.npz").exists()]
    only = os.environ.get("ONLY")  # e.g. two_camera: only the clips that have this other result
    todo = [c for c in todo if not only or (src.parent / only / f"{c['name']}.npz").exists()]
    print(len(todo), "clips to do", flush=True)
    model = torch.jit.load(MODEL).cuda().eval()
    t0, done, ahead, k = time.time(), 0, [], 0
    with ThreadPoolExecutor(6) as pool:
        while k < len(todo) or ahead:
            while k < len(todo) and len(ahead) < 8:
                ahead.append((todo[k], pool.submit(frames, todo[k]["video"], step)))
                k += 1
            c, f = ahead.pop(0)
            f, p = f.result(), np.load(src / f"{c['name']}.npz")
            r = clip(model, f, p["box"])
            if not done:
                print({k: v.shape for k, v in r.items()}, flush=True)
            np.savez(out / f"{c['name']}.npz", pose=r["pose"][:, :66].astype(np.float16), jaw=r["pose"][:, 66:69].astype(np.float16), betas=r["betas"].astype(np.float32), trans=r["trans"].astype(np.float32),
                     joints=r["joints3d_nonparam"].astype(np.float32), doubt=r["joint_uncertainties"].astype(np.float16), step=step)
            done += len(f)
            if k % 20 == 0:
                print(k, "clips", done, "frames", round(done / (time.time() - t0), 1), "frames/s", flush=True)
    print("done", done, "frames", round(done / max(1e-9, time.time() - t0), 1), "frames/s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], *map(int, sys.argv[3:6]))
