"""Observation: CVPR 2024 SMIRK 3D FLAME Facial Expression, Jaw & Eyelid Encoder. (1 GPU process, base env)

Uses the official `SMIRK_em1.pt` checkpoint (`georgeretsi/smirk`) with pure `timm` MobileNetV3 encoders (no PyTorch3D
or MediaPipe required!), cropping faces directly from our cached RTMW-x 68 facial landmarks (scale=1.4, 224x224 RGB)
or EHF's 68 OpenPose landmarks. Runs at >150 fps on GPU (< 1.5 GB VRAM).

Outputs compact `.npz` per clip (`outputs/pseudo_gt/observations/<corpus>/<split>/smirk/<name>.npz`):
  - expr   [T, 50] float16  (FLAME / SMPL-X compatible expression basis coefficients)
  - jaw    [T, 3]  float16  (jaw axis-angle: jaw_x >= 0, jaw_y/z in [-0.2, 0.2])
  - eyelid [T, 2]  float16  (left/right eyelid closure in [0, 1])
  - pose   [T, 3]  float16  (head pose rotvec predicted by SMIRK PoseEncoder)
  - step   int

Usage:
  python observe_smirk.py <corpus: sgnify|how2sign_pair|how2sign|csl|ehf> <split> [step=1]
"""

import sys as _sys; from pathlib import Path as _Path; _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if p.name == 'src' and (p / '_paths.py').exists()))); import _paths  # noqa: E402,F401
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from clips import OUT, corpus, frames  # noqa: E402

CKPT_DIR = OUT / "models/smirk"
CKPT_PATH = CKPT_DIR / "SMIRK_em1.pt"
GDRIVE_ID = "1T65uEd9dVLHgVw5KiUYL66NUee-MCzoE"
EHF_DIR = Path("/home/haipd/DexAvatar/data/EHF/EHF")


def _create_backbone(name):
    bb = timm.create_model(name, pretrained=False, features_only=True)
    return bb, bb.feature_info[-1]["num_chs"]


class PoseEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder, d = _create_backbone("tf_mobilenetv3_small_minimal_100")
        self.pose_cam_layers = nn.Sequential(nn.Linear(d, 6))

    def forward(self, img):
        f = F.adaptive_avg_pool2d(self.encoder(img)[-1], (1, 1)).flatten(1)
        pc = self.pose_cam_layers(f)
        return {"pose_params": pc[..., :3], "cam": pc[..., 3:]}


class ShapeEncoder(nn.Module):
    def __init__(self, n_shape=300):
        super().__init__()
        self.encoder, d = _create_backbone("tf_mobilenetv3_large_minimal_100")
        self.shape_layers = nn.Sequential(nn.Linear(d, n_shape))

    def forward(self, img):
        f = F.adaptive_avg_pool2d(self.encoder(img)[-1], (1, 1)).flatten(1)
        return {"shape_params": self.shape_layers(f)}


class ExpressionEncoder(nn.Module):
    def __init__(self, n_exp=50):
        super().__init__()
        self.encoder, d = _create_backbone("tf_mobilenetv3_large_minimal_100")
        self.expression_layers = nn.Sequential(nn.Linear(d, n_exp + 2 + 3))
        self.n_exp = n_exp

    def forward(self, img):
        f = F.adaptive_avg_pool2d(self.encoder(img)[-1], (1, 1)).flatten(1)
        p = self.expression_layers(f)
        return {
            "expression_params": p[..., : self.n_exp],
            "eyelid_params": torch.clamp(p[..., self.n_exp : self.n_exp + 2], 0.0, 1.0),
            "jaw_params": torch.cat([
                F.relu(p[..., self.n_exp + 2 : self.n_exp + 3]),
                torch.clamp(p[..., self.n_exp + 3 : self.n_exp + 5], -0.2, 0.2),
            ], dim=-1),
        }


class SmirkEncoder(nn.Module):
    def __init__(self, n_exp=50, n_shape=300):
        super().__init__()
        self.pose_encoder = PoseEncoder()
        self.shape_encoder = ShapeEncoder(n_shape=n_shape)
        self.expression_encoder = ExpressionEncoder(n_exp=n_exp)

    def forward(self, img):
        out = {}
        out.update(self.pose_encoder(img))
        out.update(self.expression_encoder(img))
        return out


def ensure_checkpoint():
    if CKPT_PATH.exists() and CKPT_PATH.stat().st_size > 10_000_000:
        return CKPT_PATH
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading SMIRK_em1.pt -> {CKPT_PATH}...", flush=True)
    # Try gdown first, fallback to python gdown
    try:
        subprocess.run(["gdown", "--id", GDRIVE_ID, "-O", str(CKPT_PATH)], check=True)
    except Exception:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gdown"], check=True)
        subprocess.run([sys.executable, "-m", "gdown", "--id", GDRIVE_ID, "-O", str(CKPT_PATH)], check=True)
    assert CKPT_PATH.exists() and CKPT_PATH.stat().st_size > 10_000_000, f"Download failed: {CKPT_PATH}"
    print(f"Downloaded SMIRK_em1.pt ({CKPT_PATH.stat().st_size / 1e6:.1f} MB)", flush=True)
    return CKPT_PATH


def load_smirk():
    ckpt_p = ensure_checkpoint()
    enc = SmirkEncoder().cuda().eval()
    sd = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    enc_sd = {k.replace("smirk_encoder.", ""): v for k, v in sd.items() if "smirk_encoder." in k}
    if not enc_sd:
        enc_sd = sd
    missing, unexpected = enc.load_state_dict(enc_sd, strict=False)
    print(f"Loaded SmirkEncoder: missing={len(missing)}, unexpected={len(unexpected)}", flush=True)
    return enc


def face_crop_224(bgr, lmk68, scale=1.4):
    """Official SMIRK square face crop (scale=1.4, 224x224 RGB float32 in [0, 1])."""
    h, w = bgr.shape[:2]
    lo = lmk68.min(0)
    hi = lmk68.max(0)
    old_size = 0.5 * ((hi[0] - lo[0]) + (hi[1] - lo[1]))
    cx, cy = 0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1])
    size = max(old_size * scale, 24.0)
    src = np.array([
        [cx - size / 2.0, cy - size / 2.0],
        [cx - size / 2.0, cy + size / 2.0],
        [cx + size / 2.0, cy - size / 2.0],
    ], dtype=np.float32)
    dst = np.array([[0.0, 0.0], [0.0, 223.0], [223.0, 0.0]], dtype=np.float32)
    M = cv2.getAffineTransform(src, dst)
    crop = cv2.warpAffine(bgr, M, (224, 224), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return rgb


@torch.no_grad()
def run_ehf(enc):
    out_dir = OUT / "observations/ehf/val/smirk"
    out_dir.mkdir(parents=True, exist_ok=True)
    t0, n_ok = time.time(), 0
    for i in range(1, 101):
        of = out_dir / f"{i:02d}.npz"
        if of.exists():
            n_ok += 1
            continue
        img_p = EHF_DIR / f"{i:02d}_img.jpg"
        jnt_p = EHF_DIR / f"{i:02d}_2Djnt.json"
        if not img_p.exists() or not jnt_p.exists():
            continue
        j = json.load(open(jnt_p))
        if not j.get("people"):
            continue
        f70 = np.asarray(j["people"][0]["face_keypoints_2d"], np.float32).reshape(-1, 3)
        if len(f70) < 68 or f70[:68, 2].mean() < 0.1:
            continue
        bgr = cv2.imread(str(img_p))
        rgb = face_crop_224(bgr, f70[:68, :2], scale=1.4)
        x = torch.from_numpy(rgb).permute(2, 0, 1)[None].cuda()
        o = enc(x)
        np.savez(
            of,
            expr=o["expression_params"].cpu().numpy().astype(np.float16),
            jaw=o["jaw_params"].cpu().numpy().astype(np.float16),
            eyelid=o["eyelid_params"].cpu().numpy().astype(np.float16),
            pose=o["pose_params"].cpu().numpy().astype(np.float16),
            step=1,
        )
        n_ok += 1
    print(f"EHF SMIRK done: {n_ok}/100 images in {time.time() - t0:.1f}s", flush=True)


@torch.no_grad()
def run_corpus(enc, name, split, step=1):
    cname = name.replace("_pair", "")
    src = OUT / "observations" / cname / split / "points"
    out = OUT / "observations" / cname / split / "smirk"
    out.mkdir(parents=True, exist_ok=True)
    todo = [c for c in corpus(name, split) if (src / f"{c['name']}.npz").exists() and not (out / f"{c['name']}.npz").exists()]
    print(f"observe_smirk {cname}/{split} (step={step}): {len(todo)} clips to do", flush=True)
    t0, done, ahead, k = time.time(), 0, [], 0
    with ThreadPoolExecutor(6) as pool:
        while k < len(todo) or ahead:
            while k < len(todo) and len(ahead) < 8:
                ahead.append((todo[k], pool.submit(frames, todo[k]["video"], step)))
                k += 1
            c, fut = ahead.pop(0)
            fs = fut.result()
            pts = np.load(src / f"{c['name']}.npz")["points"][::step]
            n = min(len(fs), len(pts))
            crops = np.stack([face_crop_224(fs[t], pts[t, 23:91], scale=1.4) for t in range(n)])
            expr_l, jaw_l, eye_l, pose_l = [], [], [], []
            for a in range(0, n, 64):
                x = torch.from_numpy(crops[a : a + 64]).permute(0, 3, 1, 2).cuda()
                o = enc(x)
                expr_l.append(o["expression_params"].cpu().numpy())
                jaw_l.append(o["jaw_params"].cpu().numpy())
                eye_l.append(o["eyelid_params"].cpu().numpy())
                pose_l.append(o["pose_params"].cpu().numpy())
            np.savez(
                out / f"{c['name']}.npz",
                expr=np.concatenate(expr_l, 0).astype(np.float16),
                jaw=np.concatenate(jaw_l, 0).astype(np.float16),
                eyelid=np.concatenate(eye_l, 0).astype(np.float16),
                pose=np.concatenate(pose_l, 0).astype(np.float16),
                step=step,
            )
            done += n
            if (k % 25 == 0) or (k == len(todo) and not ahead):
                print(f"  {k}/{len(todo)} clips | {done} frames | {done / max(time.time()-t0, 1e-6):.1f} fps", flush=True)


def main():
    name = sys.argv[1]
    split = sys.argv[2] if len(sys.argv) > 2 else "val"
    step = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    enc = load_smirk()
    if name == "ehf":
        run_ehf(enc)
    else:
        run_corpus(enc, name, split, step)


if __name__ == "__main__":
    main()
