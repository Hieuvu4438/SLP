"""Observation 5 (Ticket 7): Temporal video 3D body estimation via GVHMR (HMR2 ViT-H + Rotary Transformer). (one GPU process, env dexavatar)

Reuses existing RTMW-x person box & COCO-17 2D keypoints (skipping YOLO, ViTPose, and SLAM since signing cameras are static).
Stores compact incam SMPL-X pose [L, 66], betas [L, 10], transl [L, 3], and upper-body 7 joints [L, 7, 3] (~40 KB/clip).
usage:
  /home/haipd/miniconda3/envs/dexavatar/bin/python observe_gvhmr.py <corpus> <split> [step=1] [limit=0]
"""

import sys as _sys; from pathlib import Path as _Path; _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if p.name == 'src' and (p / '_paths.py').exists()))); import _paths  # noqa: E402,F401
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
GVHMR_ROOT = HERE.parents[3] / "outputs/pseudo_gt/lib/GVHMR"
sys.path[:0] = [str(GVHMR_ROOT), str(HERE)]
from clips import OUT, corpus, frames  # noqa: E402
from fuse_lifter import fast_smplx_ub  # noqa: E402

CKPT_DIR = OUT / "models/gvhmr"


def ensure_symlinks():
    """Ensure GVHMR's expected inputs/checkpoints paths point to our local SMPLX and downloaded weights."""
    inp = GVHMR_ROOT / "inputs/checkpoints"
    (inp / "body_models/smplx").mkdir(parents=True, exist_ok=True)
    smplx_dst = inp / "body_models/smplx/SMPLX_NEUTRAL.npz"
    if not smplx_dst.exists():
        smplx_dst.symlink_to("/home/haipd/smplx/models/smplx/SMPLX_NEUTRAL.npz")
    for sub in ("gvhmr", "hmr2"):
        dst = inp / sub
        if not dst.exists():
            dst.symlink_to(CKPT_DIR / sub)


def load_models():
    ensure_symlinks()
    import types
    if "hydra_zen" not in sys.modules:
        hz = types.ModuleType("hydra_zen")
        hz.builds = lambda *a, **kw: (lambda *x, **y: None)
        hz.store = types.SimpleNamespace(add_to_hydra_store=lambda *a, **kw: None)
        class _DummyStore:
            def store(self, *a, **kw): pass
            def __call__(self, *a, **kw): return lambda fn: fn
        hz.HydraStore = _DummyStore
        sys.modules["hydra_zen"] = hz
    if "wis3d" not in sys.modules:
        w3 = types.ModuleType("wis3d")
        w3.Wis3D = object
        sys.modules["wis3d"] = w3
    if "hmr4d.configs" not in sys.modules:
        hc = types.ModuleType("hmr4d.configs")
        hc.MainStore = types.SimpleNamespace(store=lambda *a, **kw: None)
        hc.builds = lambda *a, **kw: (lambda *x, **y: None)
        hc.register_store_gvhmr = lambda *a, **kw: None
        sys.modules["hmr4d.configs"] = hc

    from hmr4d.model.gvhmr.gvhmr_pl_demo import DemoPL
    from hmr4d.network.hmr2 import load_hmr2
    from omegaconf import OmegaConf

    hmr2 = load_hmr2(str(CKPT_DIR / "hmr2/epoch=10-step=25000.ckpt")).cuda().eval()

    cfg = OmegaConf.create({
        "_target_": "hmr4d.model.gvhmr.pipeline.gvhmr_pipeline.Pipeline",
        "args_denoiser3d": {
            "_target_": "hmr4d.network.gvhmr.relative_transformer.NetworkEncoderRoPE",
            "output_dim": 151, "max_len": 120, "cliffcam_dim": 3, "cam_angvel_dim": 6,
            "imgseq_dim": 1024, "latent_dim": 512, "num_layers": 12, "num_heads": 8,
            "mlp_ratio": 4.0, "pred_cam_dim": 3, "static_conf_dim": 6, "dropout": 0.1, "avgbeta": True,
        },
        "args": {
            "endecoder_opt": {
                "_target_": "hmr4d.model.gvhmr.utils.endecoder.EnDecoder",
                "stats_name": "MM_V1_AMASS_LOCAL_BEDLAM_CAM", "noise_pose_k": 10,
            },
            "normalize_cam_angvel": True, "weights": None, "static_conf": None,
        },
    })
    gvhmr = DemoPL(cfg)
    sd = torch.load(str(CKPT_DIR / "gvhmr/gvhmr_siga24_release.ckpt"), map_location="cpu")["state_dict"]
    miss, unexp = gvhmr.load_state_dict(sd, strict=False)
    print(f"Loaded GVHMR ckpt: missing={len(miss)}, unexpected={len(unexp)}", flush=True)
    if miss:
        print("  missing sample:", miss[:8], flush=True)
    gvhmr = gvhmr.cuda().eval()
    return hmr2, gvhmr


@torch.inference_mode()
def run_clip(hmr2, gvhmr, imgs_bgr, kp_pts, kp_conf, box_xyxy, batch_size=24):
    import cv2
    from hmr4d.network.hmr2.utils.preproc import IMAGE_MEAN, IMAGE_STD, crop_and_resize
    from hmr4d.utils.geo.hmr_cam import estimate_K, get_bbx_xys_from_xyxy, normalize_kp2d
    from hmr4d.utils.geo_transform import compute_cam_angvel

    n = min(len(imgs_bgr), len(kp_pts))
    imgs_rgb = np.stack([g[..., ::-1] for g in imgs_bgr[:n]])  # [n, H, W, 3] RGB uint8
    h, w = imgs_rgb.shape[1:3]

    # Constant clip box expanded slightly -> [n, 4] xyxy -> bbx_xys [n, 3]
    bbx_xyxy = torch.from_numpy(np.repeat(box_xyxy[None].astype(np.float32), n, 0))
    bbx_xys = get_bbx_xys_from_xyxy(bbx_xyxy, base_enlarge=1.2).float()

    # 1) HMR2 ViT-H features [n, 1024]
    gt_center = bbx_xys[:, :2].numpy()
    gt_size = bbx_xys[:, 2].numpy()
    imgs_list = []
    for i in range(n):
        d_f = gt_size[i] / 256.0 / 2.0
        im = cv2.GaussianBlur(imgs_rgb[i], (5, 5), (d_f - 1.0) / 2.0) if d_f > 1.1 else imgs_rgb[i]
        crop_im, _ = crop_and_resize(im, gt_center[i], gt_size[i], 256, enlarge_ratio=1.0)
        imgs_list.append(crop_im)
    imgs_crop = ((torch.from_numpy(np.stack(imgs_list)) / 255.0 - IMAGE_MEAN) / IMAGE_STD).permute(0, 3, 1, 2)
    feats = []
    for a in range(0, n, batch_size):
        xb = imgs_crop[a : a + batch_size].cuda(non_blocking=True)
        with torch.cuda.amp.autocast(dtype=torch.bfloat16):
            f_ = hmr2({"img": xb})
        feats.append(f_.float())
    f_imgseq = torch.cat(feats, 0)  # [n, 1024]

    # 2) COCO-17 keypoints from RTMW-x with confidence normalized to [0, 1]
    c17 = np.clip(kp_conf[:n, :17] / 8.0, 0.0, 1.0)[..., None]
    kp2d = torch.from_numpy(np.concatenate([kp_pts[:n, :17], c17], -1).astype(np.float32))

    # 3) Static camera intrinsics & zero angular velocity
    K_fullimg = estimate_K(w, h).repeat(n, 1, 1)
    R_w2c = torch.eye(3).repeat(n, 1, 1)
    cam_angvel = compute_cam_angvel(R_w2c)

    batch = {
        "length": torch.tensor([n], device="cuda"),
        "obs": normalize_kp2d(kp2d, bbx_xys)[None].cuda(),
        "bbx_xys": bbx_xys[None].cuda(),
        "K_fullimg": K_fullimg[None].cuda(),
        "cam_angvel": cam_angvel[None].cuda(),
        "f_imgseq": f_imgseq[None].cuda(),
    }
    # postproc=False avoids foot-locking IK on waist-cropped seated signers!
    out = gvhmr.pipeline.forward(batch, train=False, postproc=False, static_cam=True)
    incam = out["pred_smpl_params_incam"]
    go = incam["global_orient"][0].float().cpu().numpy()  # [n, 3]
    bp = incam["body_pose"][0].float().cpu().numpy()      # [n, 63]
    bt = incam["betas"][0].float().cpu().numpy()          # [n, 10]
    tr = incam["transl"][0].float().cpu().numpy()         # [n, 3]
    pose66 = np.concatenate([go, bp], -1).astype(np.float32)
    j7 = fast_smplx_ub(pose66, bt)  # [n, 7, 3]
    return pose66, bt, tr, j7


def main(name, split, step=1, limit=0):
    base = OUT / "observations" / name / split
    out = base / "gvhmr"
    out.mkdir(parents=True, exist_ok=True)
    only = os.environ.get("ONLY")
    todo = [
        c for c in corpus(name, split)
        if (base / "points" / f"{c['name']}.npz").exists()
        and not (out / f"{c['name']}.npz").exists()
        and (not only or (base / only / f"{c['name']}.npz").exists())
    ]
    if limit > 0:
        todo = todo[:limit]
    print(f"GVHMR {name}/{split} step={step}: {len(todo)} clips to do", flush=True)
    if not todo:
        return
    hmr2, gvhmr = load_models()
    t0, done, ahead, k = time.time(), 0, [], 0
    with ThreadPoolExecutor(4) as pool:
        while k < len(todo) or ahead:
            while k < len(todo) and len(ahead) < 6:
                ahead.append((todo[k], pool.submit(frames, todo[k]["video"], step)))
                k += 1
            c, fut = ahead.pop(0)
            f = fut.result()
            kp = np.load(base / "points" / f"{c['name']}.npz")
            pts = kp["points"][::step].astype(np.float32)
            cnf = kp["conf"][::step].astype(np.float32)
            pose66, bt, tr, j7 = run_clip(hmr2, gvhmr, f, pts, cnf, kp["box"])
            np.savez_compressed(
                out / f"{c['name']}.npz",
                pose=pose66.astype(np.float16),
                betas=bt.astype(np.float32),
                trans=tr.astype(np.float32),
                joints7=j7.astype(np.float32),
                step=np.int32(step),
            )
            done += len(j7)
            if k % 20 == 0 or k == len(todo):
                vram = torch.cuda.max_memory_allocated() / 1e9
                print(f"  {k}/{len(todo)} clips | {done} frames | {done / max(1e-6, time.time()-t0):.1f} fps | peak_VRAM={vram:.2f} GB", flush=True)
    print(f"done {done} frames in {(time.time()-t0)/60:.1f} min ({done / max(1e-6, time.time()-t0):.1f} fps)", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], *(int(v) for v in sys.argv[3:5]))
