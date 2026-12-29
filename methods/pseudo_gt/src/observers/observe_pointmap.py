"""Observation 4: dense human-centric 3D pointmap sampled at the 133 RTMW 2D keypoints (Sapiens2 0.4B Pointmap). (one GPU process)

Reads a pretrained Sapiens2 0.4B pointmap model (local checkpoint), runs on a portrait person crop matching 1024x768,
and samples per-keypoint 3D (X, Y, Z) coordinates plus local foreground/background depth separation (dz_contact = p85 - p20).
Stores only compact per-keypoint arrays (~50 KB/clip), never full HxW depth maps.
usage: observe_pointmap.py <corpus> <split> [step=1] [limit=0]
       NAMES=<file> restricts to clip names listed in file; ONLY=<folder> restricts to clips having that folder.
"""

import sys as _sys; from pathlib import Path as _Path; _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if p.name == 'src' and (p / '_paths.py').exists()))); import _paths  # noqa: E402,F401
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
SAPIENS2_ROOT = Path("/home/haipd/DexAvatar/sapiens2")
sys.path[:0] = [str(HERE), str(SAPIENS2_ROOT)]
from clips import OUT, corpus, frames  # noqa: E402

CFG = SAPIENS2_ROOT / "sapiens/dense/configs/pointmap/render_people/sapiens2_0.4b_pointmap_render_people-1024x768.py"
CKPT = Path("/home/haipd/DexAvatar/sapiens2_host/pointmap/sapiens2_0.4b_pointmap.safetensors")
TH, TW = 1024, 768  # model native H, W
MEAN = torch.tensor([123.675, 116.28, 103.53], dtype=torch.float32).view(1, 3, 1, 1)
STD = torch.tensor([58.395, 57.12, 57.375], dtype=torch.float32).view(1, 3, 1, 1)


def load_model(device="cuda:0"):
    os.environ.setdefault("SAPIENS_CHECKPOINT_ROOT", "/home/haipd/DexAvatar/sapiens2_host")
    from sapiens.dense.models import init_model

    model = init_model(str(CFG), str(CKPT), device=device)
    model.eval()
    return model


def person_crop_rect(box, img_h, img_w, pad=1.35):
    """Return integer crop (x0, y0, x1, y1) around person box with 3:4 portrait aspect ratio (TW:TH), clamped inside image."""
    cx, cy = 0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3])
    bw, bh = (box[2] - box[0]) * pad, (box[3] - box[1]) * pad
    # Match 3:4 aspect ratio (width : height = 768 : 1024)
    bh = max(bh, bw * TH / TW)
    bw = max(bw, bh * TW / TH)
    # Clamp size to image bounds
    if bh > img_h:
        bh = float(img_h)
        bw = min(float(img_w), bh * TW / TH)
    if bw > img_w:
        bw = float(img_w)
    x0 = int(round(np.clip(cx - bw / 2, 0, max(0, img_w - bw))))
    y0 = int(round(np.clip(cy - bh / 2, 0, max(0, img_h - bh))))
    x1 = int(round(min(img_w, x0 + bw)))
    y1 = int(round(min(img_h, y0 + bh)))
    return x0, y0, x1, y1


def prep_batch(imgs_bgr, rect):
    """Crop BGR frames to rect, resize keeping aspect ratio + zero-pad to (TH, TW), normalize RGB."""
    x0, y0, x1, y1 = rect
    ch, cw = y1 - y0, x1 - x0
    scale = min(TW / cw, TH / ch)
    nw, nh = int(round(cw * scale)), int(round(ch * scale))
    pad_l = (TW - nw) // 2
    pad_t = (TH - nh) // 2
    arr = np.zeros((len(imgs_bgr), TH, TW, 3), dtype=np.uint8)
    for i, im in enumerate(imgs_bgr):
        crop = im[y0:y1, x0:x1]
        resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_LINEAR)
        arr[i, pad_t : pad_t + nh, pad_l : pad_l + nw] = resized[..., ::-1]  # BGR -> RGB
    x = torch.from_numpy(arr).permute(0, 3, 1, 2).float()
    return x, dict(x0=x0, y0=y0, scale=scale, pad_l=pad_l, pad_t=pad_t)


def sample_keypoints(pm, pts_2d, meta, rad_med=4, rad_ctx=8):
    """pm [B, 3, TH, TW] metric pointmap on GPU, pts_2d [B, 133, 2] original image pixels ->
    xyz_med [B, 133, 3] (median in 9x9 patch),
    xyz_fg  [B, 133, 3] (mean of closest-30% Z pixels in 9x9 patch),
    dz_ctx  [B, 133]    (p85(Z) - p20(Z) in 17x17 patch: foreground-to-background separation).
    """
    B, _, H, W = pm.shape
    u = (pts_2d[..., 0] - meta["x0"]) * meta["scale"] + meta["pad_l"]
    v = (pts_2d[..., 1] - meta["y0"]) * meta["scale"] + meta["pad_t"]
    # Integer grid indices clamped inside [rad_ctx, W-1-rad_ctx]
    ui = torch.from_numpy(np.round(u).astype(np.int64)).to(pm.device).clamp(rad_ctx, W - 1 - rad_ctx)  # [B, 133]
    vi = torch.from_numpy(np.round(v).astype(np.int64)).to(pm.device).clamp(rad_ctx, H - 1 - rad_ctx)

    # Extract 9x9 patches around (ui, vi) -> [B, 133, 81, 3]
    off_m = torch.arange(-rad_med, rad_med + 1, device=pm.device)
    dy_m, dx_m = torch.meshgrid(off_m, off_m, indexing="ij")
    dy_m, dx_m = dy_m.reshape(1, 1, -1), dx_m.reshape(1, 1, -1)
    b_idx = torch.arange(B, device=pm.device).view(B, 1, 1)
    pm_hwc = pm.permute(0, 2, 3, 1)  # [B, H, W, 3]
    patch_m = pm_hwc[b_idx, vi[..., None] + dy_m, ui[..., None] + dx_m]  # [B, 133, 81, 3]
    xyz_med = patch_m.median(dim=2).values

    # Foreground closest-30% Z pixels in 9x9 patch (smallest Z = closest to camera)
    z_m = patch_m[..., 2]  # [B, 133, 81]
    k_fg = max(1, int(0.30 * z_m.shape[-1]))
    fg_idx = torch.topk(z_m, k_fg, dim=-1, largest=False).indices  # [B, 133, k_fg]
    xyz_fg = torch.gather(patch_m, 2, fg_idx[..., None].expand(-1, -1, -1, 3)).mean(dim=2)

    # Context 17x17 (step 2 -> 9x9 = 81 samples spanning +-8 px) for background-minus-foreground contact gap
    off_c = torch.arange(-rad_ctx, rad_ctx + 1, 2, device=pm.device)
    dy_c, dx_c = torch.meshgrid(off_c, off_c, indexing="ij")
    dy_c, dx_c = dy_c.reshape(1, 1, -1), dx_c.reshape(1, 1, -1)
    z_c = pm_hwc[b_idx, vi[..., None] + dy_c, ui[..., None] + dx_c, 2]  # [B, 133, 81]
    z_sort = z_c.sort(dim=-1).values
    n_c = z_sort.shape[-1]
    dz_ctx = z_sort[..., int(0.85 * n_c)] - z_sort[..., int(0.20 * n_c)]
    return xyz_med.float().cpu().numpy(), xyz_fg.float().cpu().numpy(), dz_ctx.float().cpu().numpy()


@torch.inference_mode()
def run_clip(model, imgs, pts, box, batch_size=4, full_frame=False):
    h, w = imgs[0].shape[:2]
    rect = (0, 0, w, h) if full_frame else person_crop_rect(box, h, w)
    mean, std = MEAN.cuda(), STD.cuda()
    n = min(len(imgs), len(pts))
    M, FG, DZ = [], [], []
    for a in range(0, n, batch_size):
        x, meta = prep_batch(imgs[a : a + batch_size], rect)
        x = (x.cuda(non_blocking=True) - mean) / std
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pm, scale = model(x)
            pm = (pm.float() / scale.float().view(-1, 1, 1, 1))
        m_, fg_, dz_ = sample_keypoints(pm, pts[a : a + len(x)], meta)
        M.append(m_); FG.append(fg_); DZ.append(dz_)
    return np.concatenate(M), np.concatenate(FG), np.concatenate(DZ), np.array(rect, np.int32)


def preflight(cid="46Cwjrd4ua4_15-2-rgb_front"):
    """1-clip VRAM, speed, and crop-vs-full-frame check against two-camera ground truth."""
    from audit.against_two_cameras import COCO, SMPLX, lay, reference, tracks, score

    c_all = {c["name"]: c for c in corpus("how2sign", "val")}
    c = c_all[cid]
    f = frames(c["video"], step=2)
    kp = np.load(OUT / f"observations/how2sign/val/points/{cid}.npz")
    pts = kp["points"][::2][: len(f)].astype(np.float32)
    torch.cuda.reset_peak_memory_stats()
    model = load_model()
    for mode, ff in [("person_crop", False), ("full_frame", True)]:
        t0 = time.time()
        xm, xfg, dz, rect = run_clip(model, f, pts, kp["box"].astype(float), batch_size=4, full_frame=ff)
        dt = time.time() - t0
        vram_gb = torch.cuda.max_memory_allocated() / 1e9
        print(f"[preflight {mode:11s}] {len(f)} frames in {dt:.2f}s ({len(f)/dt:.1f} fps), peak_VRAM={vram_gb:.2f} GB, rect={rect.tolist()}", flush=True)
        for tag, X in [("xyz_med", xm), ("xyz_fg", xfg)]:
            tr = tracks(cid, X[:, COCO].astype(float), np.arange(len(X)) * 2)
            score(tr, f"  Sapiens2-{mode}-{tag} on {cid}")


def main(name, split, step=1, limit=0, batch_size=4):
    base = OUT / "observations" / name / split
    out = base / "pointmap"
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
    print(f"pointmap {name}/{split} step={step}: {len(todo)} clips to do", flush=True)
    if not todo:
        return
    model = load_model()
    t0, done, ahead, k = time.time(), 0, [], 0
    with ThreadPoolExecutor(4) as pool:
        while k < len(todo) or ahead:
            while k < len(todo) and len(ahead) < 6:
                ahead.append((todo[k], pool.submit(frames, todo[k]["video"], step)))
                k += 1
            c, fut = ahead.pop(0)
            f = fut.result()
            kp = np.load(base / "points" / f"{c['name']}.npz")
            pts = kp["points"][::step][: len(f)].astype(np.float32)
            xm, xfg, dz, rect = run_clip(model, f[: len(pts)], pts, kp["box"].astype(float), batch_size=batch_size, full_frame=False)
            np.savez_compressed(
                out / f"{c['name']}.npz",
                xyz_med=xm.astype(np.float32),
                xyz_fg=xfg.astype(np.float32),
                dz_ctx=dz.astype(np.float16),
                rect=rect,
                step=np.int32(step),
            )
            done += len(pts)
            if k % 10 == 0 or k == len(todo):
                vram = torch.cuda.max_memory_allocated() / 1e9
                print(f"  {k}/{len(todo)} clips | {done} frames | {done / max(1e-6, time.time()-t0):.1f} fps | peak_VRAM={vram:.2f} GB", flush=True)
    print(f"done {done} frames in {(time.time()-t0)/60:.1f} min ({done / max(1e-6, time.time()-t0):.1f} fps)", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "preflight":
        preflight(*(sys.argv[2:3]))
    else:
        main(sys.argv[1], sys.argv[2], *(int(v) for v in sys.argv[3:7]))
