"""Observation: SMPLer-X-H32 Whole-Body 3D Mesh Extractor (1 GPU process, conda env `smpler_x`).

Uses our cached RTMW person bounding boxes (skipping slow mmdet) and runs official `smpler_x_h32.pth.tar` in batches,
saving compact SMPL-X parameters (root, body, lhand, rhand, jaw, expr, betas, cam_trans) to
`outputs/pseudo_gt/observations/<corpus>/<split>/smplerx/<name>.npz`.
Enables exact SMPLer-X-H32, BLANC (repro), and SOKE-style SGNify (repro) benchmarks on identical frames!

Usage:
  conda activate smpler_x && python observe_smplerx.py <corpus: sgnify|how2sign_pair|ehf> <split> [step=1]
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
import torchvision.transforms as transforms

sys.path.insert(0, str(Path(__file__).resolve().parent))
from clips import OUT, corpus, frames  # noqa: E402

SMPLERX_DIR = Path("/home/haipd/DexAvatar/SMPLer-X")
CKPT_PATH = Path("/home/haipd/DexAvatar/checkpoints/smpler_x_h32.pth.tar")
EHF_DIR = Path("/home/haipd/DexAvatar/data/EHF/EHF")


def load_smplerx():
    cwd = os.getcwd()
    os.chdir(SMPLERX_DIR / "main")
    for p in (SMPLERX_DIR / "main", SMPLERX_DIR / "data", SMPLERX_DIR / "common"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    from config import cfg

    cfg.get_config_fromfile(str(SMPLERX_DIR / "main/config/config_smpler_x_h32.py"))
    cfg.update_test_config("EHF", "agora_model", shapy_eval_split=None, pretrained_model_path=str(CKPT_PATH), use_cache=False)
    cfg.update_config(1, "output/tmp_pseudo_gt")
    from base import Demoer
    from utils.preprocessing import generate_patch_image, process_bbox

    demoer = Demoer()
    demoer._make_model()
    demoer.model.eval()
    os.chdir(cwd)
    return demoer, cfg, process_bbox, generate_patch_image


def person_bbox_from_rtmw(pts_frame, conf_frame, w, h):
    """Build [x, y, bw, bh] person bbox from RTMW-x keypoints (upper-body friendly for half-body signing crops)."""
    ok = conf_frame > 1.5
    if ok.sum() < 5:
        return np.array([0.0, 0.0, float(w), float(h)], np.float32)
    p = pts_frame[ok]
    x0, y0 = p[:, 0].min(), p[:, 1].min()
    x1, y1 = p[:, 0].max(), p[:, 1].max()
    bw, bh = max(x1 - x0, 60.0), max(y1 - y0, 80.0)
    # Pad slightly so head/hands stay cleanly inside crop
    x0 = max(0.0, x0 - 0.15 * bw)
    y0 = max(0.0, y0 - 0.12 * bh)
    x1 = min(float(w), x1 + 0.15 * bw)
    y1 = min(float(h), y1 + 0.15 * bh)
    return np.array([x0, y0, max(x1 - x0, 40.0), max(y1 - y0, 60.0)], np.float32)


@torch.no_grad()
def run_frames(demoer, cfg, process_bbox, generate_patch_image, bgr_list, bboxes_xywh, bs=16):
    tf = transforms.ToTensor()
    N = len(bgr_list)
    keys = ("root", "body", "lhand", "rhand", "jaw", "expr", "betas", "trans")
    out_buf = {k: [] for k in keys}
    for a in range(0, N, bs):
        batch_imgs = []
        for i in range(a, min(N, a + bs)):
            rgb = bgr_list[i][:, :, ::-1].astype(np.float32)
            h, w = rgb.shape[:2]
            bb = process_bbox(bboxes_xywh[i], w, h)
            patch, _, _ = generate_patch_image(rgb, bb, 1.0, 0.0, False, cfg.input_img_shape)
            batch_imgs.append(tf(patch.astype(np.float32)) / 255.0)
        x = torch.stack(batch_imgs).cuda()
        o = demoer.model({"img": x}, {}, {}, "test")
        out_buf["root"].append(o["smplx_root_pose"].cpu().numpy())
        out_buf["body"].append(o["smplx_body_pose"].cpu().numpy())
        out_buf["lhand"].append(o["smplx_lhand_pose"].cpu().numpy())
        out_buf["rhand"].append(o["smplx_rhand_pose"].cpu().numpy())
        out_buf["jaw"].append(o["smplx_jaw_pose"].cpu().numpy())
        out_buf["expr"].append(o["smplx_expr"].cpu().numpy())
        out_buf["betas"].append(o["smplx_shape"].cpu().numpy())
        out_buf["trans"].append(o["cam_trans"].cpu().numpy())
    return {k: np.concatenate(v, 0) for k, v in out_buf.items()}


def run_ehf(demoer, cfg, process_bbox, generate_patch_image):
    ehf_json = json.load(open(EHF_DIR.parent / "EHF.json"))
    ann_by_id = {a["image_id"]: a for a in ehf_json["annotations"]}
    out_dir = OUT / "observations/ehf/val/smplerx"
    out_dir.mkdir(parents=True, exist_ok=True)
    t0, n_ok = time.time(), 0
    for im in ehf_json["images"]:
        idx = im["id"] + 1
        of = out_dir / f"{idx:02d}.npz"
        if of.exists():
            n_ok += 1
            continue
        bgr = cv2.imread(str(EHF_DIR / f"{idx:02d}_img.jpg"))
        bb = np.asarray(ann_by_id[im["id"]]["body_bbox"], np.float32)
        res = run_frames(demoer, cfg, process_bbox, generate_patch_image, [bgr], [bb], bs=1)
        np.savez(of, **{k: v.astype(np.float32) for k, v in res.items()}, step=1)
        n_ok += 1
    print(f"EHF SMPLer-X done: {n_ok}/100 in {time.time() - t0:.1f}s", flush=True)


def main():
    name = sys.argv[1]
    split = sys.argv[2] if len(sys.argv) > 2 else "val"
    step = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    demoer, cfg, process_bbox, generate_patch_image = load_smplerx()
    if name == "ehf":
        run_ehf(demoer, cfg, process_bbox, generate_patch_image)
        return

    cname = name.replace("_pair", "")
    src = OUT / "observations" / cname / split / "points"
    out = OUT / "observations" / cname / split / "smplerx"
    out.mkdir(parents=True, exist_ok=True)
    todo = [c for c in corpus(name, split) if (src / f"{c['name']}.npz").exists() and not (out / f"{c['name']}.npz").exists()]
    print(f"observe_smplerx {cname}/{split} (step={step}): {len(todo)} clips to do", flush=True)
    t0, done, ahead, k = time.time(), 0, [], 0
    with ThreadPoolExecutor(6) as pool:
        while k < len(todo) or ahead:
            while k < len(todo) and len(ahead) < 6:
                ahead.append((todo[k], pool.submit(frames, todo[k]["video"], step)))
                k += 1
            c, fut = ahead.pop(0)
            fs = fut.result()
            kp = np.load(src / f"{c['name']}.npz")
            pts, cnf = kp["points"][::step], kp["conf"][::step]
            n = min(len(fs), len(pts))
            h, w = fs[0].shape[:2]
            bbs = [person_bbox_from_rtmw(pts[t], cnf[t], w, h) for t in range(n)]
            res = run_frames(demoer, cfg, process_bbox, generate_patch_image, fs[:n], bbs, bs=16)
            np.savez(
                out / f"{c['name']}.npz",
                root=res["root"].astype(np.float16),
                body=res["body"].astype(np.float16),
                lhand=res["lhand"].astype(np.float16),
                rhand=res["rhand"].astype(np.float16),
                jaw=res["jaw"].astype(np.float16),
                expr=res["expr"].astype(np.float16),
                betas=res["betas"].astype(np.float32),
                trans=res["trans"].astype(np.float32),
                step=step,
            )
            done += n
            if k % 15 == 0 or (k == len(todo) and not ahead):
                print(f"  {k}/{len(todo)} clips | {done} frames | {done / max(time.time()-t0, 1e-6):.1f} fps", flush=True)


if __name__ == "__main__":
    main()
