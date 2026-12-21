"""Standalone CPU-only 3D SMPL-X side-by-side mesh & hand-closeup renderer for CAF-Sign vs Ground Truth.

Produces studio-quality H.264 MP4 videos (`1440x900`) and 4-keyframe comparison JPG strips
inside `methods/chereme_anchor_flow/outputs/vis/` with ZERO GPU usage (safe alongside training).
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from numba import njit

from slp.data.sign_smplx import load_sign_smplx_split
from slp.evaluation.metrics import soke_protocol_scores
from slp.evaluation.smplx_fk import SMPLXJoints

from .codec import KinemaCheremeCodec, LatentStandardizer
from .flow_llm import (
    DEFAULT_QWEN_PATH,
    CheremeAnchorFlowLLM,
    Qwen3TokenizerAdapter,
    make_proprio_feedback_fn,
    sample_smooth_gp_noise,
    stable_seed,
)
from .geometry import KinemaSMPLX

CORPORA = {
    "phoenix": ("configs/data/phoenix_smplx.yaml", 0, 25),
    "csl": ("configs/data/csl_smplx.yaml", 1, 25),
    "how2sign": ("configs/data/how2sign_smplx_soke.yaml", 2, 24),
}


@njit
def _rasterize_mesh(v, faces, colors, w, h, cx, cy, scale):
    image = np.full((h, w, 3), 244, np.uint8)
    zbuf = np.full((h, w), -10.0, np.float32)
    normal = np.zeros_like(v)
    for i, j, k in faces:
        a, b, c = v[j, 0] - v[i, 0], v[j, 1] - v[i, 1], v[j, 2] - v[i, 2]
        d, e, f = v[k, 0] - v[i, 0], v[k, 1] - v[i, 1], v[k, 2] - v[i, 2]
        for q in (i, j, k):
            normal[q, 0] += b * f - c * e
            normal[q, 1] += c * d - a * f
            normal[q, 2] += a * e - b * d
    light = np.empty(len(v), np.float32)
    for q in range(len(v)):
        a, b, c = normal[q]
        length = (a * a + b * b + c * c + 1e-22) ** 0.5
        light[q] = (
            0.47
            + 0.60 * max(0.0, (-0.42 * a + 0.65 * b + 0.63 * c) / length)
            + 0.12 * max(0.0, a / length)
        )
    for n in range(len(faces)):
        i, j, k = faces[n]
        x = (v[i, 0] - cx) * scale + w / 2
        y = (cy - v[i, 1]) * scale + h / 2
        a = (v[j, 0] - v[i, 0]) * scale
        b = (v[i, 1] - v[j, 1]) * scale
        c = (v[k, 0] - v[i, 0]) * scale
        d = (v[i, 1] - v[k, 1]) * scale
        det = a * d - b * c
        if abs(det) < 1e-8:
            continue
        for py in range(max(0, int(y + min(0.0, b, d))), min(h, 1 + int(y + max(0.0, b, d)))):
            for px in range(max(0, int(x + min(0.0, a, c))), min(w, 1 + int(x + max(0.0, a, c)))):
                u = ((px - x) * d - (py - y) * c) / det
                t = ((py - y) * a - (px - x) * b) / det
                s = 1.0 - u - t
                if min(s, t, u) < -1e-5:
                    continue
                z = v[i, 2] * s + v[j, 2] * u + v[k, 2] * t
                if z <= zbuf[py, px]:
                    continue
                zbuf[py, px] = z
                intensity = light[i] * s + light[j] * u + light[k] * t
                for m in range(3):
                    image[py, px, m] = min(255.0, colors[n, m] * intensity)
    return image


@torch.no_grad()
def _smplx_vertices(fk: SMPLXJoints, seq_norm: np.ndarray) -> np.ndarray:
    chunks = []
    for part in np.array_split(seq_norm, 1 + len(seq_norm) // 64):
        f = torch.as_tensor(part, dtype=torch.float32, device=fk.device) * fk.std + fk.mean
        z = torch.zeros(len(f), 3, device=fk.device)
        o = fk.layer(
            betas=fk.shape.expand(len(f), -1),
            global_orient=z,
            body_pose=torch.cat([z.repeat(1, 11), f[:, :30]], dim=1),
            left_hand_pose=f[:, 30:75],
            right_hand_pose=f[:, 75:120],
            jaw_pose=f[:, 120:123],
            leye_pose=z,
            reye_pose=z,
            expression=f[:, 123:],
        )
        chunks.append((o.vertices - o.joints[:, :1]).cpu().numpy().astype(np.float32))
    return np.concatenate(chunks, axis=0)


def _put_text(im, text, x, y, size=0.6, color=(237, 242, 250)):
    cv2.putText(im, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)


def _render_panel(v, faces, seg, accent):
    cols = np.full((len(v), 3), [54, 89, 121], np.float32)
    for key in ("head", "neck", "leftEye", "rightEye", "rightHand", "leftHand", "leftHandIndex1", "rightHandIndex1"):
        cols[seg[key]] = [226, 166, 116]
    cols[seg["eyeballs"]] = [60, 62, 64]
    img = np.full((900, 720, 3), [20, 35, 54], np.uint8)
    fcol = cols[faces].mean(1)
    img[68:626, 8:712] = _rasterize_mesh(v, faces, fcol, 704, 558, 0.0, 0.31, 518.0)
    for i, side in enumerate(["right", "left"]):
        idx = seg[side + "Hand"] + seg[side + "HandIndex1"]
        mask = np.zeros(len(v), dtype=np.bool_)
        mask[idx] = True
        sub = mask[faces].any(1)
        cx, cy, _ = (v[idx].min(0) + v[idx].max(0)) / 2.0
        off = 8 + 354 * i
        img[659:889, off : off + 350] = _rasterize_mesh(v, faces[sub], fcol[sub], 350, 230, cx, cy, 875.0)
        _put_text(img, side.upper() + " HAND", off + 10, 648, 0.48)
    img[64:68, 8:712] = accent
    return img


@torch.no_grad()
def generate_samples_cpu(
    corpus: str,
    codec_pt: Path,
    ckpt_pt: Path,
    indices: list[int],
    *,
    steps_ode: int = 6,
    cfg_scale: float = 1.0,
) -> list[dict]:
    dev = torch.device("cpu")
    yaml_p, lang_id, fps = CORPORA[corpus]
    cfg = yaml.safe_load(Path(yaml_p).read_text())
    sp = load_sign_smplx_split(cfg, "val")

    uc = torch.load(codec_pt, map_location="cpu", weights_only=True)
    ck = torch.load(ckpt_pt, map_location="cpu", weights_only=True)
    fk_caf = KinemaSMPLX().to(dev).eval()
    codec = KinemaCheremeCodec(**uc["codec_cfg"]).to(dev).eval()
    codec.load_state_dict(ck["codec"] if "codec" in ck else uc["codec"], strict=True)
    scale = LatentStandardizer(dim=codec.latent_dim).to(dev).eval()
    scale.load_state_dict(uc["standardizer"], strict=True)
    tok = Qwen3TokenizerAdapter(DEFAULT_QWEN_PATH, max_length=128)
    llm = CheremeAnchorFlowLLM(DEFAULT_QWEN_PATH, **ck["llm_cfg"]).to(dev).eval()
    llm.load_saved_state_dict(ck["llm"])
    # Cast Qwen3 to FP32 on CPU for fast/accurate CPU inference
    llm.qwen.float()
    prop_fn = make_proprio_feedback_fn(codec, scale, fk_caf) if llm.use_proprio_feedback else None

    results = []
    for idx in indices:
        item = sp.inputs[idx]
        gt = np.asarray(sp.targets[idx], dtype=np.float32)
        tids, tmask = tok.encode_batch([item["text"]], device=dev)
        lg = torch.tensor([lang_id], dtype=torch.long, device=dev)
        dur = llm.predict_duration(tids, tmask, lg)
        u_i = int(torch.round(dur["total_units"]).long().clamp(10, 100).item())
        pmask = torch.ones((1, u_i), dtype=torch.bool, device=dev)
        g = torch.Generator(device=dev).manual_seed(stable_seed(f"{corpus}:{item['name']}", 0, 0))
        noise = sample_smooth_gp_noise((1, u_i, llm.latent_dim), device=dev, ell=llm.gp_ell, generator=g)
        y_gen = llm.sample(tids, tmask, lg, pmask, steps=steps_ode, cfg_scale=cfg_scale, noise=noise, proprio_fn=prop_fn, tok_dur=dur["tok_dur"], h_text=dur["h_text"])
        dec = codec.decode(scale.inverse(y_gen, pmask), pmask, fk_caf)
        pred = dec.pose_133[0, : u_i * codec.stride].float().cpu().numpy().copy()
        sc = soke_protocol_scores([pred], [gt])
        results.append(
            {
                "corpus": corpus,
                "idx": idx,
                "name": item["name"],
                "text": item["text"],
                "fps": fps,
                "gt": gt,
                "pred": pred,
                "body_jpe": round(float(sc["jpe_body"][0]), 3),
                "hand_jpe": round(float(0.5 * (sc["jpe_lhand"][0] + sc["jpe_rhand"][0])), 3),
                "pa_hand": round(float(0.5 * (sc["pa_lhand"][0] + sc["pa_rhand"][0])), 3),
            }
        )
        print(
            f"[gen {corpus} idx={idx}] {item['name']} | len gt={len(gt)} pred={len(pred)} | Body={results[-1]['body_jpe']} Hand={results[-1]['hand_jpe']} PA-H={results[-1]['pa_hand']}",
            flush=True,
        )
    return results


def render_clip(fk: SMPLXJoints, seg: dict, rec: dict, out_dir: Path, rank_id: int) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_name = rec["name"].replace("/", "_")
    stem = f"caf_{rec['corpus']}_val{rank_id:02d}_{safe_name}"
    mp4_path = out_dir / f"{stem}.mp4"
    strip_path = out_dir / f"{stem}_keyframes.jpg"

    faces = np.asarray(fk.layer.faces, dtype=np.int32)
    vs = [_smplx_vertices(fk, rec["gt"]), _smplx_vertices(fk, rec["pred"])]
    n_frames = max(len(vs[0]), len(vs[1]))
    fps = rec["fps"]

    proc = subprocess.Popen(
        [
            "ffmpeg", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1440x900", "-r", str(fps), "-i", "-",
            "-c:v", "libx264", "-threads", "4", "-preset", "veryfast", "-crf", "16",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(mp4_path),
        ],
        stdin=subprocess.PIPE,
    )
    still = [None, None]
    key_frames_idx = set(np.linspace(int(0.18 * n_frames), int(0.84 * n_frames), 4).round().astype(int).tolist())
    strip_imgs = []

    for t in range(n_frames):
        parts = []
        for j, (v, title, accent) in enumerate(
            zip(
                vs,
                ["Ground Truth (SMPL-X)", f"CAF-Sign (6-step) B:{rec['body_jpe']:.2f} H:{rec['hand_jpe']:.2f}"],
                [(81, 217, 189), (255, 173, 75)],
            )
        ):
            if t < len(v):
                still[j] = _render_panel(v[t], faces, seg, accent)
            img = still[j].copy()
            _put_text(img, title, 18, 38, 0.72, accent)
            _put_text(img, f"{rec['corpus'].upper()} VAL #{rec['idx']}", 530, 24, 0.46)
            _put_text(
                img,
                f"{min(t + 1, len(v)):03d}/{len(v):03d}" + (" END" if t >= len(v) else ""),
                530, 48, 0.48,
            )
            parts.append(img)
        frame = np.concatenate(parts, axis=1)
        if t in key_frames_idx:
            strip_imgs.append(cv2.resize(frame, (720, 450), interpolation=cv2.INTER_AREA))
        proc.stdin.write(frame.tobytes())
    proc.stdin.close()
    assert proc.wait() == 0

    if strip_imgs:
        # 2x2 grid of keyframes for instant visual inspection
        while len(strip_imgs) < 4:
            strip_imgs.append(strip_imgs[-1])
        top = np.concatenate(strip_imgs[:2], axis=1)
        bot = np.concatenate(strip_imgs[2:4], axis=1)
        grid = np.concatenate([top, bot], axis=0)
        cv2.imwrite(str(strip_path), grid[:, :, ::-1])

    meta = {
        "mp4": str(mp4_path),
        "keyframes_jpg": str(strip_path),
        "corpus": rec["corpus"],
        "val_idx": rec["idx"],
        "name": rec["name"],
        "text": rec["text"],
        "gt_frames": len(rec["gt"]),
        "pred_frames": len(rec["pred"]),
        "body_dtw_jpe": rec["body_jpe"],
        "hand_dtw_jpe": rec["hand_jpe"],
        "pa_hand": rec["pa_hand"],
    }
    print(f"Rendered {mp4_path} ({n_frames}f @ {fps}fps)", flush=True)
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=Path("methods/chereme_anchor_flow/outputs/vis"))
    ap.add_argument("--codec-pt", type=Path, default=Path("outputs/chereme_anchor_flow/caget/chereme_codec_caget.pt"))
    ap.add_argument("--csl-ckpt", type=Path, default=Path("outputs/chereme_anchor_flow/stage4/csl/caf_s4_csl.pt"))
    ap.add_argument("--phoenix-ckpt", type=Path, default=Path("outputs/chereme_anchor_flow/stage4/phoenix/caf_s4_phoenix.pt"))
    ap.add_argument("--how2sign-ckpt", type=Path, default=None)
    ap.add_argument("--cfg-scale", type=float, default=1.0)
    args = ap.parse_args()

    torch.set_num_threads(8)
    seg = json.loads(Path("third_party/SOKE/deps/smpl_models/smplx_vert_segmentation.json").read_text())
    fk_cpu = SMPLXJoints(device="cpu")

    manifest = []
    specs = []
    if args.csl_ckpt is not None and str(args.csl_ckpt) and Path(args.csl_ckpt).is_file():
        specs.append(("csl", args.csl_ckpt, [14, 359, 718]))
    if args.phoenix_ckpt is not None and str(args.phoenix_ckpt) and Path(args.phoenix_ckpt).is_file():
        specs.append(("phoenix", args.phoenix_ckpt, [7, 173, 346]))
    if args.how2sign_ckpt is not None and str(args.how2sign_ckpt) and Path(args.how2sign_ckpt).is_file():
        specs.append(("how2sign", args.how2sign_ckpt, [25, 420]))
    for corpus, ckpt, idxs in specs:
        recs = generate_samples_cpu(corpus, args.codec_pt, ckpt, idxs, steps_ode=6, cfg_scale=args.cfg_scale)
        for k, rec in enumerate(recs, start=1):
            manifest.append(render_clip(fk_cpu, seg, rec, args.out_dir, k))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(f"Done! Saved {len(manifest)} 3D MP4 videos + keyframe strips to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
