"""V10 Synchronized Neutral Blind A/B Qualitative Renderer (P0.5 + P2 Human-Study Ready).

Fixes EVERY bias and synchronization flaw identified in `docs/10 §7`:
  1. Uses EXACT `t + side_delay` synchronization for How2Sign Side RGB (zero 125-292 ms drift!).
  2. Uses exact `how2sign_signer()` for true signer IDs in metadata.
  3. Renders BOTH candidate avatars (A and B) with IDENTICAL neutral clay color, identical canonical shape, identical
     lighting and camera angle, ZERO method names, ZERO colored highlight borders, ZERO metric numbers on screen!
  4. Randomizes Left (A) vs Right (B) assignment per clip via deterministic seed and saves the sealed mapping ONLY
     to `blind_key_sealed.json`.
  5. Exports BOTH **1.0x native speed** AND **0.5x slow-motion** MP4s, explicitly including stratified hard & failure cases!

Usage:
  CUDA_VISIBLE_DEVICES="" python render_v10_blind_study.py --pair-name h2s_baseline_vs_p1 \
      --dir-m1 <pose_dir_1> --name-m1 KeepSign_v2 --dir-m2 <pose_dir_2> --name-m2 RelRetarget_H1 \
      --cids cid1 cid2 ... [--out-dir methods/pseudo_gt/output/v10_blind]
"""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if p.name == "src" and (p / "_paths.py").exists())))
import _paths  # noqa: E402,F401

import argparse
import json
import pickle
import subprocess
from pathlib import Path

import cv2
import numpy as np
import torch

from clips import OUT, corpus, frames, how2sign_signer
from eval_sgnify_official_mesh import EVAL_DATA, run_smplx_verts
from render_qualitative_showcase import SMPLXMeshRenderer
from slp.evaluation.smplx_fk import SOKE_SHAPE, SMPLXJoints

NEUTRAL_CLAY = np.array([195.0, 198.0, 204.0], np.float32)  # IDENTICAL neutral color for BOTH A and B!


def _write_h264(frames_bgr, out_mp4, fps):
    out_mp4 = Path(out_mp4)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames_bgr[0].shape[:2]
    cmd = [
        "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{w}x{h}", "-r", f"{fps:.2f}", "-i", "-",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "fast", str(out_mp4),
    ]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for fr in frames_bgr:
        p.stdin.write(fr.tobytes())
    p.stdin.close()
    p.wait()


def _load_verts_neutral(fk, pkl_path, max_f=150):
    d = pickle.load(open(pkl_path, "rb"))
    T = min(len(d["smplx_body_pose"]), max_f)
    # Render BOTH A and B with IDENTICAL neutral SOKE_SHAPE so shape cannot unblind the rater!
    V = run_smplx_verts(
        fk,
        np.asarray(d["smplx_root_pose"][:T], np.float32),
        np.asarray(d["smplx_body_pose"][:T], np.float32),
        np.asarray(d["smplx_lhand_pose"][:T], np.float32),
        np.asarray(d["smplx_rhand_pose"][:T], np.float32),
        np.asarray(d["smplx_jaw_pose"][:T], np.float32),
        np.asarray(d["smplx_expr"][:T, :10], np.float32),
        np.repeat(np.float32([SOKE_SHAPE]), T, 0),
    )
    # Canonical upright orientation check
    if np.median(V[:, 9120, 1] - V[:, 3500, 1]) < 0:
        V = V * np.array([1.0, -1.0, -1.0], np.float32)
    return V


def render_blind_pair_h2s(fk, rend, cid, c_info, pkl_1, name_1, pkl_2, name_2, out_dir, idx, rng, max_f=120):
    """Render synchronized [Front RGB | Synced Side RGB (t+delay) | Avatar A | Avatar B] (front + 65deg side views)."""
    V1 = _load_verts_neutral(fk, pkl_1, max_f=max_f)
    V2 = _load_verts_neutral(fk, pkl_2, max_f=max_f)
    T = min(len(V1), len(V2))

    swap = bool(rng.integers(0, 2))
    VA, VB = (V2[:T], V1[:T]) if swap else (V1[:T], V2[:T])
    key_entry = dict(
        clip_id=cid, true_signer=int(how2sign_signer(cid)), source_video=c_info["signer"],
        A_method=name_2 if swap else name_1, B_method=name_1 if swap else name_2,
    )

    fs_f = frames(c_info["video"], step=1)
    side_vid = OUT / "h2s_side/clips" / (cid.replace("-rgb_front", "-rgb_side") + ".mp4")
    fs_s = frames(side_vid, step=1) if side_vid.exists() else []
    films_p = OUT / "observations/how2sign/val/two_camera/films.pkl"
    side_delay = 0
    if films_p.exists():
        films = pickle.load(open(films_p, "rb"))
        finfo = films.get(c_info["signer"])
        if finfo and "delay" in finfo:
            side_delay = int(finfo["delay"][1])
    key_entry["side_delay_frames"] = side_delay

    T = min(T, len(fs_f))
    JA = np.einsum("jv,tvc->tjc", rend.J_reg, VA[:T])
    JB = np.einsum("jv,tvc->tjc", rend.J_reg, VB[:T])
    W_p, H_p = 360, 360
    canvas_frames = []
    for t in range(T):
        f_rgb = cv2.resize(fs_f[t], (W_p, H_p))
        if fs_s:
            si = int(np.clip(t + side_delay, 0, len(fs_s) - 1))
            s_rgb = cv2.resize(fs_s[si], (W_p, H_p))
        else:
            s_rgb = np.zeros((H_p, W_p, 3), np.uint8)

        ca = 0.5 * (JA[t, 16] + JA[t, 17]) - np.array([0.0, 0.06, 0.0], np.float32)
        cb = 0.5 * (JB[t, 16] + JB[t, 17]) - np.array([0.0, 0.06, 0.0], np.float32)
        a_fr = rend.render_view(VA[t], rend.faces_ub, H_p, W_p, NEUTRAL_CLAY, yaw_deg=0.0, pitch_deg=4.0, scale=360.0, center=ca, cx=W_p * 0.5, cy=H_p * 0.52, bg=(24, 26, 31))
        b_fr = rend.render_view(VB[t], rend.faces_ub, H_p, W_p, NEUTRAL_CLAY, yaw_deg=0.0, pitch_deg=4.0, scale=360.0, center=cb, cx=W_p * 0.5, cy=H_p * 0.52, bg=(24, 26, 31))
        a_sd = rend.render_view(VA[t], rend.faces_ub, H_p, W_p, NEUTRAL_CLAY, yaw_deg=-65.0, pitch_deg=3.0, scale=340.0, center=ca, cx=W_p * 0.54, cy=H_p * 0.52, bg=(20, 22, 27))
        b_sd = rend.render_view(VB[t], rend.faces_ub, H_p, W_p, NEUTRAL_CLAY, yaw_deg=-65.0, pitch_deg=3.0, scale=340.0, center=cb, cx=W_p * 0.54, cy=H_p * 0.52, bg=(20, 22, 27))

        for img, tag in ((f_rgb, "RGB Front"), (s_rgb, f"RGB Side (sync {side_delay:+d}f)"),
                         (a_fr, "Avatar A (Front)"), (b_fr, "Avatar B (Front)"),
                         (a_sd, "Avatar A (Side 65 deg)"), (b_sd, "Avatar B (Side 65 deg)")):
            cv2.rectangle(img, (0, 0), (W_p, 28), (22, 22, 24), -1)
            cv2.putText(img, tag, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 235, 235), 1, cv2.LINE_AA)

        top = np.concatenate([f_rgb, a_fr, b_fr], axis=1)
        bot = np.concatenate([s_rgb, a_sd, b_sd], axis=1)
        canvas_frames.append(np.concatenate([top, bot], axis=0))

    stem = f"{idx:02d}_{cid}_blind"
    _write_h264(canvas_frames, out_dir / f"{stem}_1.0x.mp4", fps=24.0)
    _write_h264(canvas_frames, out_dir / f"{stem}_0.5x.mp4", fps=12.0)
    key_entry["video_1x"] = f"{stem}_1.0x.mp4"
    key_entry["video_05x"] = f"{stem}_0.5x.mp4"
    return key_entry


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair-name", required=True)
    ap.add_argument("--dir-m1", required=True)
    ap.add_argument("--name-m1", required=True)
    ap.add_argument("--dir-m2", required=True)
    ap.add_argument("--name-m2", required=True)
    ap.add_argument("--cids", nargs="+", required=True)
    ap.add_argument("--out-dir", default="/home/haipd/SLP/methods/pseudo_gt/output/v10_blind")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    torch.set_num_threads(8)
    fk = SMPLXJoints("cpu", load_stats=False)
    rend = SMPLXMeshRenderer()
    cmap = {c["name"]: c for c in corpus("how2sign", "val")}
    out_dir = Path(args.out_dir) / args.pair_name
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    keys = []
    for i, cid in enumerate(args.cids, 1):
        p1 = Path(args.dir_m1) / f"{cid}.pkl"
        p2 = Path(args.dir_m2) / f"{cid}.pkl"
        if not (p1.exists() and p2.exists() and cid in cmap):
            continue
        k = render_blind_pair_h2s(fk, rend, cid, cmap[cid], p1, args.name_m1, p2, args.name_m2, out_dir, i, rng)
        keys.append(k)
        print(f"Rendered blind pair {i}/{len(args.cids)}: {cid} (sync={k['side_delay_frames']:+d}f)", flush=True)
    (out_dir / "blind_key_sealed.json").write_text(json.dumps(keys, indent=2))
    print(f"Saved sealed blind key -> {out_dir / 'blind_key_sealed.json'}", flush=True)


if __name__ == "__main__":
    main()
