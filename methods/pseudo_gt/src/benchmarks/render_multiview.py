"""Multi-view blind-review video renderer at original FPS for How2Sign pseudo-GT auditing. (CPU)

Renders synchronized 3-panel MP4 videos at original FPS (24 fps):
  - Panel 1: Front RGB + projected 3D skeleton (red=Model A or candidate, green=RTMW 2D)
  - Panel 2: Synchronized Side RGB + projected 3D skeleton (yellow=two-camera GT, red=Model A, cyan=Model B)
  - Panel 3: Top-down (X-Z depth plane) trajectory view of shoulders, elbows, wrists (GT vs Model A vs Model B)

Supports `--blind` mode which randomly assigns A/B labels per clip, writes clean anonymized videos under
`<out_dir>/blind/`, and stores the mapping separately in `<out_dir>/key.json`.
"""

import sys as _sys; from pathlib import Path as _Path; _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if p.name == 'src' and (p / '_paths.py').exists()))); import _paths  # noqa: E402,F401
import argparse
import json
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from against_two_cameras import COCO, REF, SMPLX, lay, names, reference  # noqa: E402
from clips import OUT, how2sign_signer  # noqa: E402
from two_camera import CENTRE, SIDE  # noqa: E402

VAL = OUT / "observations/how2sign/val"
BONES = [(0, 1), (0, 2), (2, 4), (1, 3), (3, 5)]


def project_side(X3d, cam_v):
    f2 = np.exp(cam_v[1])
    R = Rotation.from_rotvec(cam_v[2:5]).as_matrix() @ SIDE
    o = cam_v[5:8]
    p_s = (X3d - o) @ R.T
    return p_s[..., :2] / np.maximum(p_s[..., 2:3], 0.1) * f2 + CENTRE


def project_front(X3d, cam_v):
    f1 = np.exp(cam_v[0])
    return X3d[..., :2] / np.maximum(X3d[..., 2:3], 0.1) * f1 + CENTRE


def draw_skel(im, pts, color, thick=2):
    for a, b in BONES:
        pa, pb = tuple(np.round(pts[a]).astype(int)), tuple(np.round(pts[b]).astype(int))
        cv2.line(im, pa, pb, color, thick, cv2.LINE_AA)
    p4 = tuple(np.round(pts[4]).astype(int))
    p5 = tuple(np.round(pts[5]).astype(int))
    cv2.circle(im, p4, 6, color, -1, cv2.LINE_AA)
    cv2.rectangle(im, (p5[0] - 6, p5[1] - 6), (p5[0] + 6, p5[1] + 6), color, 2, cv2.LINE_AA)


def draw_topdown(H, W, Y_t, A_t, B_t, label_a, label_b):
    """Top-down X (horizontal) vs Z (depth toward camera = down) view relative to shoulder midpoint."""
    canvas = np.full((H, W, 3), 24, dtype=np.uint8)
    # Grid every 10 cm around shoulder mid (cx=W//2, cy=int(0.28*H), scale px/m)
    scale = H * 1.15  # 1m = ~600px
    cx, cy = W // 2, int(0.25 * H)
    for cm in range(-40, 50, 10):
        x = int(cx + cm / 100 * scale)
        if 0 <= x < W:
            cv2.line(canvas, (x, 0), (x, H), (45, 45, 45), 1)
    for cm in range(-10, 60, 10):
        y = int(cy + cm / 100 * scale)
        if 0 <= y < H:
            cv2.line(canvas, (0, y), (W, y), (45, 45, 45), 1)
            cv2.putText(canvas, f"{cm}cm", (6, y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (110, 110, 110), 1)

    def to_px(P):
        rel = P - P[:2].mean(0, keepdims=True)
        # x = across, y = -depth (so forward towards camera goes DOWN on canvas!)
        u = cx + rel[:, 0] * scale
        v = cy - rel[:, 2] * scale
        return np.stack([u, v], -1)

    if Y_t is not None:
        draw_skel(canvas, to_px(Y_t), (0, 225, 255), 2)   # yellow = two-camera GT
    if A_t is not None:
        draw_skel(canvas, to_px(A_t), (80, 90, 255), 2)   # red-orange = A
    if B_t is not None:
        draw_skel(canvas, to_px(B_t), (255, 210, 60), 2)  # cyan-blue = B

    cv2.putText(canvas, "TOP-DOWN (X vs Depth)", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1, cv2.LINE_AA)
    cv2.putText(canvas, "Yellow: 2-Cam Ref", (12, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 225, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"Red: {label_a}", (12, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (80, 90, 255), 1, cv2.LINE_AA)
    if B_t is not None:
        cv2.putText(canvas, f"Cyan: {label_b}", (12, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 210, 60), 1, cv2.LINE_AA)
    cv2.putText(canvas, "O=L_wrist []=R_wrist", (12, H - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1, cv2.LINE_AA)
    return canvas


def load_pose_7(source, cid, fk=None):
    """Load [T, 7, 3] joints in COCO=[5,6,7,8,9,10,0] / SMPLX=[16,17,18,19,20,21,55] order."""
    if source in ("nsa", "nsa_133d"):
        from place_in_image import body
        from slp.data.sign_smplx import feats133
        c = {x["name"]: x for x in names()}[cid]
        d = pickle.load(open(c["fit"], "rb"))
        if source == "nsa_133d":
            return fk(feats133(d), normalised=False)[0].numpy()[:, SMPLX].astype(float)
        return body(fk, d)[0][:, SMPLX].astype(float)
    if source.startswith("poses:"):
        from slp.data.sign_smplx import feats133
        folder = source.split(":", 1)[1]
        d = pickle.load(open(OUT / f"poses/{folder}/how2sign/val/{cid}.pkl", "rb"))
        return fk(feats133(d), normalised=False)[0].numpy()[:, SMPLX].astype(float)
    if source == "nlf_l":
        jb = np.load(VAL / "body" / f"{cid}.npz")["joints"].astype(float)
        return np.concatenate([jb[:, SMPLX[:6]], jb[:, 23:25].mean(1, keepdims=True)], 1)
    p = np.load(VAL / source / f"{cid}.npz")["points"].astype(float)
    return p[:, COCO] if p.shape[1] > 7 else p


def render_clip(cid, src_a, src_b, out_mp4, label_a, label_b, fk=None, max_frames=240):
    cmap = {c["name"]: c for c in names()}
    films = pickle.load(open(REF / "films.pkl", "rb"))
    c = cmap[cid]
    film = films[c["signer"]]
    cam_v, d_lag = film["camera"], film["delay"][1]
    f_idx, Y, ok = reference(cid)
    Xa_raw = load_pose_7(src_a, cid, fk)
    Xb_raw = load_pose_7(src_b, cid, fk) if src_b else None

    keep = f_idx[f_idx < len(Xa_raw)]
    if Xb_raw is not None:
        keep = keep[keep < len(Xb_raw)]
    at = {int(v): i for i, v in enumerate(f_idx)}
    j_ref = np.array([at[int(v)] for v in keep])
    Yk, okk = Y[j_ref], ok[j_ref]
    Xa = lay(Xa_raw[keep], Yk, okk.astype(float))
    Xb = lay(Xb_raw[keep], Yk, okk.astype(float)) if Xb_raw is not None else None

    vf = cv2.VideoCapture(str(c["video"]))
    fps = vf.get(cv2.CAP_PROP_FPS) or 24.0
    vs = cv2.VideoCapture(str(OUT / f"h2s_side/clips/{cid.replace('rgb_front', 'rgb_side')}.mp4"))

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    # Panel sizes: front crop 540x540, side crop 540x540, topdown 420x540 -> 1500x540
    H_out, W_f, W_s, W_t = 480, 480, 480, 360
    writer = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W_f + W_s + W_t, H_out))

    n_use = min(len(keep), max_frames)
    snap_at = set(np.linspace(max(0, int(0.15 * n_use)), max(0, int(0.85 * n_use)), 3).astype(int).tolist())
    snaps = []
    for k in range(n_use):
        ff = int(keep[k])
        fs = ff + d_lag
        vf.set(cv2.CAP_PROP_POS_FRAMES, ff)
        okf, imf = vf.read()
        vs.set(cv2.CAP_PROP_POS_FRAMES, fs)
        oks, ims = vs.read()
        if not (okf and oks):
            break
        draw_skel(imf, project_front(Yk[k], cam_v), (0, 225, 255), 2)
        draw_skel(imf, project_front(Xa[k], cam_v), (80, 90, 255), 2)
        if Xb is not None:
            draw_skel(imf, project_front(Xb[k], cam_v), (255, 210, 60), 2)
        draw_skel(ims, project_side(Yk[k], cam_v), (0, 225, 255), 2)
        draw_skel(ims, project_side(Xa[k], cam_v), (80, 90, 255), 2)
        if Xb is not None:
            draw_skel(ims, project_side(Xb[k], cam_v), (255, 210, 60), 2)

        # Crop center square around person
        cf = cv2.resize(imf[:, 280:1000], (W_f, H_out), interpolation=cv2.INTER_AREA)
        cs = cv2.resize(ims[:, 240:960], (W_s, H_out), interpolation=cv2.INTER_AREA)
        td = draw_topdown(H_out, W_t, Yk[k], Xa[k], Xb[k] if Xb is not None else None, label_a, label_b)
        cv2.putText(cf, f"FRONT f={ff} (s{how2sign_signer(cid)})", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(cs, f"SIDE lag={d_lag:+d}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        frame_out = np.hstack([cf, cs, td])
        writer.write(frame_out)
        if k in snap_at:
            snaps.append(frame_out)
    writer.release(); vf.release(); vs.release()
    if snaps:
        sheet = cv2.resize(np.vstack(snaps), None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(out_mp4.with_suffix(".jpg")), sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 85])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("src_a")
    p.add_argument("src_b")
    p.add_argument("--out", required=True)
    p.add_argument("--clips", nargs="+", required=True)
    p.add_argument("--blind", action="store_true")
    p.add_argument("--seed", type=int, default=20261228)
    args = p.parse_args()

    fk = None
    if any(s in ("nsa", "nsa_133d") or s.startswith("poses:") for s in (args.src_a, args.src_b)):
        import torch
        from slp.evaluation.smplx_fk import SMPLXJoints
        torch.set_num_threads(4)
        fk = SMPLXJoints("cpu", load_stats=False)

    out_dir = Path(args.out)
    rng = np.random.default_rng(args.seed)
    key = {}
    for idx, cid in enumerate(args.clips):
        swap = bool(rng.integers(0, 2)) if args.blind else False
        a_src, b_src = (args.src_b, args.src_a) if swap else (args.src_a, args.src_b)
        la, lb = ("Model A", "Model B") if args.blind else (a_src, b_src)
        sub = out_dir / ("blind" if args.blind else "labeled")
        mp4 = sub / f"pair_{idx:02d}_{cid[:16]}.mp4"
        render_clip(cid, a_src, b_src, mp4, la, lb, fk=fk)
        key[mp4.name] = dict(clip=cid, signer=how2sign_signer(cid), model_a=a_src, model_b=b_src, swapped=swap)
        print(f"Rendered {mp4}", flush=True)
    if args.blind:
        (out_dir / "key.json").write_text(json.dumps(key, indent=2))
        print(f"Saved blind key to {out_dir / 'key.json'}")


if __name__ == "__main__":
    main()
