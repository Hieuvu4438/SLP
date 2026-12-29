"""Blind 24 fps 6-Panel Holistic Multi-View + Zoomed Hand & Face Closeup Renderer (CPU).

Produces side-by-side blind comparison MP4s (original 24 fps speed) and 4-frame keyframe contact sheets comparing
two SMPL-X 133D pose sources (e.g., `ours_v3` vs `NSA_133D`, or `HAC-RelFlow` vs `Flat-Plain`) with randomized A/B
assignment saved strictly to `key.json`:
  Top row   : [1] Front RGB + face/hand crop box | [2] Side RGB (2nd camera GT) | [3] Top-Down X-Z Depth (GT vs A vs B)
  Bottom row: [4] 75-deg Side 3D Upper Body (A vs B) | [5] Zoomed 3D Hands (L+R) | [6] Zoomed Face/Mouthing 51-lmk (RGB vs A vs B)

Usage:
  CUDA_VISIBLE_DEVICES="" python render_holistic_blind.py --name-a ours_v3 --name-b nsa --out-dir blind_v3_vs_nsa [--n-clips 6]
"""

import sys as _sys; from pathlib import Path as _Path; _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if p.name == 'src' and (p / '_paths.py').exists()))); import _paths  # noqa: E402,F401
import argparse
import json
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from against_two_cameras import REF, SMPLX, lay, names, reference  # noqa: E402
from clips import OUT, frames  # noqa: E402
from fit_face import FastSMPLXFace  # noqa: E402
from slp.data.sign_smplx import feats133  # noqa: E402
from slp.evaluation.smplx_fk import SMPLXJoints, soke_stats  # noqa: E402

HAND_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
]
FACE_POLY = [
    (list(range(0, 5)), False),    # R brow
    (list(range(5, 10)), False),   # L brow
    (list(range(10, 14)), False),  # nose bridge
    (list(range(14, 19)), False),  # under nose
    (list(range(19, 25)), True),   # R eye
    (list(range(25, 31)), True),   # L eye
    (list(range(31, 43)), True),   # outer lip
    (list(range(43, 51)), True),   # inner lip
]
BODY_EDGES = [(0, 1), (0, 2), (2, 4), (1, 3), (3, 5), (0, 6), (1, 6)]  # Lsh, Rsh, Lel, Rel, Lwr, Rwr, Nose

COL_A = (235, 200, 30)   # Cyan (BGR)
COL_B = (60, 70, 240)    # Red  (BGR)
COL_GT = (70, 220, 80)   # Green (BGR)


def load_pose_seq(fk, fm, kind, c):
    if kind.startswith("hac:"):
        rname = kind.split(":", 1)[1]
        z = np.load(OUT / "hac_relflow" / rname / "val_preds.npz")
        xn = z[c["name"]].astype(np.float32)
        mean, std = soke_stats()
        xr = xn * std + mean  # [T, 133] raw SOKE features
        J, Lh, Rh = (x.numpy().astype(np.float32) for x in fk(xr, normalised=False))
        X7 = J[:, SMPLX]
        H = np.stack([Lh - Lh[:, :1], Rh - Rh[:, :1]], 1)
        T = len(xr)
        bp = xr[:, :30].reshape(T, 10, 3)
        head_rv = bp[:, 0] + bp[:, 3]  # neck(0) + head(3) in 10-joint upper-body slice
        jaw = xr[:, 120:123]
        expr = xr[:, 123:133]
        with torch.no_grad():
            L51 = fm(torch.from_numpy(head_rv), torch.from_numpy(jaw), torch.from_numpy(expr)).numpy()
        return dict(X7=X7, H=H, L51=L51, occ=np.zeros((T, 2), np.float32))
    if kind == "nsa":
        d = pickle.load(open(c["fit"], "rb"))
    else:
        p = OUT / "poses" / kind / "how2sign/val" / f"{c['name']}.pkl"
        d = pickle.load(open(p, "rb"))
    f133 = feats133(d)
    J, Lh, Rh = (x.numpy().astype(np.float32) for x in fk(f133, normalised=False))
    X7 = J[:, SMPLX]  # [T, 7, 3] body axes (+Y up, +Z fwd)
    H = np.stack([Lh - Lh[:, :1], Rh - Rh[:, :1]], 1)  # [T, 2, 21, 3] body axes
    T = len(f133)
    bp = np.asarray(d["smplx_body_pose"], np.float32).reshape(T, 21, 3)
    head_rv = bp[:, 11] + bp[:, 14]
    jaw = np.asarray(d["smplx_jaw_pose"], np.float32)
    expr = np.asarray(d["smplx_expr"], np.float32)
    with torch.no_grad():
        L51 = fm(torch.from_numpy(head_rv), torch.from_numpy(jaw), torch.from_numpy(expr)).numpy()  # [T, 51, 3]
    return dict(X7=X7, H=H, L51=L51, occ=d.get("face_occ", np.zeros((T, 2), np.float32)))


def draw_skeleton_2d(canvas, pts_xy, edges, color, thick=2, r=4):
    for a, b in edges:
        pa, pb = tuple(np.round(pts_xy[a]).astype(int)), tuple(np.round(pts_xy[b]).astype(int))
        cv2.line(canvas, pa, pb, color, thick, cv2.LINE_AA)
    for p in pts_xy:
        cv2.circle(canvas, tuple(np.round(p).astype(int)), r, color, -1, cv2.LINE_AA)


def draw_face_panel(panel, L51, x_off, y_off, scale, color, title):
    pts = np.stack([x_off + L51[:, 0] * scale, y_off - L51[:, 1] * scale], -1)
    for idxs, closed in FACE_POLY:
        poly = np.round(pts[idxs]).astype(np.int32)
        thick = 2 if idxs[0] >= 31 else 1
        cv2.polylines(panel, [poly], closed, color, thick, cv2.LINE_AA)
    cv2.putText(panel, title, (int(x_off - 55), 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 1, cv2.LINE_AA)


def render_clip(fk, fm, c, seq_a, seq_b, out_mp4, out_sheet, tag_a="A", tag_b="B"):
    f_front = frames(c["video"], step=1)
    side_v = OUT / "h2s_side/clips" / f"{c['name'].replace('rgb_front', 'rgb_side')}.mp4"
    f_side = frames(side_v, step=1) if side_v.exists() else []
    kp = np.load(OUT / "observations/how2sign/val/points" / f"{c['name']}.npz")
    f_ref, Y_ref, ok_ref = reference(c["name"])
    ref_map = {int(v): i for i, v in enumerate(f_ref)}

    T = min(len(f_front), len(seq_a["X7"]), len(seq_b["X7"]), len(kp["points"]))
    # Align X7 of A and B onto two-camera reference frame (body axes: +X right, +Y up, +Z forward toward camera)
    # Note Y_ref is in camera axes (+X right, +Y down, +Z away) -> convert to body axes (* [1, -1, -1])
    CAM = np.array([1.0, -1.0, -1.0], np.float32)
    valid_t = [t for t in range(T) if t in ref_map]
    if len(valid_t) >= 20:
        jr = np.array([ref_map[t] for t in valid_t])
        Yb = Y_ref[jr] * CAM
        ok = ok_ref[jr].astype(float)
        # Apply single clip-level alignment from valid_t to all T frames
        Xa_al = lay(seq_a["X7"][valid_t].astype(float), Yb.astype(float), ok)
        Xb_al = lay(seq_b["X7"][valid_t].astype(float), Yb.astype(float), ok)
        # Re-center around shoulders midpoint
        sh_g = np.median(Yb[:, :2].mean(1), 0)
        Xa = np.zeros((T, 7, 3), np.float32)
        Xb = np.zeros((T, 7, 3), np.float32)
        Yg = np.full((T, 7, 3), np.nan, np.float32)
        for idx_k, t in enumerate(valid_t):
            Xa[t] = Xa_al[idx_k] - sh_g
            Xb[t] = Xb_al[idx_k] - sh_g
            Yg[t] = Yb[idx_k] - sh_g
        # Fill non-valid frames with nearest valid
        for arr in (Xa, Xb):
            for t in range(T):
                if t not in ref_map:
                    nearest = min(valid_t, key=lambda v: abs(v - t))
                    arr[t] = arr[nearest]
    else:
        Xa = seq_a["X7"][:T] - seq_a["X7"][:T, :2].mean(1, keepdims=True)
        Xb = seq_b["X7"][:T] - seq_b["X7"][:T, :2].mean(1, keepdims=True)
        Yg = np.full((T, 7, 3), np.nan, np.float32)

    PW, PH = 420, 320
    W, H = PW * 3, PH * 2
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(str(out_mp4), fourcc, 24.0, (W, H))

    # Pick 4 informative keyframes for contact sheet (early, mouth/occ peak, contact peak, late)
    occ_score = np.maximum(seq_a["occ"][:T, 1], seq_b["occ"][:T, 1])
    kframes = sorted({max(4, T // 6), int(np.argmax(occ_score)) if occ_score.max() > 0.1 else T // 3, (2 * T) // 3, min(T - 5, (5 * T) // 6)})
    sheet_imgs = {}

    for t in range(T):
        canvas = np.full((H, W, 3), 18, np.uint8)

        # Panel 1 (Top-Left): Front RGB
        im_f = cv2.resize(f_front[t], (PW, PH))
        cv2.putText(im_f, f"Front RGB | f={t:03d}/{T}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2, cv2.LINE_AA)
        if occ_score[t] > 0.25:
            cv2.putText(im_f, f"HAND-OVER-MOUTH ({100*occ_score[t]:.0f}%)", (10, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (40, 210, 255), 2, cv2.LINE_AA)
        canvas[0:PH, 0:PW] = im_f

        # Panel 2 (Top-Mid): Side RGB (independent 2nd camera)
        if len(f_side) > 0:
            si = min(int(round(t * len(f_side) / max(T, 1))), len(f_side) - 1)
            im_s = cv2.resize(f_side[si], (PW, PH))
            cv2.putText(im_s, "Side RGB (2nd Camera GT)", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2, cv2.LINE_AA)
            canvas[0:PH, PW : 2 * PW] = im_s

        # Panel 3 (Top-Right): Top-Down X-Z Depth View
        p3 = np.full((PH, PW, 3), 24, np.uint8)
        cx, cy, sc = PW // 2, int(PH * 0.72), 420.0
        cv2.line(p3, (20, cy), (PW - 20, cy), (55, 55, 55), 1)
        cv2.line(p3, (cx, 20), (cx, PH - 20), (55, 55, 55), 1)
        cv2.putText(p3, "Top-Down X-Z (Forward=UP) | GT=Grn A=Cyn B=Red", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (220, 220, 220), 1, cv2.LINE_AA)
        to_xz = lambda P: np.stack([cx + P[:, 0] * sc, cy - P[:, 2] * sc], -1)
        if np.isfinite(Yg[t]).all():
            draw_skeleton_2d(p3, to_xz(Yg[t]), BODY_EDGES, COL_GT, 2, 4)
        draw_skeleton_2d(p3, to_xz(Xa[t]), BODY_EDGES, COL_A, 2, 4)
        draw_skeleton_2d(p3, to_xz(Xb[t]), BODY_EDGES, COL_B, 2, 4)
        canvas[0:PH, 2 * PW : 3 * PW] = p3

        # Panel 4 (Bottom-Left): 75-deg Side 3D Upper Body (Z vs Y)
        p4 = np.full((PH, PW, 3), 24, np.uint8)
        cv2.putText(p4, "Side 3D Profile (Depth Z vs Height Y)", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (220, 220, 220), 1, cv2.LINE_AA)
        # Rotate 75 deg around Y so +Z points right
        ca, sa = np.cos(np.radians(75)), np.sin(np.radians(75))
        proj_s = lambda P: np.stack([PW * 0.35 + (P[:, 2] * sa + P[:, 0] * ca) * 340.0, PH * 0.50 - P[:, 1] * 340.0], -1)
        if np.isfinite(Yg[t]).all():
            draw_skeleton_2d(p4, proj_s(Yg[t]), BODY_EDGES, COL_GT, 2, 4)
        draw_skeleton_2d(p4, proj_s(Xa[t]), BODY_EDGES, COL_A, 2, 4)
        draw_skeleton_2d(p4, proj_s(Xb[t]), BODY_EDGES, COL_B, 2, 4)
        canvas[PH : 2 * PH, 0:PW] = p4

        # Panel 5 (Bottom-Mid): Zoomed 3D Hands (Left & Right, Front + Side tilt)
        p5 = np.full((PH, PW, 3), 24, np.uint8)
        cv2.putText(p5, "Zoomed 3D Hands (Top: A=Cyan | Bot: B=Red)", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (220, 220, 220), 1, cv2.LINE_AA)
        for row_i, (Hseq, col) in enumerate(((seq_a["H"][t], COL_A), (seq_b["H"][t], COL_B))):
            yc = 105 + row_i * 145
            for s_i, xc in enumerate((110, 310)):
                # Slightly angled 20 deg view to show palm depth
                h3 = Hseq[s_i]
                hx = xc + (h3[:, 0] * 0.94 + h3[:, 2] * 0.34) * 620.0
                hy = yc - h3[:, 1] * 620.0
                draw_skeleton_2d(p5, np.stack([hx, hy], -1), HAND_EDGES, col, 2, 2)
        canvas[PH : 2 * PH, PW : 2 * PW] = p5

        # Panel 6 (Bottom-Right): Zoomed RGB Face Crop + 3D 51-Landmark Face/Mouthing (A vs B)
        p6 = np.full((PH, PW, 3), 24, np.uint8)
        # Crop RGB face around RTMW face landmarks 23..90
        fp = kp["points"][t, 23:91]
        fx0, fy0 = fp.min(0)
        fx1, fy1 = fp.max(0)
        fw = max(fx1 - fx0, fy1 - fy0, 40.0) * 1.45
        fcx, fcy = 0.5 * (fx0 + fx1), 0.5 * (fy0 + fy1)
        ih, iw = f_front[t].shape[:2]
        x0, x1 = max(0, int(fcx - fw / 2)), min(iw, int(fcx + fw / 2))
        y0, y1 = max(0, int(fcy - fw / 2)), min(ih, int(fcy + fw / 2))
        if x1 > x0 + 8 and y1 > y0 + 8:
            fcrop = cv2.resize(f_front[t][y0:y1, x0:x1], (130, 155))
            p6[75:230, 8:138] = fcrop
            cv2.putText(p6, "RGB Face", (32, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (230, 230, 230), 1, cv2.LINE_AA)
        draw_face_panel(p6, seq_a["L51"][t], 210, 160, 950.0, COL_A, f"Face {tag_a} (Cyan)")
        draw_face_panel(p6, seq_b["L51"][t], 345, 160, 950.0, COL_B, f"Face {tag_b} (Red)")
        canvas[PH : 2 * PH, 2 * PW : 3 * PW] = p6

        vw.write(canvas)
        if t in kframes:
            sheet_imgs[t] = canvas.copy()

    vw.release()
    if sheet_imgs:
        rows_im = [cv2.resize(sheet_imgs[k], (1260, 640)) for k in sorted(sheet_imgs)]
        # 2x2 grid contact sheet
        while len(rows_im) < 4:
            rows_im.append(rows_im[-1])
        top = np.concatenate([cv2.resize(rows_im[0], (640, 325)), cv2.resize(rows_im[1], (640, 325))], 1)
        bot = np.concatenate([cv2.resize(rows_im[2], (640, 325)), cv2.resize(rows_im[3], (640, 325))], 1)
        cv2.imwrite(str(out_sheet), np.concatenate([top, bot], 0), [int(cv2.IMWRITE_JPEG_QUALITY), 92])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name-a", default="ours_v3")
    p.add_argument("--name-b", default="nsa")
    p.add_argument("--out-dir", default="blind_v3_vs_nsa")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-clips", type=int, default=6)
    args = p.parse_args()

    torch.set_num_threads(8)
    fk = SMPLXJoints("cpu", load_stats=False)
    fm = FastSMPLXFace(device="cpu")

    # Use exact same stratified unseen-signer clips (2 failures, 2 high-occlusion/contact, 2 large-gain) from manifest!
    mpath = OUT / "reviews/blind_review_manifest.json"
    if mpath.exists():
        manifest = json.loads(mpath.read_text())
        want = [r["clip"] for r in manifest]
    else:
        want = [c["name"] for c in names()[:6]]
    want = want[: args.n_clips]
    cmap = {c["name"]: c for c in names()}

    out_root = OUT / "reviews" / args.out_dir
    (out_root / "blind").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    key_map = {}

    for idx, cid in enumerate(want, 1):
        c = cmap[cid]
        sa = load_pose_seq(fk, fm, args.name_a, c)
        sb = load_pose_seq(fk, fm, args.name_b, c)
        swap = bool(rng.integers(0, 2))
        if swap:
            cyan_s, red_s = sb, sa
            key_map[f"clip_{idx:02d}_{cid}"] = dict(cyan=args.name_b, red=args.name_a)
        else:
            cyan_s, red_s = sa, sb
            key_map[f"clip_{idx:02d}_{cid}"] = dict(cyan=args.name_a, red=args.name_b)
        mp4 = out_root / "blind" / f"clip_{idx:02d}_{cid}.mp4"
        jpg = out_root / "blind" / f"clip_{idx:02d}_{cid}_sheet.jpg"
        render_clip(fk, fm, c, cyan_s, red_s, mp4, jpg)
        print(f"  Rendered blind holistic clip {idx}/{len(want)}: {mp4.name}", flush=True)

    (out_root / "key.json").write_text(json.dumps(key_map, indent=2))
    print(f"Done! Blind renders in {out_root / 'blind'} (secret key in {out_root / 'key.json'})")


if __name__ == "__main__":
    main()
