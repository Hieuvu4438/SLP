"""High-Craft 0.5x Slow-Motion Qualitative 3D SMPL-X Showcase Renderer (CPU + Numba Z-Buffer + FFmpeg H.264).

Renders side-by-side multi-paper qualitative comparison videos (0.5x slow-motion H.264 MP4 + 4-frame keyframe contact
sheets) with studio-shaded full upper-body + hands + expressive face SMPL-X 3D meshes (Front + 75-deg Side + Zoomed
Face) directly into `/home/haipd/SLP/methods/pseudo_gt/output/`:

  1. `01_how2sign_2cam_0.5x/` (8 unseen-signer clips, 12 fps = 0.5x of 24 fps):
     Front RGB + Side 2-Cam RGB (GT) | NSA/SOKE | SMPLer-X | BLANC | Top-Down X-Z vs 2-Cam GT | M3T/LaCRoS | KEEPSIGN | SignGeoFit (Ours v4)
  2. `02_sgnify_vicon_gt_0.5x/` (6 DGS clips with REAL 54-Cam Vicon GT mesh, 15 fps = 0.5x of 30 fps):
     Front RGB | 54-Cam Vicon GT | SMPLer-X | BLANC | Live V2V Error Bars | M3T/LaCRoS | KEEPSIGN | SignGeoFit (Ours v4 world)
  3. `03_csl_daily_zeroshot_0.5x/` (6 CSL-Daily Chinese clips = 3 cross-signer pairs, 15 fps = 0.5x of 30 fps):
     Front RGB | SOKE (official) | SignSparK (official) | Top-Down X-Z Depth | M3T/LaCRoS (exact win) | SignGeoFit (Ours v4 zero-shot)

Usage:
  CUDA_VISIBLE_DEVICES="" python render_qualitative_showcase.py [--only h2s|sgnify|csl|pilot]
"""

import sys as _sys; from pathlib import Path as _Path; _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if p.name == 'src' and (p / '_paths.py').exists()))); import _paths  # noqa: E402,F401
import argparse
import os
import pickle
import re
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numba as nb
import numpy as np
import torch
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parents[3] / "src")]
from against_two_cameras import SMPLX, lay, names as h2s_names, reference  # noqa: E402
from build import place  # noqa: E402
from clips import OUT, corpus, frames, how2sign_signer  # noqa: E402
from eval_sgnify_official_mesh import SGNIFY_BASE, SGNIFY_OBS, load_eval_meta, load_obj_verts  # noqa: E402
from fit_face import SMPLX_NPZ  # noqa: E402
from place_in_image import body as joints_of  # noqa: E402
from signspark import Clips as SSClips, released as ss_released  # noqa: E402
from slp.evaluation.smplx_fk import SOKE_SHAPE, SMPLXJoints  # noqa: E402
from third_party_sgnify import make_third_party_loader  # noqa: E402

SHOWCASE_ROOT = Path("/home/haipd/SLP/methods/pseudo_gt/output")
CAM_FLIP = np.diag([1.0, -1.0, -1.0]).astype(np.float32)

# Subtle, high-craft studio clay colors in BGR (so methods are distinguishable without harsh neon!)
STYLE = {
    "Vicon 54-Cam GT":         dict(bgr=(158, 212, 232), hdr=(55, 165, 215), tag="GROUND TRUTH"),
    "SignGeoFit v5 (Ours)":    dict(bgr=(224, 214, 138), hdr=(175, 200, 48), tag="OURS"),
    "DexAvatar (official)":    dict(bgr=(212, 186, 166), hdr=(130, 108, 95), tag="OFFICIAL"),
    "NSA / SOKE (official)":   dict(bgr=(158, 182, 216), hdr=(100, 125, 165), tag="OFFICIAL"),
    "SOKE (official)":         dict(bgr=(158, 182, 216), hdr=(100, 125, 165), tag="OFFICIAL"),
    "SignSparK (official)":    dict(bgr=(198, 188, 152), hdr=(135, 120, 90),  tag="OFFICIAL"),
    "SMPLer-X (repro)":        dict(bgr=(212, 186, 166), hdr=(130, 108, 95),  tag="REPRO"),
    "BLANC (repro)":           dict(bgr=(216, 180, 198), hdr=(138, 98, 125),  tag="REPRO"),
    "M3T / LaCRoS (repro)":    dict(bgr=(168, 174, 224), hdr=(102, 105, 175), tag="REPRO"),
    "KEEPSIGN (repro)":        dict(bgr=(158, 200, 220), hdr=(95, 140, 165),  tag="REPRO"),
}

H2S_CLIPS = [
    ("01_signer1_bimanual_depth",     "-f1_kdl050s_13-1-rgb_front",  "Signer 1 | Bimanual depth & mouthing"),
    ("02_signer1_mouth_occ_m3t_pump", "-f1_kdl050s_21-1-rgb_front",  "Signer 1 | Hand-over-mouth & M3T Z-pumping"),
    ("03_signer1_long_occ_89pct",     "-f1_kdl050s_31-1-rgb_front",  "Signer 1 | 89% hand-over-mouth & open mouth"),
    ("04_signer1_flatpalm_blanc_err", "-f1_kdl050s_8-1-rgb_front",   "Signer 1 | Flat palms & BLANC frame-31 collapse"),
    ("05_signer2_puffed_cheek_nmf",   "0zvsqf23tmw_18-2-rgb_front",  "Signer 2 | Puffed-cheek & nose-wrinkle ASL NMF"),
    ("06_signer2_face_contact",       "0pKzG0RRUz4_0-2-rgb_front",   "Signer 2 | Hand-to-face contact & bimanual"),
    ("07_signer1_hard_bimanual",      "0pKzG0RRUz4_5-1-rgb_front",   "Signer 1 | Hard bimanual contact (honest case)"),
    ("08_signer2_fast_signing",       "1-xK5UtDSmE_16-2-rgb_front",  "Signer 2 | Fast dynamic bimanual motion"),
]

SGNIFY_CLIPS = [
    ("01_Ablehnen_twohand_mouth",     "Ablehnen",    "DGS 'Ablehnen' | Two-handed + strong mouthing"),
    ("02_Auto_bimanual_palms",        "Auto",        "DGS 'Auto' | Bimanual palm orientation (R_ray)"),
    ("03_Arzt_wrist_contact",         "Arzt",        "DGS 'Arzt' | Hand-wrist contact + mouthing"),
    ("04_Sonne_high_arm_mouth",       "Sonne",       "DGS 'Sonne' | High elevation + peak mouthing"),
    ("05_Operieren_precision_hands",  "Operieren",   "DGS 'Operieren' | Fine finger articulation"),
    ("06_Akzeptieren_chest_contact",  "Akzeptieren", "DGS 'Akzeptieren' | Chest-region bimanual"),
]

CSL_CLIPS = [
    ("01_pairA_signer0", "S002439_P0000_T00", "CSL Pair A | Signer P0000 (Zero-shot ASL->CSL)"),
    ("02_pairA_signer7", "S002439_P0007_T00", "CSL Pair A | Signer P0007 (Same sentence!)"),
    ("03_pairB_signer1", "S003545_P0001_T00", "CSL Pair B | Signer P0001 (Zero-shot ASL->CSL)"),
    ("04_pairB_signer0", "S003545_P0000_T00", "CSL Pair B | Signer P0000 (Same sentence!)"),
    ("05_pairC_signer3", "S004350_P0003_T00", "CSL Pair C | Signer P0003 (Zero-shot ASL->CSL)"),
    ("06_pairC_signer0", "S004350_P0000_T00", "CSL Pair C | Signer P0000 (Same sentence!)"),
]

BODY_EDGES = [(0, 1), (0, 2), (2, 4), (1, 3), (3, 5), (0, 6), (1, 6)]


@nb.njit(cache=True)
def _rasterize_gouraud_zbuf(pts2, z_vert, faces, v_col, H, W, bg_b, bg_g, bg_r):
    img = np.empty((H, W, 3), np.uint8)
    img[:, :, 0] = bg_b
    img[:, :, 1] = bg_g
    img[:, :, 2] = bg_r
    zbuf = np.full((H, W), -1e9, np.float32)
    nf = faces.shape[0]
    for fi in range(nf):
        i0, i1, i2 = faces[fi, 0], faces[fi, 1], faces[fi, 2]
        x0, y0 = pts2[i0, 0], pts2[i0, 1]
        x1, y1 = pts2[i1, 0], pts2[i1, 1]
        x2, y2 = pts2[i2, 0], pts2[i2, 1]
        area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
        if area >= -1e-4:
            continue
        inv_a = 1.0 / area
        xmin = max(0, int(min(x0, min(x1, x2))))
        xmax = min(W - 1, int(max(x0, max(x1, x2))) + 1)
        ymin = max(0, int(min(y0, min(y1, y2))))
        ymax = min(H - 1, int(max(y0, max(y1, y2))) + 1)
        if xmin > xmax or ymin > ymax:
            continue
        z0, z1, z2 = z_vert[i0], z_vert[i1], z_vert[i2]
        c0b, c0g, c0r = v_col[i0, 0], v_col[i0, 1], v_col[i0, 2]
        c1b, c1g, c1r = v_col[i1, 0], v_col[i1, 1], v_col[i1, 2]
        c2b, c2g, c2r = v_col[i2, 0], v_col[i2, 1], v_col[i2, 2]
        for py in range(ymin, ymax + 1):
            yf = py + 0.5
            for px in range(xmin, xmax + 1):
                xf = px + 0.5
                w0 = ((x1 - xf) * (y2 - yf) - (y1 - yf) * (x2 - xf)) * inv_a
                if w0 < -1e-4:
                    continue
                w1 = ((x2 - xf) * (y0 - yf) - (y2 - yf) * (x0 - xf)) * inv_a
                if w1 < -1e-4:
                    continue
                w2 = 1.0 - w0 - w1
                if w2 < -1e-4:
                    continue
                z = w0 * z0 + w1 * z1 + w2 * z2
                if z > zbuf[py, px]:
                    zbuf[py, px] = z
                    img[py, px, 0] = np.uint8(w0 * c0b + w1 * c1b + w2 * c2b)
                    img[py, px, 1] = np.uint8(w0 * c0g + w1 * c1g + w2 * c2g)
                    img[py, px, 2] = np.uint8(w0 * c0r + w1 * c1r + w2 * c2r)
    return img


@nb.njit(cache=True)
def _vertex_normals_and_shade(V, faces, base_bgr):
    nv = V.shape[0]
    vn = np.zeros((nv, 3), np.float32)
    nf = faces.shape[0]
    for fi in range(nf):
        i0, i1, i2 = faces[fi, 0], faces[fi, 1], faces[fi, 2]
        e1x = V[i1, 0] - V[i0, 0]
        e1y = V[i1, 1] - V[i0, 1]
        e1z = V[i1, 2] - V[i0, 2]
        e2x = V[i2, 0] - V[i0, 0]
        e2y = V[i2, 1] - V[i0, 1]
        e2z = V[i2, 2] - V[i0, 2]
        nx = e1y * e2z - e1z * e2y
        ny = e1z * e2x - e1x * e2z
        nz = e1x * e2y - e1y * e2x
        vn[i0, 0] += nx; vn[i0, 1] += ny; vn[i0, 2] += nz
        vn[i1, 0] += nx; vn[i1, 1] += ny; vn[i1, 2] += nz
        vn[i2, 0] += nx; vn[i2, 1] += ny; vn[i2, 2] += nz

    # 3-point studio lighting (key + fill + specular + subtle rim)
    l1x, l1y, l1z = 0.24, 0.44, 0.865
    l2x, l2y, l2z = -0.58, 0.22, 0.784
    h1x, h1y, h1z = 0.125, 0.229, 0.965  # halfway for view=(0,0,1)
    v_col = np.empty((nv, 3), np.float32)
    bb, bg, br = base_bgr[0], base_bgr[1], base_bgr[2]
    for i in range(nv):
        nx, ny, nz = vn[i, 0], vn[i, 1], vn[i, 2]
        ln = np.sqrt(nx * nx + ny * ny + nz * nz)
        if ln > 1e-8:
            nx /= ln; ny /= ln; nz /= ln
        d1 = max(0.0, nx * l1x + ny * l1y + nz * l1z)
        d2 = max(0.0, nx * l2x + ny * l2y + nz * l2z)
        sp = max(0.0, nx * h1x + ny * h1y + nz * h1z)
        spec = (sp * sp * sp * sp * sp * sp * sp * sp) * 24.0  # crisp clay specular
        rim = max(0.0, 1.0 - max(0.0, nz))
        rim_term = (rim * rim) * 14.0
        sh = 0.22 + 0.64 * d1 + 0.24 * d2
        if sh > 1.05:
            sh = 1.05
        cb = bb * sh + spec + rim_term
        cg = bg * sh + spec + rim_term
        cr = br * sh + spec + rim_term
        v_col[i, 0] = 255.0 if cb > 255.0 else (0.0 if cb < 0.0 else cb)
        v_col[i, 1] = 255.0 if cg > 255.0 else (0.0 if cg < 0.0 else cg)
        v_col[i, 2] = 255.0 if cr > 255.0 else (0.0 if cr < 0.0 else cr)
    return v_col


class SMPLXMeshRenderer:
    """Fast studio-shaded SMPL-X upper-body + hands + face renderer."""

    def __init__(self):
        npz = np.load(SMPLX_NPZ, allow_pickle=True)
        V0 = npz["v_template"].astype(np.float32)
        F = npz["f"].astype(np.int32)
        v_keep = V0[:, 1] > -0.25  # full upper body, arms, hands, head, face
        self.faces_ub = np.ascontiguousarray(F[v_keep[F].all(1)], dtype=np.int32)
        v_face = (V0[:, 1] > 0.22) & (V0[:, 2] > -0.06) & (np.abs(V0[:, 0]) < 0.16)
        self.faces_face = np.ascontiguousarray(F[v_face[F].all(1)], dtype=np.int32)
        self.face_center_ids = np.where((V0[:, 1] > 0.28) & (V0[:, 1] < 0.44) & (V0[:, 2] > 0.04) & (np.abs(V0[:, 0]) < 0.09))[0]
        self.J_reg = npz["J_regressor"].astype(np.float32)
        # Warm up Numba JIT once
        z_v = np.ascontiguousarray(V0, dtype=np.float32)
        vc = _vertex_normals_and_shade(z_v, self.faces_ub, np.array([200.0, 200.0, 200.0], np.float32))
        p2 = np.ascontiguousarray(np.stack([32.0 + z_v[:, 0] * 40, 32.0 - z_v[:, 1] * 40], -1), np.float32)
        _rasterize_gouraud_zbuf(p2, np.ascontiguousarray(z_v[:, 2], np.float32), self.faces_ub, vc, 64, 64, 24, 24, 24)

    def render_view(self, V, faces, H, W, base_bgr, yaw_deg=0.0, pitch_deg=0.0, scale=1.0, center=None, cx=None, cy=None, bg=(26, 28, 32)):
        Vr = V - (V.mean(0) if center is None else center)
        if yaw_deg != 0.0 or pitch_deg != 0.0:
            R = Rotation.from_euler("yx", [yaw_deg, pitch_deg], degrees=True).as_matrix().astype(np.float32)
            Vr = Vr @ R.T
        Vr = np.ascontiguousarray(Vr, dtype=np.float32)
        # Mild perspective projection (f = 2.6 m camera distance -> natural 3D depth foreshortening!)
        cam_d = 2.6
        persp = cam_d / np.maximum(cam_d - Vr[:, 2], 0.5)
        u0 = (W * 0.5) if cx is None else cx
        v0 = (H * 0.5) if cy is None else cy
        pts2 = np.ascontiguousarray(np.stack([u0 + Vr[:, 0] * persp * scale, v0 - Vr[:, 1] * persp * scale], -1), np.float32)
        v_col = _vertex_normals_and_shade(Vr, faces, np.asarray(base_bgr, np.float32))
        return _rasterize_gouraud_zbuf(pts2, np.ascontiguousarray(Vr[:, 2], np.float32), faces, v_col, H, W, bg[0], bg[1], bg[2])

    def render_method_panel(self, V, J, title, W=480, H=520, side_yaw_deg=-75.0, sub_metric=""):
        """Render a complete 3-view studio panel: Top=Front Full, Bot-Left=75-deg Side, Bot-Right=Zoomed 3D Face."""
        st = STYLE.get(title, dict(bgr=(200, 200, 200), hdr=(110, 110, 110), tag=""))
        panel = np.full((H, W, 3), (22, 24, 28), np.uint8)
        hdr_h = 34
        # Header bar
        panel[0:hdr_h, :] = (32, 35, 42)
        cv2.rectangle(panel, (0, 0), (W - 1, 3), st["hdr"], -1)
        cv2.putText(panel, title, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (245, 248, 252), 2 if "Ours" in title or "GT" in title else 1, cv2.LINE_AA)
        if sub_metric:
            (tw, _), _ = cv2.getTextSize(sub_metric, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
            cv2.putText(panel, sub_metric, (W - tw - 10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (195, 210, 225), 1, cv2.LINE_AA)

        # Anchor on spine/chest midpoint and exact 3D face vertex centroid so face is always dead-centered!
        sh_mid = 0.5 * (J[16] + J[17])
        chest_c = np.array([sh_mid[0], sh_mid[1] - 0.06, sh_mid[2]], np.float32)
        head_c = V[self.face_center_ids].mean(0).astype(np.float32)

        # 1. Top: Front 3D Mesh
        top_h = 290
        im_f = self.render_view(V, self.faces_ub, top_h, W, st["bgr"], yaw_deg=0.0, pitch_deg=4.0, scale=325.0, center=chest_c, cx=W * 0.5, cy=top_h * 0.50, bg=(24, 26, 31))
        cv2.putText(im_f, "Front 3D", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (150, 160, 175), 1, cv2.LINE_AA)
        panel[hdr_h : hdr_h + top_h, 0:W] = im_f

        # 2. Bottom-Left: 75-deg Side 3D Mesh (matches Side RGB facing direction!)
        bot_y = hdr_h + top_h
        bot_h = H - bot_y
        side_w = int(W * 0.58)
        im_s = self.render_view(V, self.faces_ub, bot_h, side_w, st["bgr"], yaw_deg=side_yaw_deg, pitch_deg=3.0, scale=235.0, center=chest_c, cx=side_w * 0.56 if side_yaw_deg < 0 else side_w * 0.44, cy=bot_h * 0.50, bg=(20, 22, 27))
        cv2.putText(im_s, "Side 3D (Depth)", (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (150, 160, 175), 1, cv2.LINE_AA)
        panel[bot_y:H, 0:side_w] = im_s

        # 3. Bottom-Right: Zoomed 3D Face & Mouthing Mesh
        face_w = W - side_w
        im_fc = self.render_view(V, self.faces_face, bot_h, face_w, st["bgr"], yaw_deg=0.0, pitch_deg=2.0, scale=760.0, center=head_c, cx=face_w * 0.5, cy=bot_h * 0.52, bg=(26, 28, 34))
        cv2.putText(im_fc, "3D Face", (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (150, 160, 175), 1, cv2.LINE_AA)
        panel[bot_y:H, side_w:W] = im_fc

        # Clean dividers & subtle accent border on Ours / GT
        cv2.line(panel, (0, bot_y), (W, bot_y), (48, 52, 62), 1)
        cv2.line(panel, (side_w, bot_y), (side_w, H), (48, 52, 62), 1)
        bcol = st["hdr"] if ("Ours" in title or "GT" in title) else (45, 49, 58)
        cv2.rectangle(panel, (0, 0), (W - 1, H - 1), bcol, 2 if ("Ours" in title or "GT" in title) else 1)
        return panel


class FFmpegH264Writer:
    """Streams BGR frames straight to H.264 MP4 (yuv420p, universal playback in VS Code / browsers / VLC)."""

    def __init__(self, path, W, H, fps):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{W}x{H}", "-pix_fmt", "bgr24", "-r", f"{fps:.3f}",
            "-i", "-",
            "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            str(self.path),
        ]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def write(self, frame):
        self.proc.stdin.write(frame.tobytes())

    def close(self):
        self.proc.stdin.close()
        self.proc.wait()


def run_smplx_mesh_seq(fk, d, max_T=None, subtract_hand_mean=False, canonical_root=False):
    """Run batched SMPL-X FK -> upright vertices [T, 10475, 3] and joints [T, 55, 3] (+Y up, +Z toward camera)."""
    T = len(d["smplx_body_pose"])
    if max_T is not None:
        T = min(T, max_T)
    root = np.zeros((T, 3), np.float32) if canonical_root else np.asarray(d["smplx_root_pose"][:T], np.float32).copy()
    bp = np.asarray(d["smplx_body_pose"][:T], np.float32).reshape(T, 63)
    lh = np.asarray(d["smplx_lhand_pose"][:T], np.float32).reshape(T, 45).copy()
    rh = np.asarray(d["smplx_rhand_pose"][:T], np.float32).reshape(T, 45).copy()
    if subtract_hand_mean:
        lh = lh - fk.layer.left_hand_mean.detach().cpu().numpy().reshape(1, 45)
        rh = rh - fk.layer.right_hand_mean.detach().cpu().numpy().reshape(1, 45)
    jaw = np.asarray(d.get("smplx_jaw_pose", np.zeros((T, 3)))[:T], np.float32).reshape(T, 3)
    expr = np.asarray(d.get("smplx_expr", np.zeros((T, 10)))[:T, :10], np.float32).reshape(T, 10)
    if "smplx_shape" in d and len(d["smplx_shape"]) >= T:
        betas = np.asarray(d["smplx_shape"][:T, :10], np.float32)
    else:
        betas = np.repeat(np.asarray(SOKE_SHAPE[:10], np.float32)[None], T, 0)

    verts_all, joints_all = [], []
    bs = 64
    with torch.no_grad():
        for i in range(0, T, bs):
            j = min(T, i + bs)
            n = j - i
            z3 = torch.zeros(n, 3, dtype=torch.float32)
            o = fk.layer(
                betas=torch.from_numpy(betas[i:j]),
                global_orient=torch.from_numpy(root[i:j]),
                body_pose=torch.from_numpy(bp[i:j]),
                left_hand_pose=torch.from_numpy(lh[i:j]),
                right_hand_pose=torch.from_numpy(rh[i:j]),
                jaw_pose=torch.from_numpy(jaw[i:j]),
                leye_pose=z3,
                reye_pose=z3,
                expression=torch.from_numpy(expr[i:j]),
            )
            verts_all.append(o.vertices.numpy().astype(np.float32))
            joints_all.append(o.joints[:, :55].numpy().astype(np.float32))
    V = np.concatenate(verts_all, 0)
    J = np.concatenate(joints_all, 0)
    # Guarantee upright (+Y up, +Z forward) if released pose stored camera-flipped root_pose (e.g. NSA / SOKE!)
    if np.median(J[:, 15, 1] - J[:, 0, 1]) < 0:
        V = V * np.array([1.0, -1.0, -1.0], np.float32)
        J = J * np.array([1.0, -1.0, -1.0], np.float32)
    return V, J


def fit_aspect_crop(im, W, H):
    ih, iw = im.shape[:2]
    sc = max(W / max(iw, 1), H / max(ih, 1))
    nw, nh = int(round(iw * sc)), int(round(ih * sc))
    rs = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA)
    x0 = max(0, (nw - W) // 2)
    y0 = max(0, (nh - H) // 2)
    return rs[y0 : y0 + H, x0 : x0 + W]


def draw_skel_2d(img, pts, edges, col, thick=2, r=4):
    for a, b in edges:
        cv2.line(img, tuple(np.round(pts[a]).astype(int)), tuple(np.round(pts[b]).astype(int)), col, thick, cv2.LINE_AA)
    for p in pts:
        cv2.circle(img, tuple(np.round(p).astype(int)), r, col, -1, cv2.LINE_AA)


def save_4frame_sheet(sheet_frames, out_jpg):
    if not sheet_frames:
        return
    keys = sorted(sheet_frames.keys())
    ims = [cv2.resize(sheet_frames[k], (960, 540), interpolation=cv2.INTER_AREA) for k in keys[:4]]
    while len(ims) < 4:
        ims.append(ims[-1])
    grid = np.concatenate([np.concatenate([ims[0], ims[1]], 1), np.concatenate([ims[2], ims[3]], 1)], 0)
    cv2.imwrite(str(out_jpg), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 92])


def render_how2sign_gallery(fk, rend, clips=H2S_CLIPS):
    out_dir = SHOWCASE_ROOT / "01_how2sign_2cam_0.5x"
    out_dir.mkdir(parents=True, exist_ok=True)
    cmap = {c["name"]: c for c in h2s_names()}
    PW, PH = 480, 520
    TOP_BAR = 40
    W, H = PW * 4, TOP_BAR + PH * 2  # 1920 x 1080
    CAM = np.array([1.0, -1.0, -1.0], np.float32)

    methods = [
        ("NSA / SOKE (official)", "nsa"),
        ("SMPLer-X (repro)",      "smplerx"),
        ("BLANC (repro)",         "blanc_repro"),
        ("M3T / LaCRoS (repro)",  "m3t_repro"),
        ("KEEPSIGN (repro)",      "keepsign_repro"),
        ("SignGeoFit v5 (Ours)",  "signgeofit_v5"),
    ]
    summary = []
    for slug, cid, desc in clips:
        t0 = time.time()
        c = cmap[cid]
        f_front = frames(c["video"], step=1)
        side_v = OUT / "h2s_side/clips" / f"{cid.replace('rgb_front', 'rgb_side')}.mp4"
        f_side = frames(side_v, step=1) if side_v.exists() else []
        # Exact frame delay from two_camera/films.pkl (P0.5 fix: eliminates 125-292 ms side-view desync!)
        films_p = OUT / "observations/how2sign/val/two_camera/films.pkl"
        side_delay = 0
        if films_p.exists():
            finfo = pickle.load(open(films_p, "rb")).get(c["signer"])
            if finfo and "delay" in finfo:
                side_delay = int(finfo["delay"][1])
        true_signer = how2sign_signer(cid)
        f_ref, Y_ref, ok_ref = reference(cid)
        ref_map = {int(v): i for i, v in enumerate(f_ref)}

        # Load & run SMPL-X FK for all 6 methods
        meshes = {}
        T = len(f_front)
        occ_v4 = None
        for label, key in methods:
            p = c["fit"] if key == "nsa" else (OUT / "poses" / key / "how2sign/val" / f"{cid}.pkl")
            d = pickle.load(open(p, "rb"))
            if key == "signgeofit_v5":
                occ_v4 = d.get("face_occ", None)
            V, J = run_smplx_mesh_seq(fk, d, max_T=T)
            meshes[label] = (V, J)
            T = min(T, len(V))

        # Align X7 (7 upper joints) of Ours v4, NSA, M3T, BLANC to 2-Cam GT for Top-Down X-Z overlay!
        valid_t = [t for t in range(T) if t in ref_map]
        aligned_xz = {}
        gt_xz = np.full((T, 7, 3), np.nan, np.float32)
        if len(valid_t) >= 15:
            jr = np.array([ref_map[t] for t in valid_t])
            Yb = Y_ref[jr] * CAM
            ok = ok_ref[jr].astype(float)
            sh_g = np.median(Yb[:, :2].mean(1), 0)
            for idx_k, t in enumerate(valid_t):
                gt_xz[t] = Yb[idx_k] - sh_g
            # SMPLX joints indices in J[:, :55]: [16,17,18,19,20,21] + nose approx head(15)+[0,0,0.09]
            for label in ("SignGeoFit v5 (Ours)", "NSA / SOKE (official)", "M3T / LaCRoS (repro)", "KEEPSIGN (repro)"):
                J = meshes[label][1][:T]
                nose = J[:, 15] + np.array([0.0, -0.01, 0.09], np.float32)
                X7 = np.concatenate([J[:, [16, 17, 18, 19, 20, 21]], nose[:, None]], 1)
                Xa_v = lay(X7[valid_t].astype(float), Yb.astype(float), ok)
                Xa = np.zeros((T, 7, 3), np.float32)
                for idx_k, t in enumerate(valid_t):
                    Xa[t] = Xa_v[idx_k] - sh_g
                for t in range(T):
                    if t not in ref_map:
                        near = min(valid_t, key=lambda v: abs(v - t))
                        Xa[t] = Xa[near]
                aligned_xz[label] = Xa

        mp4_path = out_dir / f"{slug}_0.5x.mp4"
        jpg_path = out_dir / f"{slug}_sheet.jpg"
        writer = FFmpegH264Writer(mp4_path, W, H, fps=12.0)  # 0.5x of 24 fps!
        occ_m = occ_v4[:T, 1] if occ_v4 is not None else np.zeros(T, np.float32)
        kframes = sorted({max(3, T // 8), int(np.argmax(occ_m)) if occ_m.max() > 0.15 else T // 3, (2 * T) // 3, min(T - 4, (7 * T) // 8)})
        sheet = {}

        for t in range(T):
            canvas = np.full((H, W, 3), (14, 16, 20), np.uint8)
            # Top Banner
            cv2.putText(canvas, f"HOW2SIGN 2-CAM QUALITATIVE (0.5x SLOW-MO, 12 FPS)  |  {desc}  [{cid}]", (14, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (235, 240, 248), 2, cv2.LINE_AA)
            cv2.putText(canvas, f"Frame {t:03d}/{T:03d} ({t/24.0:.2f}s orig)", (W - 290, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (170, 225, 235), 1, cv2.LINE_AA)

            # Panel [0,0]: Front RGB (top half) + Side 2nd-Cam RGB GT (bottom half)
            p_rgb = np.full((PH, PW, 3), (22, 24, 28), np.uint8)
            half_h = PH // 2
            im_f = fit_aspect_crop(f_front[t], PW, half_h)
            cv2.rectangle(im_f, (0, 0), (PW, 28), (18, 20, 25), -1)
            cv2.putText(im_f, "Input Front RGB (Monocular)", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (245, 248, 252), 1, cv2.LINE_AA)
            if occ_m[t] > 0.25:
                cv2.rectangle(im_f, (PW - 210, 3), (PW - 6, 25), (30, 145, 225), -1)
                cv2.putText(im_f, f"HAND-OVER-MOUTH {100*occ_m[t]:.0f}%", (PW - 204, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (10, 12, 16), 1, cv2.LINE_AA)
            p_rgb[0:half_h] = im_f
            if len(f_side) > 0:
                # Exact synced side frame: t + side_delay (clamped to valid range) matching two_camera.py!
                si = int(np.clip(t + side_delay, 0, len(f_side) - 1))
                im_s = fit_aspect_crop(f_side[si], PW, PH - half_h)
                cv2.rectangle(im_s, (0, 0), (PW, 28), (18, 42, 28), -1)
                cv2.putText(im_s, f"Side RGB (2nd Cam GT, synced delay={side_delay:+d}f, S{true_signer})", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (140, 245, 165), 1, cv2.LINE_AA)
                p_rgb[half_h:PH] = im_s
            cv2.rectangle(p_rgb, (0, 0), (PW - 1, PH - 1), (75, 175, 105), 2)
            canvas[TOP_BAR : TOP_BAR + PH, 0:PW] = p_rgb

            # Panel [1,0]: Top-Down X-Z Depth Overlay vs Real 2-Camera GT + live per-frame wrist 3D error!
            p_xz = np.full((PH, PW, 3), (20, 22, 27), np.uint8)
            cv2.rectangle(p_xz, (0, 0), (PW, 34), (32, 35, 42), -1)
            cv2.putText(p_xz, "Top-Down X-Z Depth vs 2-Cam GT (Up = Forward)", (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 245, 250), 1, cv2.LINE_AA)
            cx, cy, sc = PW // 2, int(PH * 0.68), 460.0
            cv2.line(p_xz, (20, cy), (PW - 20, cy), (50, 54, 64), 1)
            cv2.line(p_xz, (cx, 44), (cx, PH - 110), (50, 54, 64), 1)
            to_xz = lambda P: np.stack([cx + P[:, 0] * sc, cy - P[:, 2] * sc], -1)
            if np.isfinite(gt_xz[t]).all():
                draw_skel_2d(p_xz, to_xz(gt_xz[t]), BODY_EDGES, (70, 230, 95), 3, 5)
            leg = [
                ("NSA / SOKE (official)", (90, 155, 235), "NSA"),
                ("KEEPSIGN (repro)",      (158, 200, 220), "KEEPSIGN"),
                ("M3T / LaCRoS (repro)",  (80, 90, 245),  "M3T"),
                ("SignGeoFit v5 (Ours)",  (235, 220, 65), "Ours v5"),
            ]
            y_bar = PH - 96
            cv2.putText(p_xz, "Green = 2-Cam GT | Per-frame Wrist Depth Err:", (12, y_bar - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (165, 235, 175), 1, cv2.LINE_AA)
            for idx_l, (lbl, col, short) in enumerate(leg):
                if lbl in aligned_xz:
                    P = aligned_xz[lbl][t]
                    draw_skel_2d(p_xz, to_xz(P), BODY_EDGES, col, 2 if short != "Ours v5" else 3, 3 if short != "Ours v5" else 4)
                    if np.isfinite(gt_xz[t]).all():
                        ez = float(np.abs(P[4:6, 2] - gt_xz[t, 4:6, 2]).mean() * 100.0)
                        e3 = float(np.linalg.norm(P[4:6] - gt_xz[t, 4:6], axis=-1).mean() * 100.0)
                        yy = y_bar + 14 + idx_l * 20
                        cv2.putText(p_xz, f"{short:8s}", (12, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 2 if short == "Ours v5" else 1, cv2.LINE_AA)
                        bw = int(min(ez * 22.0, 210))
                        cv2.rectangle(p_xz, (94, yy - 11), (94 + bw, yy + 2), col, -1)
                        cv2.putText(p_xz, f"|dZ|={ez:4.1f}cm (3D {e3:4.1f}cm)", (314, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (215, 220, 230), 1, cv2.LINE_AA)
            cv2.rectangle(p_xz, (0, 0), (PW - 1, PH - 1), (50, 54, 64), 1)
            canvas[TOP_BAR + PH : TOP_BAR + 2 * PH, 0:PW] = p_xz

            # 6 Method 3D Mesh Panels
            slots = [
                (0, 1, "NSA / SOKE (official)"),
                (0, 2, "SMPLer-X (repro)"),
                (0, 3, "BLANC (repro)"),
                (1, 1, "M3T / LaCRoS (repro)"),
                (1, 2, "KEEPSIGN (repro)"),
                (1, 3, "SignGeoFit v5 (Ours)"),
            ]
            for r_i, c_i, lbl in slots:
                V, J = meshes[lbl]
                sub = ""
                if lbl in aligned_xz and np.isfinite(gt_xz[t]).all():
                    ez = float(np.abs(aligned_xz[lbl][t, 4:6, 2] - gt_xz[t, 4:6, 2]).mean() * 100.0)
                    sub = f"|dZ| {ez:.1f}cm"
                pan = rend.render_method_panel(V[t], J[t], lbl, W=PW, H=PH, side_yaw_deg=-75.0, sub_metric=sub)
                canvas[TOP_BAR + r_i * PH : TOP_BAR + (r_i + 1) * PH, c_i * PW : (c_i + 1) * PW] = pan

            writer.write(canvas)
            if t in kframes:
                sheet[t] = canvas.copy()

        writer.close()
        save_4frame_sheet(sheet, jpg_path)
        print(f"  [H2S] {mp4_path.name} ({T}f @ 12fps = {T/12:.1f}s) in {time.time()-t0:.1f}s", flush=True)
        summary.append((mp4_path.name, jpg_path.name, f"{T/12.0:.1f}s", desc))
    return summary


def render_sgnify_gallery(fk, rend, clips=SGNIFY_CLIPS):
    out_dir = SHOWCASE_ROOT / "02_sgnify_vicon_gt_0.5x"
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = load_eval_meta()
    ub_ids, lh_ids, rh_ids, face_ids = meta["ub"], meta["lh"], meta["rh"], meta["face"]
    PW, PH = 480, 520
    TOP_BAR = 40
    W, H = PW * 4, TOP_BAR + PH * 2

    def _tr_v2v(vp, vg, ids):
        dp = vp[ids] - vp[ids].mean(0, keepdims=True)
        dg = vg[ids] - vg[ids].mean(0, keepdims=True)
        return float(np.linalg.norm(dp - dg, axis=-1).mean() * 1000.0)

    def _build_v4_world(sign, T):
        zb = np.load(SGNIFY_OBS / "body" / f"{sign}.npz")
        d4 = pickle.load(open(OUT / "poses/ours_v4_actor/sgnify/val" / f"{sign}.pkl", "rb"))
        fi = np.clip(np.arange(T), 0, len(d4["smplx_body_pose"]) - 1)
        p66 = zb["pose"][fi].astype(np.float32)
        root = Rotation.from_matrix(CAM_FLIP[None] @ Rotation.from_rotvec(p66[:, :3]).as_matrix()).as_rotvec().astype(np.float32)
        bp_nlf = p66[:, 3:66].reshape(T, 21, 3).copy()
        bp_v4 = np.asarray(d4["smplx_body_pose"][fi], np.float32).reshape(T, 21, 3)
        R_v4 = Rotation.from_rotvec(np.concatenate([d4["smplx_root_pose"][fi, None], bp_v4], 1).reshape(-1, 3)).as_matrix().reshape(T, 22, 3, 3)
        R_nlf = Rotation.from_rotvec(np.concatenate([root[:, None], bp_nlf], 1).reshape(-1, 3)).as_matrix().reshape(T, 22, 3, 3)

        def _fk_g(Ra):
            g = {0: Ra[:, 0]}
            for ch in ((3, 6, 9, 13, 16, 18, 20), (3, 6, 9, 14, 17, 19, 21)):
                pi = 0
                for j in ch:
                    if j not in g:
                        g[j] = g[pi] @ Ra[:, j]
                    pi = j
            return g

        gv4, gnlf = _fk_g(R_v4), _fk_g(R_nlf)
        for ej, wj in ((18, 20), (19, 21)):
            bp_nlf[:, wj - 1] = Rotation.from_matrix(np.swapaxes(gnlf[ej], -1, -2) @ gv4[wj]).as_rotvec().astype(np.float32)
        betas = np.repeat(np.median(zb["betas"].astype(np.float32), 0, keepdims=True), T, 0)
        return dict(
            smplx_root_pose=root, smplx_body_pose=bp_nlf.reshape(T, 63),
            smplx_lhand_pose=np.asarray(d4["smplx_lhand_pose"][fi], np.float32),
            smplx_rhand_pose=np.asarray(d4["smplx_rhand_pose"][fi], np.float32),
            smplx_jaw_pose=np.asarray(d4["smplx_jaw_pose"][fi], np.float32),
            smplx_expr=np.asarray(d4["smplx_expr"][fi, :10], np.float32),
            smplx_shape=betas,
        )

    summary = []
    for slug, sign, desc in clips:
        t0 = time.time()
        fdir = SGNIFY_BASE / "frames" / sign
        gdir = SGNIFY_BASE / "smplx_gt" / sign
        imgs = sorted(p for p in fdir.iterdir() if p.suffix in (".png", ".jpg"))
        objs = {int(p.stem): p for p in gdir.glob("*.obj")}
        # Match every available RGB frame that has a Vicon GT .obj!
        lo_seg, hi_seg = meta["seg"][sign][0] * 2, meta["seg"][sign][1] * 2
        pairs_fg = []
        for idx, imp in enumerate(imgs):
            m = re.search(r"(\d+)", imp.stem)
            if not m:
                continue
            fn = int(m.group(1)) * 2
            if fn in objs:
                pairs_fg.append((idx, imp, objs[fn], lo_seg <= fn <= hi_seg))
        if not pairs_fg:
            print(f"  [SGNify] SKIP {sign}: no matched GT objs")
            continue
        f_idx = np.array([x[0] for x in pairs_fg], dtype=np.int64)
        T = len(pairs_fg)
        max_fi = int(f_idx.max()) + 1

        rgb_seq = [cv2.imread(str(x[1])) for x in pairs_fg]
        V_gt = np.stack([load_obj_verts(x[2]) for x in pairs_fg], 0)
        J_gt = np.einsum("jv,tvc->tjc", meta["J_reg"], V_gt).astype(np.float32)

        meshes = {"Vicon 54-Cam GT": (V_gt, J_gt)}
        # Include official DexAvatar WACV26 on active frames (fallback to SMPLer-X on non-central frames where DexAvatar wasn't exported!)
        dex_loader = make_third_party_loader("dexavatar")
        d_spx = pickle.load(open(OUT / "poses/smplerx/sgnify/val" / f"{sign}.pkl", "rb"))
        V_spx, J_spx = run_smplx_mesh_seq(fk, d_spx, max_T=max_fi)
        meshes["SMPLer-X (repro)"] = (V_spx[np.clip(f_idx, 0, len(V_spx) - 1)], J_spx[np.clip(f_idx, 0, len(J_spx) - 1)])
        for lbl, key in (
            ("BLANC (repro)", "blanc_repro"),
            ("M3T / LaCRoS (repro)", "m3t_repro"),
            ("KEEPSIGN (repro)", "keepsign_repro"),
            ("SignGeoFit v5 (Ours)", "signgeofit_v5_world"),
        ):
            d = pickle.load(open(OUT / "poses" / key / "sgnify/val" / f"{sign}.pkl", "rb"))
            V, J = run_smplx_mesh_seq(fk, d, max_T=max_fi)
            ii = np.clip(f_idx, 0, len(V) - 1)
            meshes[lbl] = (V[ii], J[ii])

        mp4_path = out_dir / f"{slug}_0.5x.mp4"
        jpg_path = out_dir / f"{slug}_sheet.jpg"
        writer = FFmpegH264Writer(mp4_path, W, H, fps=15.0)  # 0.5x of 30 fps!
        kframes = sorted({max(2, T // 6), T // 3, (2 * T) // 3, min(T - 3, (5 * T) // 6)})
        sheet = {}

        method_order = ["SMPLer-X (repro)", "BLANC (repro)", "M3T / LaCRoS (repro)", "KEEPSIGN (repro)", "SignGeoFit v5 (Ours)"]
        for t in range(T):
            canvas = np.full((H, W, 3), (14, 16, 20), np.uint8)
            cv2.putText(canvas, f"SGNIFY 54-CAM VICON GT QUALITATIVE (0.5x SLOW-MO, 15 FPS)  |  {desc}", (14, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (235, 240, 248), 2, cv2.LINE_AA)
            cv2.putText(canvas, f"Frame {t:03d}/{T:03d} (3D Vicon Mesh GT)", (W - 310, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (140, 225, 245), 1, cv2.LINE_AA)

            # [0,0] Front RGB
            im_r = fit_aspect_crop(rgb_seq[t], PW, PH)
            cv2.rectangle(im_r, (0, 0), (PW, 34), (18, 20, 25), -1)
            cv2.putText(im_r, f"Input Front RGB  |  Sign: {sign}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (245, 248, 252), 1, cv2.LINE_AA)
            is_act = pairs_fg[t][3]
            badge_col = (55, 175, 110) if is_act else (85, 90, 102)
            cv2.rectangle(im_r, (PW - 125, 5), (PW - 8, 29), badge_col, -1)
            cv2.putText(im_r, "ACTIVE SIGN" if is_act else "IDLE START/END", (PW - 120, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (15, 18, 22) if is_act else (220, 225, 232), 1, cv2.LINE_AA)
            cv2.rectangle(im_r, (0, 0), (PW - 1, PH - 1), (55, 165, 215), 2)
            canvas[TOP_BAR : TOP_BAR + PH, 0:PW] = im_r

            # Compute live per-frame TR-V2V vs Vicon GT
            errs = {}
            for lbl in method_order:
                vp = meshes[lbl][0][t]
                vg = V_gt[t]
                errs[lbl] = (
                    _tr_v2v(vp, vg, ub_ids),
                    0.5 * (_tr_v2v(vp, vg, lh_ids) + _tr_v2v(vp, vg, rh_ids)),
                    _tr_v2v(vp, vg, face_ids),
                )

            # [1,0] Live Per-Frame TR-V2V Error Bars (UB / Hands / Face in mm)
            p_err = np.full((PH, PW, 3), (20, 22, 27), np.uint8)
            cv2.rectangle(p_err, (0, 0), (PW, 34), (32, 35, 42), -1)
            cv2.putText(p_err, "Live TR-V2V vs 54-Cam Vicon GT (mm, lower=better)", (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (240, 245, 250), 1, cv2.LINE_AA)
            y0 = 62
            for idx_m, lbl in enumerate(method_order):
                ub_e, h_e, f_e = errs[lbl]
                col = STYLE[lbl]["hdr"] if "Ours" in lbl else STYLE[lbl]["bgr"]
                short = lbl.replace(" (repro)", "").replace("SignGeoFit ", "")
                yb = y0 + idx_m * 88
                cv2.putText(p_err, short, (12, yb), cv2.FONT_HERSHEY_SIMPLEX, 0.52, col, 2 if "Ours" in lbl else 1, cv2.LINE_AA)
                for j_b, (mtag, val, vmax) in enumerate((("UB", ub_e, 55.0), ("Hands", h_e, 32.0), ("Face", f_e, 10.0))):
                    yy = yb + 18 + j_b * 18
                    cv2.putText(p_err, f"{mtag:5s}", (18, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (175, 182, 195), 1, cv2.LINE_AA)
                    bw = int(min(val / vmax, 1.0) * 280)
                    cv2.rectangle(p_err, (78, yy - 10), (78 + bw, yy + 2), col, -1)
                    cv2.putText(p_err, f"{val:5.1f} mm", (368, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (225, 230, 240), 1, cv2.LINE_AA)
            cv2.rectangle(p_err, (0, 0), (PW - 1, PH - 1), (50, 54, 64), 1)
            canvas[TOP_BAR + PH : TOP_BAR + 2 * PH, 0:PW] = p_err

            # 6 3D Mesh Panels
            slots = [
                (0, 1, "Vicon 54-Cam GT"),
                (0, 2, "SMPLer-X (repro)"),
                (0, 3, "BLANC (repro)"),
                (1, 1, "M3T / LaCRoS (repro)"),
                (1, 2, "KEEPSIGN (repro)"),
                (1, 3, "SignGeoFit v5 (Ours)"),
            ]
            for r_i, c_i, lbl in slots:
                V, J = meshes[lbl]
                sub = "GROUND TRUTH" if lbl == "Vicon 54-Cam GT" else f"UB {errs[lbl][0]:.1f} | H {errs[lbl][1]:.1f}mm"
                pan = rend.render_method_panel(V[t], J[t], lbl, W=PW, H=PH, side_yaw_deg=-70.0, sub_metric=sub)
                canvas[TOP_BAR + r_i * PH : TOP_BAR + (r_i + 1) * PH, c_i * PW : (c_i + 1) * PW] = pan

            writer.write(canvas)
            if t in kframes:
                sheet[t] = canvas.copy()

        writer.close()
        save_4frame_sheet(sheet, jpg_path)
        print(f"  [SGNify] {mp4_path.name} ({T}f @ 15fps = {T/15:.1f}s) in {time.time()-t0:.1f}s", flush=True)
        summary.append((mp4_path.name, jpg_path.name, f"{T/15.0:.1f}s", desc))
    return summary


def render_csl_gallery(fk, rend, clips=CSL_CLIPS):
    out_dir = SHOWCASE_ROOT / "03_csl_daily_zeroshot_0.5x"
    out_dir.mkdir(parents=True, exist_ok=True)
    cmap = {c["name"]: c for c in corpus("csl", "val")}
    o_csl = OUT / "observations/csl/val"
    ss_csl = SSClips("csl_dev")
    PW, PH = 540, 520
    TOP_BAR = 40
    W, H = PW * 3, TOP_BAR + PH * 2  # 1620 x 1080

    summary = []
    for slug, cid, desc in clips:
        t0 = time.time()
        c = cmap[cid]
        f_all = frames(c["video"], step=1)
        rel = pickle.load(open(c["fit"], "rb"))
        d4 = pickle.load(open(OUT / "poses/signgeofit_v5_csl/csl/val" / f"{cid}.pkl", "rb"))
        dm = pickle.load(open(OUT / "poses/m3t_repro/csl/val" / f"{cid}.pkl", "rb"))
        d_ss = ss_released(ss_csl.get(cid))
        # Also load SignSparK's real 56D FLAME face (6D jaw + 50D expr) for 100% fair face rendering!
        import io
        from signspark import matrix as ss_matrix
        v_raw = ss_csl.t.get(cid.encode())
        if v_raw is not None:
            z_ss = np.load(io.BytesIO(v_raw), allow_pickle=False)
            if "face_features" in z_ss:
                ff = z_ss["face_features"].astype(np.float64)
                n_ff = min(len(ff), len(d_ss["smplx_jaw_pose"]))
                d_ss["smplx_jaw_pose"][:n_ff] = Rotation.from_matrix(ss_matrix(ff[:n_ff, :6].reshape(n_ff, 1, 6), True).reshape(-1, 3, 3)).as_rotvec().astype(np.float32)
                d_ss["smplx_expr"][:n_ff] = ff[:n_ff, 6:16].astype(np.float32)

        # Exact active signing window alignment (`place()`, median corr=0.983)
        k = np.load(o_csl / "points" / f"{cid}.npz")
        m = len(d4["smplx_body_pose"])
        n_full = min(len(f_all), len(dm["smplx_body_pose"]), len(k["points"]))
        if m < n_full:
            J_rel = joints_of(fk, rel)[0][:m]
            sign = np.sign(np.median(J_rel[:, 16:18, 1].mean(1) - J_rel[:, 55, 1]))
            y = sign * (J_rel[:, [18, 19, 20, 21], 1] - J_rel[:, 16:18, 1].mean(1, keepdims=True))
            _, a = place(y, k["points"][:n_full].astype(float), k["conf"][:n_full].astype(float))
        else:
            a = 0
        a = min(a, max(0, n_full - m))
        dm_w = {kk: vv[a : a + m] if hasattr(vv, "__len__") and len(vv) >= a + m else vv for kk, vv in dm.items()}
        f_rgb = f_all[a : a + m]

        # Run SMPL-X FK for all 4 families
        meshes = {
            "SOKE (official)":       run_smplx_mesh_seq(fk, rel, max_T=m),
            "SignSparK (official)":  run_smplx_mesh_seq(fk, d_ss, max_T=m, subtract_hand_mean=True, canonical_root=True),
            "M3T / LaCRoS (repro)":  run_smplx_mesh_seq(fk, dm_w, max_T=m),
            "SignGeoFit v5 (Ours)":  run_smplx_mesh_seq(fk, d4, max_T=m),
        }
        T = min(len(f_rgb), *(len(v[0]) for v in meshes.values()))
        occ_v4 = d4.get("face_occ", np.zeros((T, 2), np.float32))[:T, 1]

        mp4_path = out_dir / f"{slug}_{cid}_0.5x.mp4"
        jpg_path = out_dir / f"{slug}_{cid}_sheet.jpg"
        writer = FFmpegH264Writer(mp4_path, W, H, fps=15.0)  # 0.5x of 30 fps!
        kframes = sorted({max(2, T // 6), int(np.argmax(occ_v4)) if occ_v4.max() > 0.15 else T // 3, (2 * T) // 3, min(T - 3, (5 * T) // 6)})
        sheet = {}

        for t in range(T):
            canvas = np.full((H, W, 3), (14, 16, 20), np.uint8)
            cv2.putText(canvas, f"CSL-DAILY ZERO-SHOT QUALITATIVE (0.5x SLOW-MO, 15 FPS)  |  {desc} [{cid}]", (14, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (235, 240, 248), 2, cv2.LINE_AA)
            cv2.putText(canvas, f"Frame {t:03d}/{T:03d}", (W - 165, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (170, 225, 235), 1, cv2.LINE_AA)

            # [0,0] Front RGB
            im_r = fit_aspect_crop(f_rgb[t], PW, PH)
            cv2.rectangle(im_r, (0, 0), (PW, 34), (18, 20, 25), -1)
            cv2.putText(im_r, f"Input Front RGB (CSL-Daily) | Active Win [{a}:{a+m}]", (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (245, 248, 252), 1, cv2.LINE_AA)
            if occ_v4[t] > 0.25:
                cv2.rectangle(im_r, (PW - 205, 4), (PW - 6, 28), (30, 145, 225), -1)
                cv2.putText(im_r, f"HAND-OVER-MOUTH {100*occ_v4[t]:.0f}%", (PW - 199, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (10, 12, 16), 1, cv2.LINE_AA)
            cv2.rectangle(im_r, (0, 0), (PW - 1, PH - 1), (75, 175, 105), 2)
            canvas[TOP_BAR : TOP_BAR + PH, 0:PW] = im_r

            # [1,0] Top-Down X-Z Depth Comparison across all 4 CSL families
            p_xz = np.full((PH, PW, 3), (20, 22, 27), np.uint8)
            cv2.rectangle(p_xz, (0, 0), (PW, 34), (32, 35, 42), -1)
            cv2.putText(p_xz, "Top-Down X-Z Depth Comparison (Up = Forward)", (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 245, 250), 1, cv2.LINE_AA)
            cx, cy, sc = PW // 2, int(PH * 0.68), 490.0
            cv2.line(p_xz, (20, cy), (PW - 20, cy), (50, 54, 64), 1)
            cv2.line(p_xz, (cx, 44), (cx, PH - 105), (50, 54, 64), 1)
            to_xz = lambda P: np.stack([cx + P[:, 0] * sc, cy - P[:, 2] * sc], -1)
            leg = [
                ("SOKE (official)",      (90, 155, 235)),
                ("SignSparK (official)", (215, 195, 130)),
                ("M3T / LaCRoS (repro)", (85, 95, 245)),
                ("SignGeoFit v5 (Ours)", (235, 225, 65)),
            ]
            for idx_l, (lbl, col) in enumerate(leg):
                J = meshes[lbl][1][t]
                sh_m = 0.5 * (J[16] + J[17])
                nose = J[15] + np.array([0.0, -0.01, 0.09], np.float32)
                P7 = np.concatenate([J[[16, 17, 18, 19, 20, 21]], nose[None]], 0) - sh_m
                draw_skel_2d(p_xz, to_xz(P7), BODY_EDGES, col, 3 if "Ours" in lbl else 2, 4 if "Ours" in lbl else 3)
                yy = PH - 84 + idx_l * 21
                cv2.rectangle(p_xz, (18, yy - 10), (34, yy + 2), col, -1)
                cv2.putText(p_xz, f"{lbl}  (L/R wrist Z: {P7[4,2]*100:+.1f} / {P7[5,2]*100:+.1f} cm)", (44, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.44, col, 2 if "Ours" in lbl else 1, cv2.LINE_AA)
            cv2.rectangle(p_xz, (0, 0), (PW - 1, PH - 1), (50, 54, 64), 1)
            canvas[TOP_BAR + PH : TOP_BAR + 2 * PH, 0:PW] = p_xz

            # 4 Method Panels
            slots = [
                (0, 1, "SOKE (official)"),
                (0, 2, "SignSparK (official)"),
                (1, 1, "M3T / LaCRoS (repro)"),
                (1, 2, "SignGeoFit v5 (Ours)"),
            ]
            for r_i, c_i, lbl in slots:
                V, J = meshes[lbl]
                pan = rend.render_method_panel(V[t], J[t], lbl, W=PW, H=PH, side_yaw_deg=-75.0)
                canvas[TOP_BAR + r_i * PH : TOP_BAR + (r_i + 1) * PH, c_i * PW : (c_i + 1) * PW] = pan

            writer.write(canvas)
            if t in kframes:
                sheet[t] = canvas.copy()

        writer.close()
        save_4frame_sheet(sheet, jpg_path)
        print(f"  [CSL] {mp4_path.name} ({T}f @ 15fps = {T/15:.1f}s) in {time.time()-t0:.1f}s", flush=True)
        summary.append((mp4_path.name, jpg_path.name, f"{T/15.0:.1f}s", desc))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["all", "pilot", "h2s", "sgnify", "csl"], default="all")
    args = ap.parse_args()

    torch.set_num_threads(8)
    SHOWCASE_ROOT.mkdir(parents=True, exist_ok=True)
    fk = SMPLXJoints("cpu", load_stats=False)
    rend = SMPLXMeshRenderer()

    if args.only == "pilot":
        render_how2sign_gallery(fk, rend, clips=H2S_CLIPS[:1])
        render_sgnify_gallery(fk, rend, clips=SGNIFY_CLIPS[:1])
        render_csl_gallery(fk, rend, clips=CSL_CLIPS[:1])
        return

    s_h2s = render_how2sign_gallery(fk, rend) if args.only in ("all", "h2s") else []
    s_sgn = render_sgnify_gallery(fk, rend) if args.only in ("all", "sgnify") else []
    s_csl = render_csl_gallery(fk, rend) if args.only in ("all", "csl") else []

    if args.only == "all":
        lines = [
            "# Thư viện So sánh Trực quan 3D Pseudo-GT (0.5x Slow-Motion, H.264)",
            "",
            "Mọi video đều được xuất ở **tốc độ 0.5× chậm gấp đôi** (`12 fps` cho How2Sign 24 fps, `15 fps` cho SGNify & CSL-Daily 30 fps) kèm **mô hình lưới 3D SMPL-X đầy đủ (Front 3D + Side 75° 3D + Cận Mặt 3D)** và ảnh tóm tắt 4 khung (`*_sheet.jpg`).",
            "",
            "## 1. How2Sign Hai Camera (Người ký chưa gặp 1–4, 6 họ Pseudo-GT song song — `01_how2sign_2cam_0.5x/`)",
            "| Video (0.5x) | Ảnh 4 khung | Thời lượng | Ghi chú nội dung & ca tiêu biểu |",
            "|---|---|---:|---|",
        ]
        for mp4, jpg, dur, desc in s_h2s:
            lines.append(f"| `{mp4}` | `{jpg}` | {dur} | {desc} |")
        lines += [
            "",
            "## 2. SGNify 54-Camera Vicon GT (Đối chiếu trực tiếp Lưới 3D GT thật — `02_sgnify_vicon_gt_0.5x/`)",
            "| Video (0.5x) | Ảnh 4 khung | Thời lượng | Ghi chú nội dung |",
            "|---|---|---:|---|",
        ]
        for mp4, jpg, dur, desc in s_sgn:
            lines.append(f"| `{mp4}` | `{jpg}` | {dur} | {desc} |")
        lines += [
            "",
            "## 3. CSL-Daily Tiếng Trung Zero-Shot (3 cặp chéo người ký, 4 họ Pseudo-GT — `03_csl_daily_zeroshot_0.5x/`)",
            "| Video (0.5x) | Ảnh 4 khung | Thời lượng | Ghi chú nội dung |",
            "|---|---|---:|---|",
        ]
        for mp4, jpg, dur, desc in s_csl:
            lines.append(f"| `{mp4}` | `{jpg}` | {dur} | {desc} |")
        (SHOWCASE_ROOT / "README_GALLERY.md").write_text("\n".join(lines) + "\n")
        print(f"Wrote gallery index: {SHOWCASE_ROOT / 'README_GALLERY.md'}")


if __name__ == "__main__":
    main()
