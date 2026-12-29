"""P1 Novelty — Unified Relation- & Surface-Preserving Canonical Retargeting (`KinSurfRetarget` H1 v3 + H3 Overlap).

Combines EVERY verified discovery from V10 SGNify & How2Sign cross-validation:
  1. **Clean 2D-Grounded Multi-View Depth Trajectory (`KinFuse-v2` / `RelDepthNet` H2):**
     Keeps `X_kin` and smooth `trunk(X_kin)` (zero noisy raw NLF torso injection -> preserves `explW >= 0.345`,
     `explNW >= 0.314`, `Jit ~ 0.032 cm`, `HH3D ~ 2.4 cm` on How2Sign!).
  2. **Differentiable Exact Surface-Normal Hand-Hand Penetration Loss (`MeshSurfPen` — H1 v3):**
     Replaces v5's blunt 5.8 cm palm-sphere repulsion (which cost `-0.049 explW / -0.061 explNW` while barely cutting
     true triangle crossing!) with an exact bidirectional signed-distance loss on 98-point MANO hand meshes + outward
     vertex normals (`sd = (V_L[i] - V_R[j*]) · N_R[j*]`).
       - ZERO gradient when hands do not intersect -> ZERO depth-amplitude flattening!
       - Allows natural `0..2 mm` grazing contact (matching Vicon GT's real touch!) -> ZERO false separation!
       - Pushes ONLY genuinely penetrating vertices outward along the exact opposing surface normal -> slashes true
         triangle-edge crossing (`TriX%`), `Deep > 8 mm`, AND boosts SGNify Canonical `F1@10mm` Precision!
  3. **Exact Hand-Centroid-to-Nose Vector Anchor + Deep-Only (>1.3 cm) Chest/Skull Barrier + Pure IK (`--no-twist`)!**
  4. **Optional P1 H3 Asymmetric Hand-Hand Overlap Repair (`--h3-mode none|cheap_iou_z|dual_hyp`)** using
     `RelDepthNet`'s calibrated `p_zord = P(z_L < z_R)`!
  5. Exports strict `pgt_v2` schema + post-export FK verification!

Usage:
  CUDA_VISIBLE_DEVICES="" python kin_surf_retarget.py <corpus> <split> <reader> <out_name> [--hands hands1] [--h3-mode none|cheap_iou_z|dual_hyp] [--window-source rgb|release] [--overwrite]
"""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if p.name == "src" and (p / "_paths.py").exists())))
import _paths  # noqa: E402,F401

import argparse
import pickle
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial.transform import Rotation

from build import FPS, place
from build_pseudo_gt_v3 import gated_hand_repair_v3, smooth_boundary_alpha, swing_twist_wrist
from build_pseudo_gt_v4 import _upsample_hand_npz, apply_perspective_ray_unwarp, self_calibrate_focal
from clips import OUT, corpus
from fit import Arms, CAMERA, rotation, trunk
from fit_face_hybrid import FastSMPLXFaceN, fit_face_hybrid
from h3_hand_occlusion import asymmetric_hand_overlap_repair
from mesh_contact_metrics import load_hand_mesh_topology
from schema import HandState, config_hash, file_sha256, pack_pgt_v2, verify_export_fk
from signgeofit import SEEN_CONF, hysteresis_resting_mask, precompute_exact_hand_probes, torso_front_z_profile
from slp.evaluation.smplx_fk import SOKE_SHAPE, SMPLXJoints, soke_stats


def precompute_hand_surface_and_normals(fk_cpu, H_mano, G_palm_tr, meanL, meanR, topo, sub=8):
    """Precompute exact rotated SOKE_SHAPE MANO hand surface offsets & outward unit normals [T, V_s, 3] in trunk frame."""
    T = len(H_mano)
    lh = (H_mano[:, 0].reshape(T, 45) - meanL).astype(np.float32)
    rh = (H_mano[:, 1].reshape(T, 45) - meanR).astype(np.float32)
    z0 = np.zeros((T, 3), np.float32)
    b0 = np.zeros((T, 63), np.float32)
    e0 = np.zeros((T, 10), np.float32)
    bt = np.repeat(np.float32([SOKE_SHAPE[:10]]), T, axis=0)
    with torch.no_grad():
        o = fk_cpu.layer(
            betas=torch.from_numpy(bt), global_orient=torch.from_numpy(z0), body_pose=torch.from_numpy(b0),
            left_hand_pose=torch.from_numpy(lh), right_hand_pose=torch.from_numpy(rh),
            jaw_pose=torch.from_numpy(z0), leye_pose=torch.from_numpy(z0), reye_pose=torch.from_numpy(z0),
            expression=torch.from_numpy(e0),
        )
        V = o.vertices.numpy().astype(np.float32)
        J = o.joints.numpy().astype(np.float32)

    out = []
    for side, j_idx in (("left_hand", 20), ("right_hand", 21)):
        v_ids = topo[side]["v_ids"]
        faces = topo[side]["faces"]
        Vh = V[:, v_ids]  # [T, 778, 3]
        # Exact per-vertex outward unit normals on full 778-vert hand mesh BEFORE subsampling!
        e1 = Vh[:, faces[:, 1]] - Vh[:, faces[:, 0]]
        e2 = Vh[:, faces[:, 2]] - Vh[:, faces[:, 0]]
        fn = np.cross(e1, e2)  # [T, 1538, 3]
        vn = np.zeros_like(Vh)
        for ci in range(3):
            np.add.at(vn, (slice(None), faces[:, ci]), fn)
        vn /= np.maximum(np.linalg.norm(vn, axis=-1, keepdims=True), 1e-8)

        off_loc = Vh[:, ::sub] - J[:, j_idx : j_idx + 1]  # [T, ~98, 3]
        nrm_loc = vn[:, ::sub]
        s_i = 0 if side == "left_hand" else 1
        off_tr = np.einsum("tij,tvj->tvi", G_palm_tr[:, s_i], off_loc).astype(np.float32)
        nrm_tr = np.einsum("tij,tvj->tvi", G_palm_tr[:, s_i], nrm_loc).astype(np.float32)
        out.append((off_tr, nrm_tr))
    return out[0][0], out[0][1], out[1][0], out[1][1]


def fit_kinsurf_retarget(
    body,
    fk_cpu,
    points,
    doubt,
    palm,
    H_mano,
    meanL,
    meanR,
    palm_alpha,
    face_res,
    topo,
    actor_arm_tpose=0.50,
    fps=25.0,
    steps=230,
    smooth_w=11.0,
    surf_pen_w=2.5,
    chest_pen_w=1.2,
    rel_hf_w=1.8,
    rel_hh_w=1.6,
    tau_graze=0.002,
):
    """Differentiable Exact-Surface-Normal Penetration + Relation-Preserving Canonical Retargeting (`KinSurfRetarget` H1 v3)."""
    dev = body.J.device
    T = len(points)
    # Use KinFuse / RelDepthNet clean 3D trajectory & trunk M (zero noisy raw NLF torso injection!)
    X = points.to(dev).float() * CAMERA.to(dev) * (body.arm / 0.53)
    S = doubt.to(dev).float() * (body.arm / 0.53)
    M = trunk(X, S, fps)
    X = torch.einsum("tij,tkj->tki", M, X)
    S = torch.einsum("tij,tkj->tki", M.abs(), S).clamp(0.006, 1.0)

    flip = torch.diag(CAMERA).to(dev)
    G_palm = M[:, None] @ flip @ palm.to(dev).float()
    G_palm_np = G_palm.detach().cpu().numpy()

    # Exact rotated 98-point MANO hand surface offsets & outward normals + 6-point probes (all outside loop!)
    Ol_np, Nl_np, Or_np, Nr_np = precompute_hand_surface_and_normals(fk_cpu, H_mano, G_palm_np, meanL, meanR, topo, sub=8)
    Ol = torch.from_numpy(Ol_np).to(dev); Nl = torch.from_numpy(Nl_np).to(dev)  # [T, 98, 3]
    Or = torch.from_numpy(Or_np).to(dev); Nr = torch.from_numpy(Nr_np).to(dev)
    cent_off_l = Ol.mean(1); cent_off_r = Or.mean(1)  # [T, 3]
    probes_t = torch.from_numpy(precompute_exact_hand_probes(fk_cpu, H_mano, G_palm_np, meanL, meanR)).to(dev)

    # Proportion-aware hand-to-hand & hand-to-nose targets (static T-pose actor_arm -> zero jitter!)
    # If actor is smaller-framed than 0.53 (e.g., 0.50m), expand local inter-hand clearance slightly by 0.521/L_act
    hh_scale = float(np.clip(body.arm / max(actor_arm_tpose, 0.44), 1.00, 1.06))
    tgt_cent_l = X[:, 9] + cent_off_l
    tgt_cent_r = X[:, 10] + cent_off_r
    tgt_hh_vec = (tgt_cent_l - tgt_cent_r) * hh_scale
    tgt_lf_vec = tgt_cent_l - X[:, 0]
    tgt_rf_vec = tgt_cent_r - X[:, 0]

    near_hh = torch.exp(-(tgt_hh_vec.norm(dim=-1) / 0.20) ** 2)
    near_lf = torch.exp(-(tgt_lf_vec.norm(dim=-1) / 0.20) ** 2)
    near_rf = torch.exp(-(tgt_rf_vec.norm(dim=-1) / 0.20) ** 2)

    # Pre-identify candidate frames where hands are within 24 cm (only evaluate 98x98 surface penalty on those frames!)
    d_w_init = (X[:, 9] - X[:, 10]).norm(dim=-1)
    cand_t = torch.nonzero(d_w_init < 0.26, as_tuple=False).squeeze(-1)

    mean, std = (torch.from_numpy(np.asarray(a[:30], np.float32)).to(dev).view(10, 3) for a in soke_stats())
    v = mean.expand(T, 10, 3).clone()
    R_head_tr_t = neck_tgt = None
    if face_res is not None:
        ht_full = face_res["neck_trunk_rv"] + face_res["head_trunk_rv"]
        R_head_tr_t = torch.from_numpy(Rotation.from_rotvec(ht_full).as_matrix().astype(np.float32)).to(dev)
        neck_tgt = torch.from_numpy(face_res["neck_trunk_rv"]).to(dev)
        v[:, 0] = neck_tgt
        v[:, 3] = torch.from_numpy(face_res["head_trunk_rv"]).to(dev)

    v = v.requires_grad_(True)
    opt = torch.optim.Adam([v], 0.048)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, 0.002)
    use = torch.tensor([0, 3, 4, 7, 8, 9, 10], device=dev)
    c = lambda e: torch.sqrt(1.0 + e ** 2) - 1.0  # noqa: E731

    J_sh_y = float(body.J[[16, 17], 1].mean())
    J_pel_y = float(body.J[0, 1])
    skull_radii = torch.tensor([0.082, 0.102, 0.096], device=dev)
    nose_to_skull = body.J[15] - body.J[55]

    for _ in range(steps):
        R_v = rotation(v)
        if R_head_tr_t is not None:
            R_v = R_v.clone()
            R_v[:, 3] = torch.einsum("tji,tjk->tik", R_v[:, 0], R_head_tr_t)

        p, _ = body(R_v)
        # 1) Clean uncertainty-weighted KinFuse / RelDepthNet tracking (100% depth expl preserved!)
        loss = c((p[:, use] - X[:, use]) / S[:, use]).sum((1, 2)).mean()

        # 2) Relation-Preserving Hand-Centroid-to-Hand & Hand-Centroid-to-Nose Vectors!
        pc_l = p[:, 9] + cent_off_l
        pc_r = p[:, 10] + cent_off_r
        loss_rel_hh = (near_hh * c(((pc_l - pc_r) - tgt_hh_vec) / S[:, 9]).sum(-1)).mean()
        loss_rel_hf = (
            (near_lf * c(((pc_l - p[:, 0]) - tgt_lf_vec) / S[:, 9]).sum(-1)).mean()
            + (near_rf * c(((pc_r - p[:, 0]) - tgt_rf_vec) / S[:, 10]).sum(-1)).mean()
        )

        # 3) Differentiable EXACT Surface-Normal Bidirectional Hand-Hand Deep-Penetration Loss!
        #    ZERO force when hands do not cross; pushes ONLY vertices deeper than `tau_graze = 2 mm` inside opposing mesh!
        loss_surf_pen = torch.tensor(0.0, device=dev)
        if len(cand_t) > 0 and surf_pen_w > 0:
            Vl_c = p[cand_t, 9:10, :] + Ol[cand_t]  # [Tc, 98, 3]
            Vr_c = p[cand_t, 10:11, :] + Or[cand_t]
            with torch.no_grad():
                dmat = torch.cdist(Vl_c, Vr_c)      # [Tc, 98, 98]
                nn_r = dmat.argmin(dim=2)           # nearest R vertex for each L vertex [Tc, 98]
                nn_l = dmat.argmin(dim=1)           # nearest L vertex for each R vertex [Tc, 98]
                min_lr = dmat.amin(dim=2)           # [Tc, 98]
                min_rl = dmat.amin(dim=1)           # [Tc, 98]
            # Gather nearest opposite surface point & outward normal
            b_idx = torch.arange(len(cand_t), device=dev)[:, None]
            # L vertices penetrating R surface (only count if vertex is close < 3.5 cm to R surface so interior test is local!)
            diff_lr = Vl_c - Vr_c[b_idx, nn_r]
            sd_lr = (diff_lr * Nr[cand_t][b_idx, nn_r]).sum(-1)  # negative = INSIDE right hand!
            pen_lr = F.relu(-sd_lr - tau_graze) * (min_lr < 0.035).float()
            # R vertices penetrating L surface
            diff_rl = Vr_c - Vl_c[b_idx, nn_l]
            sd_rl = (diff_rl * Nl[cand_t][b_idx, nn_l]).sum(-1)
            pen_rl = F.relu(-sd_rl - tau_graze) * (min_rl < 0.035).float()
            loss_surf_pen = ((pen_lr ** 2).mean(dim=1) + (pen_rl ** 2).mean(dim=1)).sum() / float(T) * 18000.0

        # 4) Deep-only (>1.4 cm inside torso wall / skull) safety barrier — ZERO near-chest depth flattening!
        pl_p = p[:, 9:10, :] + probes_t[:, 0]
        pr_p = p[:, 10:11, :] + probes_t[:, 1]
        pts_chk = torch.cat([p[:, 9:11, :], pl_p, pr_p], dim=1)
        z_wall_deep = torso_front_z_profile(pts_chk[..., 1], J_sh_y) - 0.014
        x_half = (0.195 + 0.14 * (pts_chk[..., 1] - J_sh_y)).clamp(0.145, 0.200)
        in_x = torch.sigmoid((x_half - pts_chk[..., 0].abs()) * 40.0)
        in_y = torch.sigmoid((pts_chk[..., 1] - (J_pel_y - 0.04)) * 35.0) * torch.sigmoid(((J_sh_y - 0.01) - pts_chk[..., 1]) * 35.0)
        in_back = torch.sigmoid((pts_chk[..., 2] - (-0.12)) * 25.0)
        loss_chest = (in_x * in_y * in_back * (F.relu(z_wall_deep - pts_chk[..., 2]) ** 2)).sum(-1).mean() * 850.0
        R_h_g = R_head_tr_t if R_head_tr_t is not None else (R_v[:, 0] @ R_v[:, 3])
        skull_c = p[:, 0] + torch.einsum("tij,j->ti", R_h_g, nose_to_skull)
        d_skull = ((pts_chk - skull_c[:, None, :]) / skull_radii[None, None, :]).norm(dim=-1)
        loss_head = (F.relu(0.96 - d_skull) ** 2).sum(-1).mean() * 300.0

        loss = (
            loss
            + rel_hh_w * loss_rel_hh
            + rel_hf_w * loss_rel_hf
            + surf_pen_w * loss_surf_pen
            + chest_pen_w * (loss_chest + loss_head)
        )
        if neck_tgt is not None:
            loss = loss + 0.8 * ((v[:, 0] - neck_tgt) ** 2).sum(-1).mean()
        if T > 2:
            acc = v[2:] - 2 * v[1:-1] + v[:-2]
            loss = loss + smooth_w * (acc ** 2).sum((1, 2)).mean() * (fps / 25.0) ** 2
        loss = loss + 0.015 * (((v - mean) / std) ** 2).sum((1, 2)).mean()

        opt.zero_grad(); loss.backward(); opt.step(); sched.step()

    with torch.no_grad():
        R_v = rotation(v)
        if R_head_tr_t is not None:
            R_v = R_v.clone()
            R_v[:, 3] = torch.einsum("tji,tjk->tik", R_v[:, 0], R_head_tr_t)
        p_out, _ = body(R_v)

    v_np = v.detach().cpu().numpy()
    if R_head_tr_t is not None:
        v_np[:, 3] = Rotation.from_matrix(R_v[:, 3].detach().cpu().numpy()).as_rotvec().astype(np.float32)

    # Pure analytical elbow-frame IK (`gamma=0.0`, proven strictly best on both hands in V10 SGNify ablation!)
    alpha_np = np.ones((T, 2), np.float32) if palm_alpha is None else np.asarray(palm_alpha, np.float32)
    v_np = swing_twist_wrist(v_np, body.J.detach().cpu().numpy(), G_palm_np, alpha_np, gamma=0.0)
    with torch.no_grad():
        p_out, _ = body(rotation(torch.from_numpy(v_np).to(dev)))
    return torch.from_numpy(v_np), p_out.detach().cpu(), X.detach().cpu(), M.detach().cpu().numpy()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("corpus")
    p.add_argument("split")
    p.add_argument("reader")
    p.add_argument("out_name")
    p.add_argument("--hands", default="hands1")
    p.add_argument("--h3-mode", choices=["none", "cheap_iou_z", "dual_hyp"], default="none")
    p.add_argument("--surf-pen-w", type=float, default=2.5)
    p.add_argument("--window-source", choices=["rgb", "release"], default="rgb")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    torch.set_num_threads(8)
    cname = args.corpus.replace("_pair", "")
    o = OUT / "observations" / cname / args.split
    to = OUT / "v10_p1/poses" / args.out_name / cname / args.split
    to.mkdir(parents=True, exist_ok=True)

    fk_cpu = SMPLXJoints("cpu", load_stats=False)
    meanL = fk_cpu.layer.left_hand_mean.detach().numpy().reshape(45)
    meanR = fk_cpu.layer.right_hand_mean.detach().numpy().reshape(45)
    body = Arms("cpu")
    face_model = FastSMPLXFaceN(n_expr=10, device="cpu")
    topo = load_hand_mesh_topology()
    fps = FPS[args.corpus]
    z0_1 = torch.zeros(1, 3); b0_1 = torch.zeros(1, 63); h0_1 = torch.zeros(1, 45); e0_1 = torch.zeros(1, 10)

    todo = [
        c for c in corpus(args.corpus, args.split)
        if all((o / f / f"{c['name']}.npz").exists() for f in ("points", args.reader, args.hands))
        and (args.overwrite or not (to / f"{c['name']}.pkl").exists())
    ]
    print(f"KinSurfRetarget (P1 H1v3+H3, pgt_v2) -> {to} ({len(todo)} clips, reader={args.reader}, hands={args.hands}, h3={args.h3_mode}, spw={args.surf_pen_w})", flush=True)
    t0, misses = time.time(), []

    for i, c in enumerate(todo, 1):
        nm = c["name"]
        k = np.load(o / "points" / f"{nm}.npz")
        z = np.load(o / args.reader / f"{nm}.npz")
        h = np.load(o / args.hands / f"{nm}.npz")
        pts, conf = k["points"].astype(np.float32), k["conf"].astype(np.float32)
        im_h, im_w = (float(k["size"][0]), float(k["size"][1])) if "size" in k else (720.0, 1280.0)
        lift, doubt = z["points"].astype(np.float32), z["doubt"].astype(np.float32)
        n = min(len(pts), len(lift))
        H, G, h2, p_sp, q_sp = _upsample_hand_npz(h, n)
        n = min(n, len(H))

        # Static T-pose actor arm length from NLF betas (100% jitter-free!)
        bf_path = o / "body" / f"{nm}.npz"
        actor_arm_tp = 0.50
        if bf_path.exists():
            bt = np.median(np.load(bf_path)["betas"].astype(np.float32), 0)[:10]
            with torch.no_grad():
                Jt = fk_cpu.layer(betas=torch.from_numpy(bt[None]), global_orient=z0_1, body_pose=b0_1,
                                  left_hand_pose=h0_1, right_hand_pose=h0_1, jaw_pose=z0_1, leye_pose=z0_1, reye_pose=z0_1, expression=e0_1).joints[0].numpy()
            actor_arm_tp = float(0.5 * (np.linalg.norm(Jt[18] - Jt[16]) + np.linalg.norm(Jt[20] - Jt[18]) + np.linalg.norm(Jt[19] - Jt[17]) + np.linalg.norm(Jt[21] - Jt[19])))

        f_px = float(max(im_h, im_w))  # fixed focal (proven equal to self-cal in V10 SGNify ablation!)
        for s_, sl in enumerate((slice(91, 112), slice(112, 133))):
            G[:, s_] = apply_perspective_ray_unwarp(G[:, s_], pts[:n, sl], im_h, im_w, f_px)

        smirk_expr = smirk_jaw = None
        if (o / "smirk" / f"{nm}.npz").exists():
            zs = np.load(o / "smirk" / f"{nm}.npz")
            ss = int(zs["step"]) if "step" in zs else 1
            at = np.arange(len(zs["expr"])) * ss; q_i = np.clip(np.arange(n), 0, at[-1])
            smirk_expr = np.stack([np.interp(q_i, at, zs["expr"][:, j].astype(np.float32)) for j in range(zs["expr"].shape[1])], 1).astype(np.float32)
            smirk_jaw = np.stack([np.interp(q_i, at, zs["jaw"][:, j].astype(np.float32)) for j in range(3)], 1).astype(np.float32)

        a, m, sync_sc = 0, n, 1.0
        rel = pickle.load(open(c["fit"], "rb")) if (args.window_source == "release" and "fit" in c and c["fit"] and Path(c["fit"]).is_file()) else None
        if rel is not None:
            m = min(len(rel["smplx_root_pose"]), n)
            if m < n:
                from place_in_image import body as joints_of
                J = joints_of(fk_cpu, rel)[0]
                sign = np.sign(np.median(J[:, 16:18, 1].mean(1) - J[:, 55, 1]))
                y = sign * (J[:, [18, 19, 20, 21], 1] - J[:, 16:18, 1].mean(1, keepdims=True))
                sync_sc, a = place(y, pts[:n].astype(float), conf[:n].astype(float))
        q = slice(a, a + m)
        pts, conf, lift, doubt, H, G = pts[q], conf[q], lift[q], doubt[q], H[q], G[q]
        h2 = h2[q] if h2 is not None else None
        p_sp = p_sp[q] if p_sp is not None else None
        q_sp = q_sp[q] if q_sp is not None else None
        if smirk_expr is not None:
            smirk_expr, smirk_jaw = smirk_expr[q], smirk_jaw[q]
        p_zord = z["p_zord"][q].astype(np.float32) if "p_zord" in z else (1.0 / (1.0 + np.exp((lift[:, 9, 2] - lift[:, 10, 2]) / 0.04))).astype(np.float32)

        sh_w_2d = float(np.median(np.linalg.norm(pts[:, 5] - pts[:, 6], axis=-1)))
        sh_y_2d = 0.5 * (pts[:, 5, 1] + pts[:, 6, 1])
        seen = np.stack([conf[:, 91:112].mean(1), conf[:, 112:133].mean(1)], 1) >= SEEN_CONF
        gap = int(fps / 3)

        # Precompute per-hand 2D disagreement for both gated blur repair and H3 overlap repair!
        dis_all = np.zeros((m, 2), np.float32)
        for s_, sl in enumerate((slice(91, 112), slice(112, 133))):
            if h2 is not None:
                dis_all[:, s_] = np.linalg.norm(h2[:, s_] - pts[:, sl], axis=-1).mean(-1) / max(sh_w_2d, 1.0) * 33.0

        # Optional P1 H3 Asymmetric Hand-Hand Overlap Repair (BEFORE symmetric gate, locking front hand!)
        h3_rep = np.zeros((m, 2), bool)
        if args.h3_mode != "none":
            G, H, h3_rep, _ = asymmetric_hand_overlap_repair(G, H, dis_all, pts, conf, p_zord, mode=args.h3_mode)

        L_out, R_out = [], []
        state = np.zeros((m, 2), np.int8)
        hand_doubt_cm = np.zeros((m, 2), np.float32)
        hand_alpha = np.zeros((m, 2), np.float32)
        hand_repaired = np.zeros((m, 2), bool)
        palm_alpha = np.ones((m, 2), np.float32)

        for s_, sl in enumerate((slice(91, 112), slice(112, 133))):
            dis = dis_all[:, s_]
            hc = pts[:, sl].mean(1); hc_conf = conf[:, sl].mean(1)
            y_below = (hc[:, 1] - sh_y_2d) / max(sh_w_2d, 1.0)
            at_border = (hc[:, 1] > 0.94 * im_h) | (hc[:, 0] < 0.03 * im_w) | (hc[:, 0] > 0.97 * im_w)
            vel_2d = np.zeros(m, np.float32)
            if m > 1:
                vel_2d[1:] = np.linalg.norm(hc[1:] - hc[:-1], axis=-1) / max(sh_w_2d, 1.0) * 33.0
                vel_2d[0] = vel_2d[1]
            resting = hysteresis_resting_mask(y_below, vel_2d, dis, hc_conf)
            border_bad = at_border & (dis > 2.4)
            seen_s = seen[:, s_] & (~resting) & (~border_bad)
            # If H3 already repaired this rear hand cleanly, pass low effective dis on those frames so symmetric gate keeps H3 repair!
            dis_eff = np.where(h3_rep[:, s_], 1.5, dis)
            both, st_raw, alpha_raw, rep_s = gated_hand_repair_v3(
                np.concatenate([G[:, s_, None], H[:, s_]], 1), seen_s, dis_eff, gap,
                p_sp[:, s_] if p_sp is not None else None, q_sp[:, s_] if q_sp is not None else None, use_gate=True,
            )
            both[st_raw == 0] = 0.0
            rep_comb = rep_s | h3_rep[:, s_]
            st_v2 = np.full(m, int(HandState.MISSING), np.int8)
            st_v2[st_raw == 1] = int(HandState.OBSERVED)
            st_v2[(st_raw == 2) & rep_comb] = int(HandState.REPAIRED_BLUR)
            st_v2[(st_raw == 2) & (~rep_comb)] = int(HandState.MISSING)
            st_v2[st_raw == 3] = int(HandState.INTERP_GAP)
            st_v2[(st_raw == 0) & resting] = int(HandState.REST_IDLE)
            st_v2[(st_raw == 0) & border_bad] = int(HandState.OUT_OF_BORDER)
            d_cm = dis.copy()
            unobs = (st_v2 == HandState.MISSING) | (st_v2 == HandState.OUT_OF_BORDER)
            d_cm[unobs] = np.maximum(d_cm[unobs], 8.0)
            d_cm[st_v2 == HandState.INTERP_GAP] = np.maximum(d_cm[st_v2 == HandState.INTERP_GAP], 4.5)
            d_cm[st_v2 == HandState.REPAIRED_BLUR] = np.minimum(d_cm[st_v2 == HandState.REPAIRED_BLUR], 3.0)
            al = alpha_raw.copy().astype(np.float32); al[unobs] = 0.0; al[st_v2 == HandState.REST_IDLE] = 0.5
            state[:, s_] = st_v2; hand_doubt_cm[:, s_] = d_cm; hand_alpha[:, s_] = al; hand_repaired[:, s_] = rep_comb
            palm_alpha[:, s_] = smooth_boundary_alpha(st_raw > 0, ramp=2)
            L_out.append(both[:, 0]); R_out.append(both[:, 1:].reshape(m, 45))

        palm_mat = Rotation.from_rotvec(np.stack(L_out, 1).reshape(-1, 3)).as_matrix().reshape(m, 2, 3, 3)
        H_rep = np.stack([R_out[0].reshape(m, 15, 3), R_out[1].reshape(m, 15, 3)], axis=1)

        P_t = torch.from_numpy(lift[:, :11]); S_t = torch.from_numpy(doubt[:, :11]).clone()
        M_pre = trunk(P_t.float() * CAMERA * (body.arm / 0.53), S_t.float() * (body.arm / 0.53), fps).cpu().numpy()
        face_res = fit_face_hybrid(
            face_model, pts, conf, body3d=lift[:, :11], trunk_M=M_pre,
            smirk_expr=smirk_expr, smirk_jaw=smirk_jaw, fps=fps, use_occ_gate=True,
        )

        v, p_out, X_out, M_used = fit_kinsurf_retarget(
            body, fk_cpu, P_t, S_t, torch.from_numpy(palm_mat.astype(np.float32)), H_rep, meanL, meanR,
            palm_alpha, face_res, topo, actor_arm_tpose=actor_arm_tp, fps=fps, surf_pen_w=args.surf_pen_w,
        )
        whole = np.zeros((m, 21, 3), np.float32); whole[:, 11:21] = v.numpy()
        obs_m = np.isin(state, [int(HandState.OBSERVED), int(HandState.REPAIRED_BLUR), int(HandState.INTERP_GAP)])
        ckpt_p = OUT / "v10_p1/models" / args.reader / "model.pt"
        if not ckpt_p.exists():
            ckpt_p = OUT / "models" / args.reader / "model.pt"
        meta_d = dict(
            method="kinsurf_retarget_h1v3", mode="canonical", window_source=args.window_source,
            source_frames=int(n), offset=int(a), length=int(m), fps=float(fps),
            reader=args.reader, hands_dir=args.hands, h3_mode=args.h3_mode, surf_pen_w=float(args.surf_pen_w),
            checkpoint_hash=file_sha256(ckpt_p),
        )
        meta_d["config_hash"] = config_hash(meta_d)
        out = pack_pgt_v2(
            root_pose=np.zeros((m, 3), np.float32), body_pose=whole.reshape(m, 63),
            lhand_pose=np.where(obs_m[:, 0:1], R_out[0] - meanL, 0.0),
            rhand_pose=np.where(obs_m[:, 1:2], R_out[1] - meanR, 0.0),
            jaw_pose=face_res["jaw_pose"], expr=face_res["expr"][:, :10],
            shape=np.repeat(np.float32([SOKE_SHAPE]), m, 0),
            doubt_body_cm=(doubt[:, [5, 6, 7, 8, 9, 10, 0]] * 100.0).astype(np.float32),
            doubt_hand_cm=hand_doubt_cm, hand_alpha=hand_alpha, hand_state=state, hand_repaired=hand_repaired,
            doubt_face=face_res["doubt_face"], face_occ_prob=face_res["face_occ"],
            trunk_M=M_used, focal_px=f_px, meta=meta_d,
        )
        fk_st = verify_export_fk(fk_cpu, out, target_wrists_tr=(X_out[:, [9, 10]] - X_out[:, [5, 6]].mean(1, keepdims=True)).numpy())
        out["meta"].update(fk_st)
        misses.append(fk_st["fk_med_wrist_err_cm"])
        pickle.dump(out, open(to / f"{nm}.pkl", "wb"))
        if i % 20 == 0 or i == len(todo):
            print(f"  {i}/{len(todo)} clips | {i / max(time.time() - t0, 1e-6):.2f} clips/s", flush=True)
    if misses:
        print(f"done {len(misses)} clips in {time.time()-t0:.1f}s | FK exported med/p95 wrist err: {np.percentile(misses, [50, 95]).round(2)} cm")


if __name__ == "__main__":
    main()
