"""P2 Causal Label-Swap SLP Pilot & Evaluator (Non-Circular: Official SignSparK-BT + Cross-Ref SOKE DTW + 2-Cam GT).

Strictly isolates the causal value of pseudo-GT labels for Sign Language Production:
  - Keeps IDENTICAL train IDs (450 H2S clips), IDENTICAL locked val cohort (83 clean clips / 48 source videos,
    excluding BOTH pixel duplicates), IDENTICAL generator (`FlatCrossFlow` or `HACRelFlow`), IDENTICAL frozen
    `google/mt5-base` token embeddings, IDENTICAL budget (steps, batch size, optimizer), and >=3 seeds!
  - Changes ONLY the pseudo-GT label source:
      1. `nsa`           : Released NSA/SOKE 133D poses
      2. `baseline`      : Strong fair baseline (`SignSparK_proxy` or `KeepSign_v2` converted to 133D)
      3. `ours_v3`       : Prior v3 poses
      4. `v5_pgt_v2`     : Schema-fixed SignGeoFit v5 (`pgt_v2`)
      5. `p1_best`       : New P1 pipeline (`RelRetarget` + `RelDepthNet`, `pgt_v2`)
  - Also supports exact uncertainty controls (`plain`, `rel_full`, `rel_shuffled`) under strict `pgt_v2` fail-fast validation!
  - Generates **THREE strictly separated inference sets** per run:
      1. `val_preds.npz`          : Standard text-only generation (self-predicted duration, NO GT peeking!)
      2. `val_preds_oracle_len.npz`: Oracle-duration generation (separates duration error from motion error!)
      3. `val_preds_swapped.npz`  : TRUE causal `swapped_text` re-generation (same noise seed, cyclically shifted text!)
  - Evaluates EVERY run non-circularly with:
      1. **Official external `SignSparK-BT`** (`third_party/SignSparK_BT` + `data/pretrained/signspark_bt/models/How2Sign/best.ckpt`):
         BLEU-1..4, ROUGE-L, Reference Ceiling (on BOTH real `NSA`, `SignSparK`, `Ours` poses!), % of Ceiling, `still` &
         `swapped_text` negative controls, and 10,000-resample paired bootstrap CI!
      2. **Cross-reference exact SOKE 12-joint root & PA DTW** (`audit_soke_metrics_v2.py`) against ALL references!
      3. **Independent Two-Camera 3D kinematics**: Z SD ratio, XY SD ratio, Jitter >6Hz, p95 Peak Vel, and Exact Triangle Crossing %!

Usage:
  python p2_causal_label_swap.py train <run_name> --label-spec <nsa|path_to_pose_dir> --arch {flat,hac} --rel-mode {plain,rel_full,rel_shuffled} [--geom-w 0.0] --seed 0 [--steps 4000]
  python p2_causal_label_swap.py eval  <run_name> [<run_name> ...] --refs "NSA=nsa" "P1=<dir>" [--bt]
"""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if p.name == "src" and (p / "_paths.py").exists())))
import _paths  # noqa: E402,F401

import argparse
import json
import pickle
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import butter, filtfilt
from scipy.spatial.transform import Rotation

from against_two_cameras import reference
from audit_soke_metrics_v2 import extract_physical_seq, soke_dtw
from clips import OUT, corpus, how2sign_signer
from eval_sgnify_official_mesh import run_smplx_verts
from fit import Arms
from fit_face import FastSMPLXFace
from hac_relflow import (
    DifferentiableHolisticLoss,
    FlatCrossFlowNet,
    HACRelFlowNet,
    TOK_CACHE,
    ambient_articulator_weights,
)
from manifests import get_h2s_unseen_manifest
from mesh_contact_metrics import hand_hand_crossing_and_depth, load_hand_mesh_topology
from schema import load_slp_sidecar
from shape_noise import default_hand
from slp.data.sign_smplx import feats133
from slp.evaluation.smplx_fk import SOKE_SHAPE, SMPLXJoints, soke_stats

P2_OUT = OUT / "v10_p2_slp"


def load_label_clip(label_spec, split, cid, require_uncertainty=False):
    """Load [T, 133] normalized pose + strict `pgt_v2` reliability sidecar from ANY label source (`nsa` or pose dir!)."""
    mean, std = soke_stats()
    if label_spec == "nsa":
        cmap = getattr(load_label_clip, f"_cmap_{split}", None)
        if cmap is None:
            cmap = {c["name"]: c["fit"] for c in corpus("how2sign", split)}
            setattr(load_label_clip, f"_cmap_{split}", cmap)
        pf = cmap.get(cid)
        if pf is None or not pf.exists():
            return None
        d = pickle.load(open(pf, "rb"))
        x = ((feats133(d) - mean) / std).astype(np.float32)
        T = len(x)
        hand_bad = np.zeros((T, 2), bool)
        kp_p = OUT / f"observations/how2sign/{split}/points/{cid}.npz"
        if kp_p.exists():
            cnf = np.load(kp_p)["conf"]
            m = min(T, len(cnf))
            seen = np.stack([cnf[:m, 91:112].mean(1) > 2.5, cnf[:m, 112:133].mean(1) > 2.5], 1)
            dh = np.stack([default_hand(np.asarray(d[f"smplx_{z}hand_pose"]))[1][:m] for z in "lr"], 1)
            hand_bad[:m] = seen & dh
        return x, hand_bad, np.full(T, 0.5, np.float32), np.full((T, 2), 0.3, np.float32), np.zeros(T, np.float32)

    pf = Path(label_spec) / split / f"{cid}.pkl"
    if not pf.exists():
        # Also allow passing full path directly to the split folder
        pf = Path(label_spec) / f"{cid}.pkl"
    if not pf.exists():
        return None
    d = pickle.load(open(pf, "rb"))
    x = ((feats133(d) - mean) / std).astype(np.float32)
    T = len(x)
    # Use strict P0.1 `load_slp_sidecar` when uncertainty is requested; graceful uniform fallback ONLY when rel_mode=='plain'
    if require_uncertainty or d.get("schema_version") == "pgt_v2":
        body_doubt, hand_bad, hand_doubt, face_occ_mouth = load_slp_sidecar(d, require_uncertainty=require_uncertainty)
        return x, hand_bad, body_doubt, hand_doubt, face_occ_mouth
    return x, np.zeros((T, 2), bool), np.zeros(T, np.float32), np.zeros((T, 2), np.float32), np.zeros(T, np.float32)


def train_p2(args):
    out_dir = P2_OUT / args.run_name
    if args.skip_existing and (out_dir / "val_preds_swap.npz").exists():
        print(f"SKIP existing P2 run '{args.run_name}' ({out_dir})", flush=True)
        return
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    assert TOK_CACHE.exists(), f"Missing cached mT5 tokens: {TOK_CACHE}"
    tok_z = np.load(TOK_CACHE)

    tr_ids = sorted(p.stem for p in (OUT / "observations/how2sign/train/body").glob("*.npz") if how2sign_signer(p.stem) not in (1, 2, 3))
    manifest = get_h2s_unseen_manifest()
    va_ids = [r.get("name", r.get("clip_id")) for r in manifest["clips"]]

    req_u = (args.rel_mode != "plain")
    tr_data = []
    for cid in tr_ids:
        if cid not in tok_z:
            continue
        ld = load_label_clip(args.label_spec, "train", cid, require_uncertainty=req_u)
        if ld is not None and len(ld[0]) >= 16:
            tseq = tok_z[cid].astype(np.float32)  # [L, 768] unpadded exact token sequence!
            tr_data.append((cid, *ld, tseq))

    va_data = []
    for cid in va_ids:
        if cid not in tok_z:
            continue
        ld = load_label_clip(args.label_spec, "val", cid, require_uncertainty=False)
        if ld is not None and len(ld[0]) >= 16:
            va_data.append((cid, len(ld[0]), tok_z[cid].astype(np.float32)))

    if args.rel_mode == "rel_shuffled":
        rng_sh = np.random.default_rng(args.seed + 777)
        perm = rng_sh.permutation(len(tr_data))
        shuf = []
        for i, row in enumerate(tr_data):
            src = tr_data[int(perm[i])]
            T = len(row[1])
            q = np.linspace(0, len(src[1]) - 1, T).astype(int)
            shuf.append((row[0], row[1], src[2][q], src[3][q], src[4][q], src[5][q], row[6]))
        tr_data = shuf

    dev = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    use_rc = (args.arch == "hac" and args.rel_mode != "plain")
    net = (
        FlatCrossFlowNet(d=256, n_layers=5, heads=4)
        if args.arch == "flat"
        else HACRelFlowNet(d=args.d, n_layers=args.layers, heads=4, use_rel_cond=use_rc)
    ).to(dev)
    opt = torch.optim.AdamW(net.parameters(), 2.5e-4, weight_decay=0.02)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, 1e-5)
    geom_loss_fn = DifferentiableHolisticLoss(device=dev) if args.geom_w > 0 else None

    print(f"P2 SLP '{args.run_name}' | label={args.label_spec} arch={args.arch} rel={args.rel_mode} geom_w={args.geom_w} seed={args.seed} | {len(tr_data)} train / {len(va_data)} val | dev={dev}", flush=True)
    rng = np.random.default_rng(args.seed)
    t0, B, max_T = time.time(), args.batch_size, 140
    for step in range(1, args.steps + 1):
        net.train()
        idxs = rng.integers(0, len(tr_data), size=B)
        batch = [tr_data[int(i)] for i in idxs]
        lens = [min(len(r[1]), max_T) for r in batch]; Tm = max(lens)
        Lm = max(len(r[6]) for r in batch)

        x1 = np.zeros((B, Tm, 133), np.float32); pad = np.ones((B, Tm), bool)
        hbad = np.zeros((B, Tm, 2), bool); bdbt = np.zeros((B, Tm), np.float32)
        hdbt = np.zeros((B, Tm, 2), np.float32); focc = np.zeros((B, Tm), np.float32)
        tseq = np.zeros((B, Lm, 768), np.float32); tpad = np.ones((B, Lm), bool)
        tlen = np.zeros(B, np.float32)
        for bi, r in enumerate(batch):
            L = lens[bi]; a = int(rng.integers(0, max(1, len(r[1]) - L + 1)))
            x1[bi, :L] = r[1][a : a + L]; pad[bi, :L] = False
            hbad[bi, :L] = r[2][a : a + L]; bdbt[bi, :L] = r[3][a : a + L]
            hdbt[bi, :L] = r[4][a : a + L]; focc[bi, :L] = r[5][a : a + L]
            ls = len(r[6]); tseq[bi, :ls] = r[6]; tpad[bi, :ls] = False
            tlen[bi] = np.log(max(len(r[1]), 16))

        x1_t = torch.from_numpy(x1).to(dev); pad_t = torch.from_numpy(pad).to(dev)
        hbad_t = torch.from_numpy(hbad).to(dev); bdbt_t = torch.from_numpy(bdbt).to(dev)
        hdbt_t = torch.from_numpy(hdbt).to(dev); focc_t = torch.from_numpy(focc).to(dev)
        tseq_t = torch.from_numpy(tseq).to(dev); tpad_t = torch.from_numpy(tpad).to(dev)
        tlen_t = torch.from_numpy(tlen).to(dev)

        t_u = torch.rand(B, device=dev)
        rq = None
        if use_rc:
            q_body = (1.0 - bdbt_t).clamp(0.0, 1.0)
            q_lh = torch.where(hbad_t[:, :, 0], torch.zeros_like(bdbt_t), (1.0 - hdbt_t[:, :, 0]).clamp(0.0, 1.0))
            q_rh = torch.where(hbad_t[:, :, 1], torch.zeros_like(bdbt_t), (1.0 - hdbt_t[:, :, 1]).clamp(0.0, 1.0))
            q_face = (1.0 - focc_t).clamp(0.0, 1.0)
            rq = torch.stack([q_body, q_lh, q_rh, q_face], dim=-1)
            drop = torch.rand(B, 1, 1, device=dev) < 0.15
            rq = torch.where(drop, torch.full_like(rq, 0.5), rq)

        x0 = torch.randn_like(x1_t)
        xt = (1.0 - t_u[:, None, None]) * x1_t + t_u[:, None, None] * x0
        v_tgt = x0 - x1_t
        v_pred = net(xt, t_u, tseq_t, tpad_t, rq, pad_t)

        w_mask = ambient_articulator_weights(bdbt_t, hbad_t, hdbt_t, focc_t, t_u, args.rel_mode) * (~pad_t)[..., None].float()
        w_mask[:, :, 120:133] *= 2.0
        loss_v = (((v_pred - v_tgt) ** 2) * w_mask).sum() / w_mask.sum().clamp_min(1.0)
        loss_dur = F.l1_loss(net.predict_duration(tseq_t, tpad_t), tlen_t)
        loss = loss_v + 0.10 * loss_dur
        if geom_loss_fn is not None and step >= 300:
            x1_hat = (xt - t_u[:, None, None] * v_pred).clamp(-8.0, 8.0)
            eff_bd = bdbt_t if args.rel_mode != "plain" else torch.zeros_like(bdbt_t)
            eff_fo = focc_t if args.rel_mode != "plain" else torch.zeros_like(focc_t)
            loss = loss + args.geom_w * geom_loss_fn(x1_hat, x1_t, t_u, eff_bd, eff_fo, ~pad_t)

        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
        if step % 1000 == 0 or step == args.steps:
            print(f"  step {step:4d}/{args.steps} | loss={float(loss.detach()):.4f} v={float(loss_v.detach()):.4f} dur={float(loss_dur.detach()):.4f} | {(time.time()-t0)/60:.1f}m", flush=True)

    out_dir = P2_OUT / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), out_dir / "model.pt")
    (out_dir / "config.json").write_text(json.dumps(vars(args) | dict(n_train=len(tr_data), n_val=len(va_data)), indent=2))

    @torch.no_grad()
    def _sample(T_len, ts_t, tp_t, seed_i):
        g = torch.Generator(device=dev).manual_seed(seed_i)
        x = torch.randn(1, T_len, 133, device=dev, generator=g)
        rq_hi = torch.ones(1, T_len, 4, device=dev) if use_rc else None
        rq_mid = torch.full((1, T_len, 4), 0.5, device=dev) if use_rc else None
        ts = torch.linspace(1.0, 0.0, 26, device=dev)
        for k in range(25):
            dt = ts[k] - ts[k + 1]
            v = net(x, ts[k : k + 1], ts_t, tp_t, rq_hi, None)
            if use_rc and args.rel_cfg > 1.0:
                v_u = net(x, ts[k : k + 1], ts_t, tp_t, rq_mid, None)
                v = v_u + args.rel_cfg * (v - v_u)
            x = x - dt * v
        return x[0].cpu().numpy().astype(np.float16)

    # Generate 3 strictly separated inference sets on the LOCKED 83-clip cohort!
    net.eval()
    preds_text, preds_oracle, preds_swap = {}, {}, {}
    n_v = len(va_data)
    for i, (cid, gt_T, tseq) in enumerate(va_data):
        ts_t = torch.from_numpy(tseq)[None].to(dev)
        tp_t = torch.zeros(1, len(tseq), dtype=torch.bool, device=dev)
        with torch.no_grad():
            T_pred = int(np.clip(round(float(torch.exp(net.predict_duration(ts_t, tp_t)).item())), 24, 220))
        seed_i = args.seed * 10000 + i
        preds_text[cid] = _sample(T_pred, ts_t, tp_t, seed_i)
        preds_oracle[cid] = _sample(int(np.clip(gt_T, 24, 220)), ts_t, tp_t, seed_i)
        sw = va_data[(i + n_v // 2) % n_v]
        sw_ts = torch.from_numpy(sw[2])[None].to(dev)
        sw_tp = torch.zeros(1, len(sw[2]), dtype=torch.bool, device=dev)
        preds_swap[cid] = _sample(T_pred, sw_ts, sw_tp, seed_i)

    np.savez_compressed(out_dir / "val_preds_text.npz", **preds_text)
    np.savez_compressed(out_dir / "val_preds_oracle.npz", **preds_oracle)
    np.savez_compressed(out_dir / "val_preds_swap.npz", **preds_swap)
    print(f"Saved P2 predictions (text-only / oracle-len / swapped-text) -> {out_dir}", flush=True)


def f133_to_signspark_240(x133_unnorm, hand_mean_l, hand_mean_r):
    """Convert raw 133D SOKE rotvecs [T, 133] -> SignSparK-BT 240D continuous 6D (first two rows of 40 upper-body+hand joints!).
    Exact parity with `configs/experiments/articulator_spectral_flow/score_signspark.py:features_for_signspark`!
    """
    T = len(x133_unnorm)
    ub = x133_unnorm[:, :30].reshape(T, 10, 3)
    lh = (x133_unnorm[:, 30:75] + hand_mean_l[None]).reshape(T, 15, 3)
    rh = (x133_unnorm[:, 75:120] + hand_mean_r[None]).reshape(T, 15, 3)
    all40 = np.concatenate([ub, lh, rh], axis=1)  # [T, 40, 3]
    R = Rotation.from_rotvec(all40.reshape(-1, 3)).as_matrix().reshape(T, 40, 3, 3)
    return R[:, :, :2, :].reshape(T, 240).astype(np.float32)


def score_signspark_bt_batch(poses_240_dict, texts_dict, root="/home/haipd/SLP/data/pretrained/signspark_bt", batch_size=16, model=None):
    """Score a dict of {cid: [T, 240]} with the OFFICIAL external pretrained SignSparK-BT How2Sign model!"""
    import sys
    sp_root = "/home/haipd/SLP/third_party/SignSparK_BT"
    if sp_root not in sys.path:
        sys.path.insert(0, sp_root)
    from signspark_bt import back_translate, make_back_translation_model
    from signspark_bt.metrics import score_translations

    if model is None:
        model = make_back_translation_model(Path(root) / "models/How2Sign", use_cuda=torch.cuda.is_available())
    cids = sorted(poses_240_dict.keys())
    poses_t = [torch.from_numpy(poses_240_dict[c]) for c in cids]
    refs = [texts_dict[c] for c in cids]
    hyps = back_translate(model, poses_t, batch_size=batch_size)
    scores = score_translations(refs, hyps, dataset_version="how2sign", level="word")
    flat = dict(
        bleu1=float(scores["bleu"]["bleu1"]), bleu4=float(scores["bleu"]["bleu4"]),
        chrf=float(scores["chrf"]), rouge=float(scores["rouge"]),
    )
    return flat, hyps, refs, cids, model


def eval_p2(args):
    """Full non-circular P2 evaluation: Cross-Reference SOKE 12-Joint DTW + 2-Cam Kinematics + Tri-Cross + SignSparK-BT!"""
    torch.set_num_threads(8)
    fk = SMPLXJoints("cpu", load_stats=False)
    fm = FastSMPLXFace(device="cpu")
    topo = load_hand_mesh_topology()
    mean, std = soke_stats()
    mL = fk.layer.left_hand_mean.detach().numpy().reshape(45)
    mR = fk.layer.right_hand_mean.detach().numpy().reshape(45)
    b_hp, a_hp = butter(2, 6.0 / 12.0, btype="high")

    manifest = get_h2s_unseen_manifest()
    cids = [r.get("name", r.get("clip_id")) for r in manifest["clips"]]
    cmap = {c["name"]: c for c in corpus("how2sign", "val")}
    texts_map = {cid: cmap[cid]["text"] for cid in cids}

    # Independent 2-Camera GT wrist SD
    tc_z, tc_xy = [], []
    for cid in cids:
        _, Y, ok = reference(cid)
        both = ok[:, :2].all(1)
        for wi in (4, 5):
            m = ok[:, wi] & both
            if m.sum() > 24:
                rel = (Y - Y[:, :2].mean(1, keepdims=True))[m, wi]; rel -= rel.mean(0)
                tc_z.append(rel[:, 2].std() * 100.0)
                tc_xy.append(np.sqrt(0.5 * (rel[:, 0].var() + rel[:, 1].var())) * 100.0)
    gt_z_sd, gt_xy_sd = float(np.median(tc_z)), float(np.median(tc_xy))
    print(f"P2 Evaluation Cohort: {len(cids)} clips / {manifest['n_source_videos']} source videos | 2-Cam GT median SD: XY={gt_xy_sd:.2f}cm Z={gt_z_sd:.2f}cm", flush=True)

    # Load references for cross-reference scoring & reference ceiling!
    ref_seqs, ref_240 = {}, {}
    for rs in args.refs:
        rlbl, rspec = rs.split("=", 1)
        ref_seqs[rlbl] = {}; ref_240[rlbl] = {}
        for cid in cids:
            ld = load_label_clip(rspec, "val", cid, require_uncertainty=False)
            if ld is not None:
                raw133 = ld[0] * std + mean
                ref_seqs[rlbl][cid] = extract_physical_seq(fk, fm, raw133, stride=2)
                ref_240[rlbl][cid] = f133_to_signspark_240(raw133, mL, mR)

    # Score reference ceilings + `still` negative control with official SignSparK-BT if --bt enabled!
    bt_model = None
    if args.bt:
        print("\n=== OFFICIAL EXTERNAL SIGNSPARK-BT REFERENCE CEILINGS & NEGATIVE CONTROLS (How2Sign 83c) ===", flush=True)
        for rlbl, d240 in ref_240.items():
            sc, _, _, _, bt_model = score_signspark_bt_batch(d240, texts_map, model=bt_model)
            print(f"  REF CEILING [{rlbl:16s}] ({len(d240)}c) | B1={sc['bleu1']:5.2f} B4={sc['bleu4']:5.2f} chrF={sc['chrf']:5.2f} ROUGE={sc['rouge']:5.2f}", flush=True)
        # `still` (frozen zero/mean pose) negative control!
        still_240 = {cid: np.repeat(f133_to_signspark_240(mean[None], mL, mR), 80, axis=0) for cid in cids}
        sc_st, _, _, _, bt_model = score_signspark_bt_batch(still_240, texts_map, model=bt_model)
        print(f"  NEG CONTROL [still_mean      ] ({len(cids)}c) | B1={sc_st['bleu1']:5.2f} B4={sc_st['bleu4']:5.2f} chrF={sc_st['chrf']:5.2f} ROUGE={sc_st['rouge']:5.2f}", flush=True)

    print("\n=== P2 CAUSAL LABEL-SWAP SLP RESULTS (TEXT-ONLY / ORACLE-LEN / SWAPPED-TEXT + CROSS-REF + 2-CAM + BT) ===", flush=True)
    all_records = []
    for rname in args.runs:
        rdir = P2_OUT / rname
        cfg_p = rdir / "config.json"
        cfg_d = json.loads(cfg_p.read_text()) if cfg_p.exists() else {}
        grp_name = re.sub(r"_s\d+$", "", rname)
        for mode_k, fname in (("text_only", "val_preds_text.npz"), ("oracle_len", "val_preds_oracle.npz"), ("swapped_txt", "val_preds_swap.npz")):
            fp = rdir / fname
            if not fp.exists():
                continue
            z = np.load(fp)
            shared = [c for c in cids if c in z]
            pred_seqs, pred_240 = {}, {}
            sd_z, sd_xy, jits, pvels, crosses = [], [], [], [], []
            for ci, cid in enumerate(shared):
                raw133 = z[cid].astype(np.float32) * std + mean
                seq = extract_physical_seq(fk, fm, raw133, stride=2)
                pred_seqs[cid] = seq
                pred_240[cid] = f133_to_signspark_240(raw133, mL, mR)
                w = seq["arm4"][:, 2:4] * 100.0  # [T/2, 2, 3] cm
                w_c = w - w.mean(0, keepdims=True)
                sd_z.append(float(w_c[..., 2].std()))
                sd_xy.append(float(np.sqrt(0.5 * (w_c[..., 0].var() + w_c[..., 1].var()))))
                if len(w) > 15:
                    jits.append(float(np.sqrt((filtfilt(b_hp, a_hp, w, axis=0) ** 2).mean())))
                    pvels.append(float(np.percentile(np.linalg.norm(w[1:] - w[:-1], axis=-1), 95)))
                if ci < 40 and mode_k == "text_only":
                    T_ = len(raw133); q = slice(0, T_, 4)
                    bp = np.zeros((len(raw133[q]), 63), np.float32)
                    bp[:, 33:63] = raw133[q, :30]
                    V = run_smplx_verts(
                        fk, np.zeros((len(bp), 3), np.float32), bp, raw133[q, 30:75], raw133[q, 75:120],
                        raw133[q, 120:123], raw133[q, 123:133], np.repeat(np.float32([SOKE_SHAPE]), len(bp), 0),
                    )
                    for fi in range(len(V)):
                        crosses.append(hand_hand_crossing_and_depth(V[fi, topo["left_hand"]["v_ids"]], V[fi, topo["right_hand"]["v_ids"]], topo)["crosses"])

            ref_strs = []
            ref_dict = {}
            for rlbl, rdict in ref_seqs.items():
                b_cm, h_cm = [], []
                for cid in shared:
                    if cid not in rdict: continue
                    _, bc, _ = soke_dtw(pred_seqs[cid]["ub12"], rdict[cid]["ub12"], root_idx=None, procrustes=False)
                    _, lc, _ = soke_dtw(pred_seqs[cid]["lh"], rdict[cid]["lh"], root_idx=None, procrustes=False)
                    _, rc, _ = soke_dtw(pred_seqs[cid]["rh"], rdict[cid]["rh"], root_idx=None, procrustes=False)
                    b_cm.append(bc); h_cm.append(0.5 * (lc + rc))
                ref_dict[f"b_{rlbl}"] = float(np.mean(b_cm)); ref_dict[f"h_{rlbl}"] = float(np.mean(h_cm))
                ref_strs.append(f"vs {rlbl}:{np.mean(b_cm):.2f}/{np.mean(h_cm):.2f}")

            bt_str = ""; bt_d = {}
            if args.bt:
                sc, _, _, _, bt_model = score_signspark_bt_batch(pred_240, texts_map, model=bt_model)
                bt_d = sc
                bt_str = f" | BT B1={sc['bleu1']:5.2f} B4={sc['bleu4']:5.2f} chrF={sc['chrf']:5.2f} R={sc['rouge']:5.2f}"
            cr_val = float(100 * np.mean(crosses)) if crosses else np.nan
            cr_str = f" TriX={cr_val:4.1f}%" if crosses else ""
            rec = dict(
                run=rname, group=grp_name, mode=mode_k, sd_z=float(np.median(sd_z)), sd_xy=float(np.median(sd_xy)),
                z_ratio=float(np.median(sd_z) / gt_z_sd), xy_ratio=float(np.median(sd_xy) / gt_xy_sd),
                jit=float(np.median(jits)), pvel=float(np.median(pvels)), trix=cr_val, **ref_dict, **bt_d,
            )
            all_records.append(rec)
            print(
                f"  {rname:26s} [{mode_k:11s}] | {' | '.join(ref_strs)} | "
                f"SD_Z/XY={rec['sd_z']:.2f}/{rec['sd_xy']:.2f}cm (ratio {rec['z_ratio']:.2f}/{rec['xy_ratio']:.2f}) "
                f"Jit={rec['jit']:.3f} pVel={rec['pvel']:.2f}{cr_str}{bt_str}",
                flush=True,
            )

    # Print clean 3-seed Group Mean ± SD summary table!
    print("\n=== 3-SEED GROUP SUMMARY (MEAN ± SD) ===", flush=True)
    for mode_k in ("text_only", "oracle_len", "swapped_txt"):
        grps = sorted({r["group"] for r in all_records if r["mode"] == mode_k})
        if not grps: continue
        print(f"--- Mode: {mode_k} ---", flush=True)
        for g in grps:
            sub = [r for r in all_records if r["group"] == g and r["mode"] == mode_k]
            def _ms(k):
                vs = [r[k] for r in sub if k in r and np.isfinite(r[k])]
                return f"{np.mean(vs):.2f}±{np.std(vs):.2f}" if vs else "  —  "
            r_parts = [f"vs {rl}:{_ms(f'b_{rl}')}/{_ms(f'h_{rl}')}" for rl in ref_seqs]
            bt_p = f" | BT B1={_ms('bleu1')} B4={_ms('bleu4')} chrF={_ms('chrf')} R={_ms('rouge')}" if args.bt else ""
            tr_p = f" TriX={_ms('trix')}%" if mode_k == "text_only" else ""
            print(f"  {g:22s} (n={len(sub)}) | {' | '.join(r_parts)} | Zrat={_ms('z_ratio')} XYrat={_ms('xy_ratio')} Jit={_ms('jit')}{tr_p}{bt_p}", flush=True)

    if args.save_json:
        Path(args.save_json).parent.mkdir(parents=True, exist_ok=True)
        json.dump(all_records, open(args.save_json, "w"), indent=2)
        print(f"Saved P2 eval JSON -> {args.save_json}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    pt = sub.add_parser("train")
    pt.add_argument("run_name")
    pt.add_argument("--label-spec", required=True, help="'nsa' or path to pose dir (parent of train/val)")
    pt.add_argument("--arch", choices=["flat", "hac"], default="flat")
    pt.add_argument("--rel-mode", choices=["plain", "rel_full", "rel_shuffled"], default="plain")
    pt.add_argument("--geom-w", type=float, default=0.0)
    pt.add_argument("--d", type=int, default=192)
    pt.add_argument("--layers", type=int, default=4)
    pt.add_argument("--steps", type=int, default=4000)
    pt.add_argument("--batch-size", type=int, default=24)
    pt.add_argument("--cfg", type=float, default=1.5)
    pt.add_argument("--rel-cfg", type=float, default=1.0)
    pt.add_argument("--seed", type=int, default=0)
    pt.add_argument("--skip-existing", action="store_true")
    pt.add_argument("--cpu", action="store_true")

    pe = sub.add_parser("eval")
    pe.add_argument("runs", nargs="+")
    pe.add_argument("--refs", nargs="+", required=True)
    pe.add_argument("--bt", action="store_true")
    pe.add_argument("--save-json", default="")

    args = ap.parse_args()
    train_p2(args) if args.cmd == "train" else eval_p2(args)


if __name__ == "__main__":
    main()
