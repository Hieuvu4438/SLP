"""Fair 2x2 factorial downstream SLP benchmark separating Pseudo-GT Label Effect vs Reliability-Aware Flow Modeling.

Compares on IDENTICAL clips, splits, text encoder (frozen google/mt5-base), architecture, parameter count, and 3 seeds:
  Factor 1 (Target / Label Effect):
    - nsa  : released How2Sign NSA 133D poses (used by SOKE, MaDiS, SEEL, SignNMFlow)
    - ours : FuseLifter + WiLoR calibrated, contact-preserving 133D SMPL-X poses
  Factor 2 (Model / Training Effect — Reliability-Aware Flow Matching, RelFlow):
    - plain        : standard unweighted conditional flow matching (MSE velocity loss on all frames/dims)
    - rel_mask     : hard-mask flagged/corrupted hand frames (hand_state == 2 or NSA default-hand glitch)
    - rel_ambient  : + Ambient-Diffusion-inspired uncertainty-gated noise window (high-doubt body/depth frames
                     supervise only coarse high-noise timesteps t >= t_min(doubt), while clean frames supervise all t)
                     + quality conditioning token (requesting reliable=1 at inference)
    - rel_shuffled : CONTROL — exact same RelFlow model with reliability maps shuffled across clips

Evaluates strictly text-only (learned duration predictor, NO GT duration peeking at inference!) on How2Sign val
(unseen signers 1-3 & all 100 two-camera clips) using NON-CIRCULAR metrics:
  1. Independent Two-Camera 3D GT metrics (wrist/elbow depth SD ratio, 3D workspace fidelity, bone constancy)
  2. Cross-reference M2/M3/M5 metrics scored against BOTH NSA and Ours references (avoiding single-fitter circularity!)
  3. Hand-flash rate (default-hand glitches copied by generator) and >6 Hz high-frequency jitter ratio
  4. Motion Autoencoder / Tokenizer round-trip benchmark (also evaluates directly against independent Two-Camera 3D GT!)

usage:
  downstream_slp.py cache_text <clip_list_train> <clip_list_val>
  downstream_slp.py train_ae  <name> --target {nsa,ours} --rel-mode {plain,rel_ambient,rel_shuffled} --seed 0
  downstream_slp.py train_t2m <name> --target {nsa,ours} --rel-mode {plain,rel_mask,rel_ambient,rel_shuffled} --seed 0
  downstream_slp.py eval_all  <run_name> [<run_name> ...]
"""

import sys as _sys; from pathlib import Path as _Path; _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if p.name == 'src' and (p / '_paths.py').exists()))); import _paths  # noqa: E402,F401
import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE / "audit")]
from clips import OUT, corpus, how2sign_signer  # noqa: E402
from shape_noise import default_hand  # noqa: E402
from slp.data.sign_smplx import feats133  # noqa: E402
from slp.evaluation.smplx_fk import SMPLXJoints, soke_stats  # noqa: E402

SLP_OUT = OUT / "downstream_slp"
TEXT_CACHE = SLP_OUT / "text_emb_mt5.npz"


def cache_text_embeddings(train_ids_file, val_ids_file):
    """Compute & cache frozen google/mt5-base pooled + sequence sentence embeddings for train & val clips."""
    from transformers import AutoTokenizer, MT5EncoderModel

    SLP_OUT.mkdir(parents=True, exist_ok=True)
    tr_ids = set(Path(train_ids_file).read_text().split())
    va_ids = set(Path(val_ids_file).read_text().split())
    texts = {}
    for split, want in (("train", tr_ids), ("val", va_ids)):
        for c in corpus("how2sign", split):
            if c["name"] in want:
                texts[c["name"]] = c["text"]
    print(f"Encoding {len(texts)} sentences with local google/mt5-base...", flush=True)
    tok = AutoTokenizer.from_pretrained("google/mt5-base", local_files_only=True)
    enc = MT5EncoderModel.from_pretrained("google/mt5-base", local_files_only=True).cuda().eval()
    out = {}
    names_l = sorted(texts)
    with torch.inference_mode():
        for a in range(0, len(names_l), 32):
            batch_n = names_l[a : a + 32]
            bt = tok([texts[n] for n in batch_n], padding=True, truncation=True, max_length=64, return_tensors="pt").to("cuda")
            h = enc(**bt).last_hidden_state.float()
            mask = bt["attention_mask"][..., None].float()
            pooled = (h * mask).sum(1) / mask.sum(1).clamp(min=1.0)
            for i, n in enumerate(batch_n):
                out[n] = pooled[i].cpu().numpy().astype(np.float16)
    np.savez_compressed(TEXT_CACHE, **out)
    print(f"Saved {len(out)} text embeddings to {TEXT_CACHE} ({TEXT_CACHE.stat().st_size / 1e6:.2f} MB)", flush=True)


def load_pose_and_reliability(target_kind, split, cid, pose_folder="ours_v1"):
    """Load SOKE-normalized [T, 133] pose + per-frame reliability arrays:
    hand_bad [T, 2] bool (corrupted/flagged hand frames to mask),
    body_doubt [T] float in [0, 1] (normalized depth uncertainty for Ambient noise-time gating).
    """
    mean, std = soke_stats()
    if target_kind == "nsa":
        c_map = getattr(load_pose_and_reliability, f"_cmap_{split}", None)
        if c_map is None:
            c_map = {c["name"]: c["fit"] for c in corpus("how2sign", split)}
            setattr(load_pose_and_reliability, f"_cmap_{split}", c_map)
        p = c_map.get(cid)
        if p is None or not p.exists():
            return None
        d = pickle.load(open(p, "rb"))
        x = (feats133(d) - mean) / std
        T = len(x)
        # For NSA, detect default-hand glitches where RTMW actually sees a hand!
        kp_p = OUT / f"observations/how2sign/{split}/points/{cid}.npz"
        hand_bad = np.zeros((T, 2), bool)
        if kp_p.exists():
            cnf = np.load(kp_p)["conf"]
            m = min(T, len(cnf))
            seen_r = np.stack([cnf[:m, 91:112].mean(1) > 2.5, cnf[:m, 112:133].mean(1) > 2.5], 1)
            def_h = np.stack([default_hand(np.asarray(d[f"smplx_{z}hand_pose"]))[1][:m] for z in "lr"], 1)
            hand_bad[:m] = seen_r & def_h
        body_doubt = np.full(T, 0.5, np.float32)  # NSA ships no depth uncertainty
        return x.astype(np.float32), hand_bad, body_doubt

    # target_kind == "ours"
    p = OUT / f"poses/{pose_folder}/how2sign/{split}/{cid}.pkl"
    if not p.exists():
        return None
    d = pickle.load(open(p, "rb"))
    x = (feats133(d) - mean) / std
    T = len(x)
    st = d.get("hand_state", np.ones((T, 2), np.int8))
    # Mask ONLY state==2 (flagged disagreement / corrupted blur), KEEP state==0 (true resting hand)!
    hand_bad = (st == 2)
    db = d.get("doubt_body", None)
    if db is not None:
        # Wrist depth doubt in cm -> map [1.5 cm .. 5.5 cm] into [0 .. 1]
        wz = db[:, 4:6, 2].mean(1)
        body_doubt = np.clip((wz - 1.5) / 4.0, 0.0, 1.0).astype(np.float32)
    else:
        body_doubt = np.zeros(T, np.float32)
    return x.astype(np.float32), hand_bad, body_doubt


def _dim_weights(hand_bad, body_doubt, t_noise, rel_mode):
    """Per-frame, per-133D loss mask/gate under flow noise time t_noise in [0,1] (0=clean, 1=pure noise).
    Ambient Diffusion Omni gating: unreliable depth/body targets supervise ONLY high-noise steps t >= t_min(doubt).
    """
    B, T = body_doubt.shape
    w = torch.ones(B, T, 133, device=body_doubt.device)
    if rel_mode == "plain":
        return w
    # Hard mask flagged/corrupted hand frames (state == 2) on left hand 30:75 and right hand 75:120
    w[:, :, 30:75] *= (~hand_bad[:, :, 0:1]).float()
    w[:, :, 75:120] *= (~hand_bad[:, :, 1:2]).float()
    if rel_mode == "rel_mask":
        return w
    # Ambient noise-time gating on upper-body joints 0:30: t_min = 0.65 * body_doubt (so doubt=0 -> all t; doubt=1 -> t>=0.65)
    t_min = 0.65 * body_doubt  # [B, T]
    gate = (t_noise[:, None] >= t_min).float()  # [B, T]
    # Keep a soft floor (0.15) at low t so training remains well-conditioned while strongly prioritizing clean frames near t->0
    gate = 0.15 + 0.85 * gate
    w[:, :, 0:30] *= gate[..., None]
    return w


class CondFlowNet(nn.Module):
    """Lightweight conditional rectified-flow Transformer for 133D sign motion + learned duration head."""

    def __init__(self, d_text=768, d=256, n_layers=6, heads=4, use_rel_cond=True):
        super().__init__()
        self.use_rel_cond = use_rel_cond
        self.x_in = nn.Linear(133 + (3 if use_rel_cond else 0), d)
        self.t_emb = nn.Sequential(nn.Linear(64, d), nn.SiLU(), nn.Linear(d, d))
        self.txt_proj = nn.Sequential(nn.Linear(d_text, d), nn.LayerNorm(d), nn.GELU(), nn.Linear(d, d))
        self.dur_head = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1))
        self.register_buffer("freq", torch.exp(torch.linspace(np.log(0.02), np.log(3.0), d // 2)))
        self.register_buffer("tfreq", torch.exp(torch.linspace(0.0, np.log(100.0), 32)))
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, 0.1, "gelu", batch_first=True, norm_first=True)
        self.net = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 133))

    def predict_duration(self, txt):
        return self.dur_head(self.txt_proj(txt)).squeeze(-1)

    def forward(self, x_t, t_noise, txt, rel_cond=None, pad=None):
        B, T, _ = x_t.shape
        pos = torch.arange(T, device=x_t.device, dtype=x_t.dtype)[None, :, None] * self.freq
        pe = torch.cat([pos.sin(), pos.cos()], -1)
        tf = t_noise[:, None] * self.tfreq[None]
        te = self.t_emb(torch.cat([tf.sin(), tf.cos()], -1))[:, None]
        ce = self.txt_proj(txt)[:, None]
        inp = torch.cat([x_t, rel_cond], -1) if self.use_rel_cond else x_t
        h = self.x_in(inp) + pe + te + ce
        h = self.net(h, src_key_padding_mask=pad)
        return self.out(h)


class MotionAE(nn.Module):
    """Bottleneck motion autoencoder (tests how cleanly pseudo-GT compresses/reconstructs 3D motion)."""

    def __init__(self, d=256, d_lat=32):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv1d(133, d, 5, padding=2), nn.GELU(),
            nn.Conv1d(d, d, 4, stride=2, padding=1), nn.GELU(),
            nn.Conv1d(d, d, 4, stride=2, padding=1), nn.GELU(),
            nn.Conv1d(d, d_lat, 3, padding=1),
        )
        self.dec = nn.Sequential(
            nn.ConvTranspose1d(d_lat, d, 4, stride=2, padding=1), nn.GELU(),
            nn.ConvTranspose1d(d, d, 4, stride=2, padding=1), nn.GELU(),
            nn.Conv1d(d, d, 5, padding=2), nn.GELU(),
            nn.Conv1d(d, 133, 3, padding=1),
        )

    def forward(self, x):
        # x [B, T, 133], T divisible by 4
        z = self.enc(x.transpose(1, 2))
        return self.dec(z).transpose(1, 2)


def train_ae(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    tr_ids = Path(args.train_ids).read_text().split()
    va_ids = Path(args.val_ids).read_text().split()
    tr_data = [r for cid in tr_ids if (r := load_pose_and_reliability(args.target, "train", cid, args.pose_folder)) is not None]
    va_data = [(cid, r) for cid in va_ids if (r := load_pose_and_reliability(args.target, "val", cid, args.pose_folder)) is not None]
    print(f"[AE {args.name}] target={args.target} rel={args.rel_mode} seed={args.seed} | train={len(tr_data)} val={len(va_data)}", flush=True)

    net = MotionAE().cuda()
    opt = torch.optim.AdamW(net.parameters(), 3e-4, weight_decay=1e-2)
    rng = np.random.default_rng(args.seed)
    W_win = 96

    for step in range(1, args.steps + 1):
        xs, hbs, bds = [], [], []
        for _ in range(32):
            i = int(rng.integers(len(tr_data)))
            x, hb, bd = tr_data[i]
            if args.rel_mode == "rel_shuffled":
                _, hb, bd = tr_data[int(rng.integers(len(tr_data)))]
            T = len(x)
            if T >= W_win:
                s0 = int(rng.integers(0, T - W_win + 1))
                xw = x[s0 : s0 + W_win]
                ir = np.minimum(np.arange(s0, s0 + W_win), len(hb) - 1)
                hbw, bdw = hb[ir], bd[ir]
            else:
                pad = W_win - T
                xw = np.pad(x, ((0, pad), (0, 0)), mode="edge")
                ir = np.minimum(np.arange(W_win), len(hb) - 1)
                hbw, bdw = hb[ir], bd[ir]
            xs.append(xw); hbs.append(hbw[:W_win]); bds.append(bdw[:W_win])
        X = torch.from_numpy(np.stack(xs)).cuda()
        HB = torch.from_numpy(np.stack(hbs)).cuda()
        BD = torch.from_numpy(np.stack(bds)).cuda()
        pred = net(X)
        w = torch.ones_like(X)
        if args.rel_mode != "plain":
            w[:, :, 30:75] *= (~HB[:, :, 0:1]).float()
            w[:, :, 75:120] *= (~HB[:, :, 1:2]).float()
            w[:, :, 0:30] *= (1.0 - 0.7 * BD)[..., None]
        loss = (((pred - X) ** 2) * w).sum() / w.sum().clamp(min=1.0)
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        if step % 500 == 0:
            print(f"  step {step}/{args.steps} loss={float(loss):.4f}", flush=True)

    # Save val reconstructions
    out_dir = SLP_OUT / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    net.eval()
    preds = {}
    with torch.no_grad():
        for cid, (x, _, _) in va_data:
            T = len(x)
            Tp = ((T + 3) // 4) * 4
            xp = np.pad(x, ((0, Tp - T), (0, 0)), mode="edge") if Tp > T else x
            y = net(torch.from_numpy(xp[None]).cuda())[0, :T].cpu().numpy()
            preds[cid] = y.astype(np.float32)
    np.savez_compressed(out_dir / "val_preds.npz", **preds)
    (out_dir / "meta.json").write_text(json.dumps(vars(args) | dict(kind="ae", n_val=len(preds)), indent=2))
    print(f"Saved {len(preds)} AE val reconstructions to {out_dir}", flush=True)


def train_t2m(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    txt_db = np.load(TEXT_CACHE)
    tr_ids = [cid for cid in Path(args.train_ids).read_text().split() if cid in txt_db]
    va_ids = [cid for cid in Path(args.val_ids).read_text().split() if cid in txt_db]
    tr_data = [(cid, txt_db[cid].astype(np.float32), *r) for cid in tr_ids if (r := load_pose_and_reliability(args.target, "train", cid, args.pose_folder)) is not None]
    va_data = [(cid, txt_db[cid].astype(np.float32), *r) for cid in va_ids if (r := load_pose_and_reliability(args.target, "val", cid, args.pose_folder)) is not None]
    print(f"[T2M {args.name}] target={args.target} rel={args.rel_mode} seed={args.seed} | train={len(tr_data)} val={len(va_data)}", flush=True)

    use_rc = args.rel_mode in ("rel_ambient", "rel_shuffled")
    net = CondFlowNet(d_text=tr_data[0][1].shape[0], use_rel_cond=use_rc).cuda()
    opt = torch.optim.AdamW(net.parameters(), 3e-4, weight_decay=0.02)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, 1e-5)
    rng = np.random.default_rng(args.seed)
    MAX_T = 192

    for step in range(1, args.steps + 1):
        idxs = rng.integers(0, len(tr_data), size=24)
        B = len(idxs)
        lens = [min(len(tr_data[i][2]), MAX_T) for i in idxs]
        Tm = max(lens)
        X1 = np.zeros((B, Tm, 133), np.float32)
        HB = np.zeros((B, Tm, 2), bool)
        BD = np.zeros((B, Tm), np.float32)
        PAD = np.ones((B, Tm), bool)
        TXT = np.stack([tr_data[i][1] for i in idxs])
        DUR = np.array([np.log(max(len(tr_data[i][2]), 16)) for i in idxs], np.float32)
        for bi, i in enumerate(idxs):
            L = lens[bi]
            X1[bi, :L] = tr_data[i][2][:L]
            if args.rel_mode == "rel_shuffled":
                j = int(rng.integers(len(tr_data)))
                hb_s, bd_s = tr_data[j][3], tr_data[j][4]
                k_ = np.minimum(np.arange(L), len(hb_s) - 1)
                HB[bi, :L], BD[bi, :L] = hb_s[k_], bd_s[k_]
            else:
                HB[bi, :L], BD[bi, :L] = tr_data[i][3][:L], tr_data[i][4][:L]
            PAD[bi, :L] = False

        X1_t = torch.from_numpy(X1).cuda()
        HB_t = torch.from_numpy(HB).cuda()
        BD_t = torch.from_numpy(BD).cuda()
        PAD_t = torch.from_numpy(PAD).cuda()
        TXT_t = torch.from_numpy(TXT).cuda()
        DUR_t = torch.from_numpy(DUR).cuda()

        # Rectified flow: x_t = (1 - t)*x_1 + t*x_0, velocity target v = x_0 - x_1 (t=0 clean, t=1 noise)
        t_n = torch.rand(B, device="cuda")
        x0 = torch.randn_like(X1_t)
        xt = (1.0 - t_n[:, None, None]) * X1_t + t_n[:, None, None] * x0
        v_tgt = x0 - X1_t

        # Reliability condition [B, Tm, 3]: (1-body_doubt, ~hand_bad_L, ~hand_bad_R), 15% CFG drop -> 0.5
        rc = None
        if use_rc:
            rc = torch.stack([1.0 - BD_t, (~HB_t[:, :, 0]).float(), (~HB_t[:, :, 1]).float()], -1)
            drop = (torch.rand(B, 1, 1, device="cuda") < 0.15)
            rc = torch.where(drop, torch.full_like(rc, 0.5), rc)

        v_pred = net(xt, t_n, TXT_t, rc, PAD_t)
        w = _dim_weights(HB_t, BD_t, t_n, args.rel_mode) * (~PAD_t)[..., None].float()
        loss_flow = (((v_pred - v_tgt) ** 2) * w).sum() / w.sum().clamp(min=1.0)
        loss_dur = F.l1_loss(net.predict_duration(TXT_t), DUR_t)
        loss = loss_flow + 0.1 * loss_dur
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
        if step % 500 == 0:
            print(f"  step {step}/{args.steps} flow={float(loss_flow):.4f} dur={float(loss_dur):.4f}", flush=True)

    # Strictly text-only sampling on val (self-predicted duration, 20 Euler steps, requesting reliable=1.0!)
    out_dir = SLP_OUT / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    net.eval()
    preds = {}
    gen = torch.Generator(device="cuda").manual_seed(args.seed + 1000)
    with torch.no_grad():
        for cid, txt_np, _, _, _ in va_data:
            txt_t = torch.from_numpy(txt_np[None]).cuda()
            T_hat = int(np.clip(round(float(torch.exp(net.predict_duration(txt_t)).item())), 32, 240))
            x = torch.randn(1, T_hat, 133, device="cuda", generator=gen)
            rc = torch.ones(1, T_hat, 3, device="cuda") if use_rc else None  # request reliable=1.0!
            n_steps = 20
            ts = torch.linspace(1.0, 0.0, n_steps + 1, device="cuda")
            for k in range(n_steps):
                dt = ts[k] - ts[k + 1]
                v = net(x, ts[k : k + 1], txt_t, rc, None)
                x = x - dt * v
            preds[cid] = x[0].cpu().numpy().astype(np.float32)
    np.savez_compressed(out_dir / "val_preds.npz", **preds)
    (out_dir / "meta.json").write_text(json.dumps(vars(args) | dict(kind="t2m", n_val=len(preds)), indent=2))
    print(f"Saved {len(preds)} text-only T2M val predictions to {out_dir}", flush=True)


def eval_all(run_names, pose_folder="ours_v2"):
    """Non-circular evaluation of downstream SLP runs against:
      1. Independent Two-Camera 3D Skeleton (on unseen signers 1-3, clean 66 clips)
      2. Cross-reference shared-path DTW-SL arm/hand error against BOTH NSA and Ours references
      3. Hand-flash rate, >6 Hz jitter, wrist depth SD ratio (vs Two-Camera GT), and duration ratio
    """
    from against_two_cameras import SMPLX, names, reference
    from audit_ticket4 import extract_detailed_tracks, summarize_tracks
    from scipy.signal import butter, filtfilt
    from slp.evaluation.metrics import dtw_path, palm_frames

    torch.set_num_threads(8)
    fk = SMPLXJoints("cpu", load_stats=True)
    mean, std = soke_stats()
    b_hp, a_hp = butter(2, 6.0 / 12.0, btype="high")

    val_cids = [c["name"] for c in names() if how2sign_signer(c["name"]) in (1, 2, 3) and c["name"] != "3HCjTYIijec_9-2-rgb_front"]
    print(f"Non-circular downstream SLP evaluation on {len(val_cids)} clean unseen-signer How2Sign val clips")

    # Precompute reference stats on two_camera, NSA, and Ours
    tc_z_sd, tc_xy_sd = [], []
    ref_reps = {"nsa": {}, "ours": {}}
    for cid in val_cids:
        _, Y, ok = reference(cid)
        both = ok[:, :2].all(1)
        for wi in (4, 5):
            m = ok[:, wi] & both
            if m.sum() > 24:
                rel = (Y - Y[:, :2].mean(1, keepdims=True))[m, wi]
                rel -= rel.mean(0)
                tc_z_sd.append(rel[:, 2].std() * 100.0)
                tc_xy_sd.append(np.sqrt(0.5 * (rel[:, 0].var() + rel[:, 1].var())) * 100.0)
        for rk in ("nsa", "ours"):
            loaded = load_pose_and_reliability(rk, "val", cid, pose_folder)
            if loaded is not None:
                x_n = loaded[0][::2]  # stride 2 for fast shared-path DTW
                j, l, r = (v.numpy() for v in fk(x_n, normalised=True))
                ew = j[:, [18, 19, 20, 21]] - j[:, [16, 17]].mean(1, keepdims=True)
                ew_c = (ew - ew.mean(0)).reshape(len(ew), -1)
                lh, rh = l - l[:, :1], r - r[:, :1]
                lf, rf = palm_frames(lh), palm_frames(rh)
                tips = np.concatenate([(lh @ lf)[:, [4, 8, 12, 16, 20]], (rh @ rf)[:, [4, 8, 12, 16, 20]]], 1).reshape(len(ew), -1)
                ref_reps[rk][cid] = (ew_c, tips)

    ref_z_sd, ref_xy_sd = float(np.median(tc_z_sd)), float(np.median(tc_xy_sd))
    print(f"  Two-camera GT wrist movement SD (median): xy={ref_xy_sd:.2f} cm, depth={ref_z_sd:.2f} cm")

    def cross_dtw(ew_p, tips_p, ref_dict, cid):
        if cid not in ref_dict:
            return np.nan, np.nan
        ew_r, tips_r = ref_dict[cid]
        c_arm = np.linalg.norm(ew_p[:, None] - ew_r[None], axis=-1) / np.sqrt(4)
        c_fng = np.linalg.norm(tips_p[:, None] - tips_r[None], axis=-1) / np.sqrt(10)
        tot = c_arm / 0.10 + c_fng / 0.05
        pi, ti = dtw_path(tot)
        lp = max(len(ew_p), len(ew_r)) / max(min(len(ew_p), len(ew_r)), 1)
        return 100.0 * float(c_arm[pi, ti].mean()) * lp, 100.0 * float(c_fng[pi, ti].mean()) * lp

    print("\n" + "=" * 144)
    print(f"{'Run':26s} | {'Knd':3s} {'Tgt':4s} {'RelMode':11s} | {'2Cam_ex':>7s} {'2Cam_r':>6s} {'2Cam3D':>6s} | {'vsNSA A/F':>10s} {'vsOur A/F':>10s} | {'Z/XYsd':>9s} {'LenR':>4s} | {'Flsh%':>5s} {'Jit>6':>5s}")
    print("-" * 144)

    summary_groups = {}
    for rname in run_names:
        rdir = SLP_OUT / rname
        meta = json.loads((rdir / "meta.json").read_text())
        preds = np.load(rdir / "val_preds.npz")
        tr_tc, z_sds, xy_sds, len_rs, flashes, jits = [], [], [], [], [], []
        nsa_a, nsa_f, our_a, our_f = [], [], [], []
        for cid in val_cids:
            if cid not in preds:
                continue
            x_norm = preds[cid]
            j, l, r = (v.numpy() for v in fk(x_norm, normalised=True))
            sh_m = j[:, [16, 17]].mean(1, keepdims=True)
            wr = (j[:, [20, 21]] - sh_m) * 100.0
            wr_c = wr - wr.mean(0, keepdims=True)
            z_sds.append(float(wr_c[:, :, 2].std()))
            xy_sds.append(float(np.sqrt(0.5 * (wr_c[:, :, 0].var() + wr_c[:, :, 1].var()))))
            if len(wr) > 15:
                hp = filtfilt(b_hp, a_hp, wr, axis=0)
                jits.append(float(np.sqrt((hp ** 2).mean())))
            x_raw = x_norm * std + mean
            lh_norm = np.linalg.norm(x_raw[:, 30:75], axis=-1)
            rh_norm = np.linalg.norm(x_raw[:, 75:120], axis=-1)
            fl = ((np.abs(np.diff(lh_norm)) > 1.5).mean() + (np.abs(np.diff(rh_norm)) > 1.5).mean()) * 50.0
            flashes.append(float(fl))
            f_ref, _, _ = reference(cid)
            len_rs.append(len(x_norm) / max(int(f_ref.max()) + 1, 1))

            # Cross-reference shared-path DTW-SL at stride 2
            ew_p = (j[::2, [18, 19, 20, 21]] - j[::2, [16, 17]].mean(1, keepdims=True))
            ew_p = (ew_p - ew_p.mean(0)).reshape(len(ew_p), -1)
            lh_p, rh_p = l[::2] - l[::2, :1], r[::2] - r[::2, :1]
            lf_p, rf_p = palm_frames(lh_p), palm_frames(rh_p)
            tips_p = np.concatenate([(lh_p @ lf_p)[:, [4, 8, 12, 16, 20]], (rh_p @ rf_p)[:, [4, 8, 12, 16, 20]]], 1).reshape(len(ew_p), -1)
            a1, f1 = cross_dtw(ew_p, tips_p, ref_reps["nsa"], cid)
            a2, f2 = cross_dtw(ew_p, tips_p, ref_reps["ours"], cid)
            nsa_a.append(a1); nsa_f.append(f1); our_a.append(a2); our_f.append(f2)

            if meta["kind"] == "ae":
                X7 = j[:, SMPLX].astype(float)
                t_, _ = extract_detailed_tracks(cid, X7, np.arange(len(X7)))
                tr_tc.extend(t_)

        if tr_tc:
            s_tc = summarize_tracks(tr_tc, "wrist")
            ex_v, r_v, e3_v = s_tc["depth"]["expl"], s_tc["depth"]["r_med"], s_tc["err3d"]
            ex_s, r_s, e3_s = f"{ex_v:+7.3f}", f"{r_v:6.2f}", f"{e3_v:6.2f}"
        else:
            ex_v = r_v = e3_v = np.nan
            ex_s, r_s, e3_s = "    N/A", "   N/A", "   N/A"
        row_v = (ex_v, r_v, e3_v, float(np.nanmean(nsa_a)), float(np.nanmean(nsa_f)), float(np.nanmean(our_a)), float(np.nanmean(our_f)), float(np.median(z_sds)), float(np.median(xy_sds)), float(np.mean(len_rs)), float(np.mean(flashes)), float(np.mean(jits)))
        summary_groups.setdefault((meta["kind"], meta["target"], meta["rel_mode"]), []).append(row_v)
        print(f"{rname:26s} | {meta['kind']:3s} {meta['target']:4s} {meta['rel_mode']:11s} | {ex_s} {r_s} {e3_s} | "
              f"{row_v[3]:4.1f}/{row_v[4]:4.2f} {row_v[5]:4.1f}/{row_v[6]:4.2f} | "
              f"{row_v[7]:4.1f}/{row_v[8]:4.1f} {row_v[9]:4.2f} | {row_v[10]:5.2f} {row_v[11]:5.3f}")

    print("\n=== 3-SEED AGGREGATED SUMMARY (MEAN +- STD) ===")
    for (knd, tgt, rm), vals in summary_groups.items():
        A = np.asarray(vals, float)
        mu, sd = np.nanmean(A, 0), np.nanstd(A, 0)
        tc_str = f"2Cam_ex={mu[0]:+.3f}+-{sd[0]:.3f} 3D={mu[2]:.2f}+-{sd[2]:.2f}cm" if np.isfinite(mu[0]) else "text-only(no frame-align)"
        print(f"  [{knd:3s}] {tgt:4s} + {rm:12s} (n={len(vals)}): {tc_str:32s} | vsNSA={mu[3]:.2f}/{mu[4]:.2f} vsOur={mu[5]:.2f}/{mu[6]:.2f} | Zsd={mu[7]:.2f} XYsd={mu[8]:.2f} LenR={mu[9]:.2f} | Flash={mu[10]:.2f}% Jit>6={mu[11]:.3f}cm")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    pc = sub.add_parser("cache_text")
    pc.add_argument("train_ids")
    pc.add_argument("val_ids")

    for cname in ("train_ae", "train_t2m"):
        pt = sub.add_parser(cname)
        pt.add_argument("name")
        pt.add_argument("--train-ids", required=True)
        pt.add_argument("--val-ids", required=True)
        pt.add_argument("--target", choices=["nsa", "ours"], required=True)
        pt.add_argument("--rel-mode", choices=["plain", "rel_mask", "rel_ambient", "rel_shuffled"], default="plain")
        pt.add_argument("--pose-folder", default="ours_v1")
        pt.add_argument("--steps", type=int, default=2000)
        pt.add_argument("--seed", type=int, default=0)

    pe = sub.add_parser("eval_all")
    pe.add_argument("runs", nargs="+")
    pe.add_argument("--pose-folder", default="ours_v1")

    args = p.parse_args()
    if args.cmd == "cache_text":
        cache_text_embeddings(args.train_ids, args.val_ids)
    elif args.cmd == "train_ae":
        train_ae(args)
    elif args.cmd == "train_t2m":
        train_t2m(args)
    else:
        eval_all(args.runs, args.pose_folder)


if __name__ == "__main__":
    main()
