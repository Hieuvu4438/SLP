"""HAC-RelFlow: Holistic Articulator-Coupled Reliability-Guided Rectified Flow for 3D Sign Language Production.

Directly exploits the holistic pseudo-GT (`ours_v3`) advances that prior SLP generators (SOKE, MaDiS, SEEL,
SignSparK, M3T) cannot leverage:
  1. Factorized 4-Articulator Stream Architecture (Body/Head 30D, Left Hand 45D, Right Hand 45D, Face/Mouthings 13D)
     with interleaved Temporal Self-Attention, Cross-Articulator Spatial Coupling, and Word-Level Cross-Attention
     to frozen `google/mt5-base` token sequences.
  2. Per-Articulator Ambient Reliability Gating + Quality Conditioning (requesting reliable=1, unoccluded=1 at inference):
       - Body/Depth (0:30): Ambient noise-time window t >= 0.65 * doubt_body
       - Hands (30:120): Mask flagged blur/occlusion frames (hand_state == 2) + continuous exp(-doubt_hand/6)
       - Face/Mouthings (120:133): Occlusion-aware Ambient gate t >= 0.70 * face_occ_mouth
  3. Differentiable 3D Kinematic + Place-of-Articulation Contact + 3D Mouthing-Aperture Auxiliary Loss on the implied
     clean sample x1_hat = x_t - t * v_pred via GPU `Arms` FK and 144-vertex `FastSMPLXFace` LBS (< 1.5 ms/batch).

Fairly compares (3 seeds, strictly text-only self-predicted duration, non-circular holistic evaluation):
  - flat_plain      : Flat Transformer baseline (NSA vs Ours_v3 -> isolates pure Label Effect)
  - hac_plain       : 4-Stream Cross-Articulator + Token Cross-Attn (no reliability gate, no 3D geom loss)
  - hac_geom_plain  : + Differentiable 3D Kinematic/Contact/Mouthing Loss (no reliability gate)
  - hac_rel_shuf    : Full HAC-RelFlow with SHUFFLED reliability maps (strict falsification control!)
  - hac_rel_full    : Full HAC-RelFlow (4-Stream + Token Cross-Attn + Ambient Articulator Reliability + 3D Geom Loss)

Usage:
  hac_relflow.py cache_tokens <train_ids> <val_ids>
  hac_relflow.py train <run_name> --target {nsa,ours_v3} --arch {flat,hac} --rel-mode {plain,rel_full,rel_shuffled} [--geom-w 0.5] --seed 0
  hac_relflow.py eval  <run_name> [<run_name> ...] [--pose-folder ours_v3]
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
from fit import Arms, rotation  # noqa: E402
from fit_face import FastSMPLXFace  # noqa: E402
from schema import load_slp_sidecar  # noqa: E402
from shape_noise import default_hand  # noqa: E402
from slp.data.sign_smplx import feats133  # noqa: E402
from slp.evaluation.smplx_fk import SMPLXJoints, soke_stats  # noqa: E402

HAC_OUT = OUT / "hac_relflow"
TOK_CACHE = HAC_OUT / "text_tokens_mt5.npz"

STREAMS = [(0, 30), (30, 75), (75, 120), (120, 133)]  # Body/Head, L-Hand, R-Hand, Face/Mouthings


def cache_token_sequences(train_ids_file, val_ids_file, max_len=48):
    """Cache frozen google/mt5-base token-level hidden states [L, 768] + pooled [768] for cross-attention."""
    from transformers import AutoTokenizer, MT5EncoderModel

    HAC_OUT.mkdir(parents=True, exist_ok=True)
    tr_ids = set(Path(train_ids_file).read_text().split())
    va_ids = set(Path(val_ids_file).read_text().split())
    texts = {}
    for split, want in (("train", tr_ids), ("val", va_ids)):
        for c in corpus("how2sign", split):
            if c["name"] in want:
                texts[c["name"]] = c["text"]
    print(f"Caching token-level google/mt5-base embeddings for {len(texts)} sentences...", flush=True)
    tok = AutoTokenizer.from_pretrained("google/mt5-base", local_files_only=True)
    enc = MT5EncoderModel.from_pretrained("google/mt5-base", local_files_only=True).cuda().eval()
    out = {}
    names_l = sorted(texts)
    with torch.inference_mode():
        for a in range(0, len(names_l), 32):
            bn = names_l[a : a + 32]
            bt = tok([texts[n] for n in bn], padding=True, truncation=True, max_length=max_len, return_tensors="pt").to("cuda")
            h = enc(**bt).last_hidden_state.float()  # [B, L, 768]
            m = bt["attention_mask"]
            for i, n in enumerate(bn):
                L = int(m[i].sum().item())
                out[n] = h[i, :L].cpu().numpy().astype(np.float16)
    np.savez_compressed(TOK_CACHE, **out)
    print(f"Saved {len(out)} token sequences to {TOK_CACHE} ({TOK_CACHE.stat().st_size / 1e6:.1f} MB)", flush=True)


def load_holistic_clip(target_kind, split, cid, pose_folder="ours_v3", require_uncertainty=False):
    """Load SOKE-normalized [T, 133] pose + 4-articulator reliability arrays:
      body_doubt [T] in [0,1], hand_bad [T,2] bool, hand_doubt [T,2] in [0,1], face_occ [T] in [0,1].
    """
    mean, std = soke_stats()
    if target_kind == "nsa":
        c_map = getattr(load_holistic_clip, f"_cmap_{split}", None)
        if c_map is None:
            c_map = {c["name"]: c["fit"] for c in corpus("how2sign", split)}
            setattr(load_holistic_clip, f"_cmap_{split}", c_map)
        p = c_map.get(cid)
        if p is None or not p.exists():
            return None
        d = pickle.load(open(p, "rb"))
        x = (feats133(d) - mean) / std
        T = len(x)
        hand_bad = np.zeros((T, 2), bool)
        kp_p = OUT / f"observations/how2sign/{split}/points/{cid}.npz"
        if kp_p.exists():
            cnf = np.load(kp_p)["conf"]
            m = min(T, len(cnf))
            seen_r = np.stack([cnf[:m, 91:112].mean(1) > 2.5, cnf[:m, 112:133].mean(1) > 2.5], 1)
            def_h = np.stack([default_hand(np.asarray(d[f"smplx_{z}hand_pose"]))[1][:m] for z in "lr"], 1)
            hand_bad[:m] = seen_r & def_h
        return (
            x.astype(np.float32),
            np.full(T, 0.5, np.float32),
            hand_bad,
            np.zeros((T, 2), np.float32),
            np.zeros(T, np.float32),
        )

    p = OUT / f"poses/{pose_folder}/how2sign/{split}/{cid}.pkl"
    if not p.exists():
        return None
    d = pickle.load(open(p, "rb"))
    x = (feats133(d) - mean) / std
    body_doubt, hand_bad, dh, face_occ = load_slp_sidecar(d, require_uncertainty=require_uncertainty)
    return x.astype(np.float32), body_doubt, hand_bad, dh, face_occ


class FlatCrossFlowNet(nn.Module):
    """Flat 133D Transformer Flow baseline WITH token-level mT5 cross-attention (fair baseline against HAC)."""

    def __init__(self, d_text=768, d=256, n_layers=5, heads=4):
        super().__init__()
        self.x_in = nn.Linear(133, d)
        self.t_emb = nn.Sequential(nn.Linear(64, d), nn.SiLU(), nn.Linear(d, d))
        self.txt_proj = nn.Sequential(nn.Linear(d_text, d), nn.LayerNorm(d), nn.GELU())
        self.dur_head = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1))
        self.register_buffer("freq", torch.exp(torch.linspace(np.log(0.02), np.log(3.0), d // 2)))
        self.register_buffer("tfreq", torch.exp(torch.linspace(0.0, np.log(100.0), 32)))
        layer = nn.TransformerDecoderLayer(d, heads, 4 * d, 0.1, "gelu", batch_first=True, norm_first=True)
        self.net = nn.TransformerDecoder(layer, n_layers)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 133))

    def predict_duration(self, txt_tok, txt_pad):
        h = self.txt_proj(txt_tok)
        m = (~txt_pad)[..., None].float()
        pooled = (h * m).sum(1) / m.sum(1).clamp(min=1.0)
        return self.dur_head(pooled).squeeze(-1)

    def forward(self, x_t, t_noise, txt_tok, txt_pad, rel_q=None, pad=None):
        B, T, _ = x_t.shape
        pos = torch.arange(T, device=x_t.device, dtype=x_t.dtype)[None, :, None] * self.freq
        pe = torch.cat([pos.sin(), pos.cos()], -1)
        tf = t_noise[:, None] * self.tfreq[None]
        te = self.t_emb(torch.cat([tf.sin(), tf.cos()], -1))[:, None]
        mem = self.txt_proj(txt_tok)
        h = self.x_in(x_t) + pe + te
        h = self.net(h, mem, tgt_key_padding_mask=pad, memory_key_padding_mask=txt_pad)
        return self.out(h)


class ArticulatorCoupledBlock(nn.Module):
    """One HAC block: (1) Per-stream Temporal Self-Attn -> (2) Cross-Articulator Spatial Coupling -> (3) Word Cross-Attn -> (4) FFN."""

    def __init__(self, d=192, heads=4, drop=0.1):
        super().__init__()
        self.norm_t = nn.LayerNorm(d)
        self.attn_t = nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True)
        self.norm_s = nn.LayerNorm(d)
        self.attn_s = nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True)
        self.norm_c = nn.LayerNorm(d)
        self.attn_c = nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True)
        self.norm_f = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, 3 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(3 * d, d), nn.Dropout(drop))
        # AdaLN-Zero style conditioning gate from (t_noise, stream reliability)
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(d, 4 * d))
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)

    def forward(self, h, cond, mem, pad, txt_pad):
        """h: [B, T, 4, d], cond: [B, T, 4, d], mem: [B, L, d], pad: [B, T], txt_pad: [B, L]."""
        B, T, S, D = h.shape
        g1, g2, g3, g4 = self.ada(cond).chunk(4, dim=-1)  # each [B, T, 4, D]

        # 1) Temporal Self-Attention independently per articulator stream [B*4, T, D]
        ht = self.norm_t(h).permute(0, 2, 1, 3).reshape(B * S, T, D)
        pad_s = pad[:, None, :].expand(B, S, T).reshape(B * S, T) if pad is not None else None
        dt, _ = self.attn_t(ht, ht, ht, key_padding_mask=pad_s, need_weights=False)
        h = h + (1.0 + g1) * dt.reshape(B, S, T, D).permute(0, 2, 1, 3)

        # 2) Cross-Articulator Spatial Coupling across the 4 streams at each frame [B*T, 4, D]
        hs = self.norm_s(h).reshape(B * T, S, D)
        ds, _ = self.attn_s(hs, hs, hs, need_weights=False)
        h = h + (1.0 + g2) * ds.reshape(B, T, S, D)

        # 3) Word-Level Cross-Attention (each articulator stream attends independently to words!) [B, T*4, D] -> [B, L, D]
        hc = self.norm_c(h).reshape(B, T * S, D)
        dc, _ = self.attn_c(hc, mem, mem, key_padding_mask=txt_pad, need_weights=False)
        h = h + (1.0 + g3) * dc.reshape(B, T, S, D)

        # 4) FFN
        h = h + (1.0 + g4) * self.ffn(self.norm_f(h))
        return h


class HACRelFlowNet(nn.Module):
    """Holistic Articulator-Coupled Reliability-Guided Rectified Flow Transformer."""

    def __init__(self, d_text=768, d=192, n_layers=4, heads=4, use_rel_cond=True):
        super().__init__()
        self.use_rel_cond = use_rel_cond
        self.stream_in = nn.ModuleList([nn.Linear(b - a, d) for a, b in STREAMS])
        self.stream_out = nn.ModuleList([nn.Sequential(nn.LayerNorm(d), nn.Linear(d, b - a)) for a, b in STREAMS])
        self.stream_emb = nn.Parameter(torch.randn(1, 1, 4, d) * 0.02)
        self.rel_emb = nn.Sequential(nn.Linear(1, d), nn.SiLU(), nn.Linear(d, d))
        self.t_emb = nn.Sequential(nn.Linear(64, d), nn.SiLU(), nn.Linear(d, d))
        self.txt_proj = nn.Sequential(nn.Linear(d_text, d), nn.LayerNorm(d), nn.GELU())
        self.dur_head = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1))
        self.register_buffer("freq", torch.exp(torch.linspace(np.log(0.02), np.log(3.0), d // 2)))
        self.register_buffer("tfreq", torch.exp(torch.linspace(0.0, np.log(100.0), 32)))
        self.blocks = nn.ModuleList([ArticulatorCoupledBlock(d, heads, 0.1) for _ in range(n_layers)])

    def predict_duration(self, txt_tok, txt_pad):
        h = self.txt_proj(txt_tok)
        m = (~txt_pad)[..., None].float()
        pooled = (h * m).sum(1) / m.sum(1).clamp(min=1.0)
        return self.dur_head(pooled).squeeze(-1)

    def forward(self, x_t, t_noise, txt_tok, txt_pad, rel_q=None, pad=None):
        """x_t [B,T,133], t_noise [B], rel_q [B,T,4] per-stream reliability in [0,1]."""
        B, T, _ = x_t.shape
        pos = torch.arange(T, device=x_t.device, dtype=x_t.dtype)[None, :, None] * self.freq
        pe = torch.cat([pos.sin(), pos.cos()], -1)[:, :, None, :]  # [1, T, 1, d]
        tf = t_noise[:, None] * self.tfreq[None]
        te = self.t_emb(torch.cat([tf.sin(), tf.cos()], -1))[:, None, None, :]  # [B, 1, 1, d]

        h = torch.stack([self.stream_in[i](x_t[:, :, a:b]) for i, (a, b) in enumerate(STREAMS)], dim=2)  # [B, T, 4, d]
        h = h + pe + self.stream_emb
        if self.use_rel_cond and rel_q is not None:
            cond = te + self.rel_emb(rel_q[..., None])
        else:
            cond = te.expand(B, T, 4, -1)

        mem = self.txt_proj(txt_tok)
        for blk in self.blocks:
            h = blk(h, cond, mem, pad, txt_pad)
        return torch.cat([self.stream_out[i](h[:, :, i]) for i in range(4)], dim=-1)


class DifferentiableHolisticLoss(nn.Module):
    """Fast GPU differentiable 3D Kinematic + Place-of-Articulation Contact + 3D Mouth-Aperture Auxiliary Loss."""

    def __init__(self, device="cuda"):
        super().__init__()
        self.arms = Arms(device)
        self.face = FastSMPLXFace(device=device)
        mean, std = soke_stats()
        self.register_buffer("mean", torch.from_numpy(np.asarray(mean, np.float32)).to(device))
        self.register_buffer("std", torch.from_numpy(np.asarray(std, np.float32)).to(device))

    def forward(self, x1_hat_norm, x1_gt_norm, t_noise, body_doubt, face_occ, valid_mask):
        """Compute low-noise weighted 3D kinematic, contact PoA, and 3D mouthing aperture loss."""
        B, T, _ = x1_hat_norm.shape
        # Weight heavily toward clean end of flow trajectory (1 - t)^2 where x1_hat is geometrically sharp
        wt = ((1.0 - t_noise) ** 2)[:, None] * valid_mask.float()  # [B, T]
        if wt.sum() < 1e-4:
            return torch.tensor(0.0, device=x1_hat_norm.device)

        x_p = x1_hat_norm * self.std + self.mean
        x_g = x1_gt_norm * self.std + self.mean

        # 1) Differentiable Arms FK -> 3D [nose, eyes, ears, shoulders, elbows, wrists] (11 joints)
        vp = x_p[:, :, :30].reshape(B * T, 10, 3)
        vg = x_g[:, :, :30].reshape(B * T, 10, 3)
        pp, gp = self.arms(rotation(vp))
        with torch.no_grad():
            pg, gg = self.arms(rotation(vg))
        pp = pp.reshape(B, T, 11, 3)
        pg = pg.reshape(B, T, 11, 3)
        gp = gp.reshape(B, T, 2, 3, 3)
        gg = gg.reshape(B, T, 2, 3, 3)

        # Reliability-weighted 3D wrist & elbow position + palm orientation loss
        wb = wt * (1.0 - 0.65 * body_doubt)
        loss_3d = (((pp[:, :, [0, 7, 8, 9, 10]] - pg[:, :, [0, 7, 8, 9, 10]]) ** 2).sum(-1).mean(-1) * wb).sum() / wb.sum().clamp(min=1.0)
        loss_palm = (((gp - gg) ** 2).sum((-1, -2)).mean(-1) * wb).sum() / wb.sum().clamp(min=1.0)

        # 2) Place-of-Articulation Contact Proximity Loss (hand-to-face & hand-to-hand when ref < 18 cm!)
        d_lf_p = (pp[:, :, 9] - pp[:, :, 0]).norm(dim=-1)
        d_rf_p = (pp[:, :, 10] - pp[:, :, 0]).norm(dim=-1)
        d_hh_p = (pp[:, :, 9] - pp[:, :, 10]).norm(dim=-1)
        with torch.no_grad():
            d_lf_g = (pg[:, :, 9] - pg[:, :, 0]).norm(dim=-1)
            d_rf_g = (pg[:, :, 10] - pg[:, :, 0]).norm(dim=-1)
            d_hh_g = (pg[:, :, 9] - pg[:, :, 10]).norm(dim=-1)
            w_lf = torch.exp(-((d_lf_g / 0.18) ** 2))
            w_rf = torch.exp(-((d_rf_g / 0.18) ** 2))
            w_hh = torch.exp(-((d_hh_g / 0.16) ** 2))
        c_err = w_lf * (d_lf_p - d_lf_g) ** 2 + w_rf * (d_rf_p - d_rf_g) ** 2 + w_hh * (d_hh_p - d_hh_g) ** 2
        loss_contact = (c_err * wb).sum() / wb.sum().clamp(min=1.0)

        # 3) 3D Wrist Velocity Consistency (suppresses >6 Hz jitter while keeping crisp peaks!)
        if T > 1:
            wv = wb[:, 1:] * wb[:, :-1]
            dp = pp[:, 1:, 9:11] - pp[:, :-1, 9:11]
            dg = pg[:, 1:, 9:11] - pg[:, :-1, 9:11]
            loss_vel = (((dp - dg) ** 2).sum(-1).mean(-1) * wv).sum() / wv.sum().clamp(min=1.0)
        else:
            loss_vel = torch.tensor(0.0, device=x_p.device)

        # 4) Differentiable 144-Vertex 3D Mouthing Aperture & Width Loss (gated by 1 - face_occ!)
        wf = wt * (1.0 - 0.90 * face_occ)
        z3 = torch.zeros(B * T, 3, device=x_p.device)
        Lp = self.face(z3, x_p[:, :, 120:123].reshape(B * T, 3), x_p[:, :, 123:133].reshape(B * T, 10)).reshape(B, T, 51, 3)
        with torch.no_grad():
            Lg = self.face(z3, x_g[:, :, 120:123].reshape(B * T, 3), x_g[:, :, 123:133].reshape(B * T, 10)).reshape(B, T, 51, 3)
        m_open_p = (Lp[:, :, 45] - Lp[:, :, 49]).norm(dim=-1)
        m_open_g = (Lg[:, :, 45] - Lg[:, :, 49]).norm(dim=-1)
        m_wid_p = (Lp[:, :, 31] - Lp[:, :, 37]).norm(dim=-1)
        m_wid_g = (Lg[:, :, 31] - Lg[:, :, 37]).norm(dim=-1)
        # Scale by 100 (cm units -> balanced gradient with arm 3D loss)
        loss_mouth = ((((m_open_p - m_open_g) ** 2 + 0.5 * (m_wid_p - m_wid_g) ** 2) * 100.0) * wf).sum() / wf.sum().clamp(min=1.0)

        return 12.0 * loss_3d + 0.20 * loss_palm + 18.0 * loss_contact + 10.0 * loss_vel + 2.5 * loss_mouth


def ambient_articulator_weights(body_doubt, hand_bad, hand_doubt, face_occ, t_noise, rel_mode):
    """Per-articulator Ambient Diffusion reliability weighting [B, T, 133]."""
    B, T = body_doubt.shape
    w = torch.ones(B, T, 133, device=body_doubt.device)
    if rel_mode == "plain":
        return w
    # 1) Body/Depth (0:30): Ambient noise-time gating t >= 0.65 * body_doubt
    g_body = 0.15 + 0.85 * (t_noise[:, None] >= 0.65 * body_doubt).float()
    w[:, :, 0:30] *= g_body[..., None]
    # 2) Hands (30:75, 75:120): Mask state==2 + continuous confidence
    w[:, :, 30:75] *= ((~hand_bad[:, :, 0]).float() * torch.exp(-0.8 * hand_doubt[:, :, 0]))[..., None]
    w[:, :, 75:120] *= ((~hand_bad[:, :, 1]).float() * torch.exp(-0.8 * hand_doubt[:, :, 1]))[..., None]
    # 3) Face/Mouthings (120:133): Occlusion-aware Ambient gate t >= 0.70 * face_occ_mouth
    g_face = 0.10 + 0.90 * (t_noise[:, None] >= 0.70 * face_occ).float()
    w[:, :, 120:133] *= g_face[..., None]
    return w


def train_model(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    tok_db = np.load(TOK_CACHE)
    tr_ids = [cid for cid in Path(args.train_ids).read_text().split() if cid in tok_db]
    va_ids = [cid for cid in Path(args.val_ids).read_text().split() if cid in tok_db]
    req_u = (args.rel_mode != "plain") and (args.target != "nsa")
    tr_data = [(cid, tok_db[cid].astype(np.float32), *r) for cid in tr_ids if (r := load_holistic_clip(args.target, "train", cid, args.pose_folder, require_uncertainty=req_u)) is not None]
    va_data = [(cid, tok_db[cid].astype(np.float32), *r) for cid in va_ids if (r := load_holistic_clip(args.target, "val", cid, args.pose_folder, require_uncertainty=False)) is not None]
    print(f"[HAC-RelFlow {args.name}] target={args.target} arch={args.arch} rel={args.rel_mode} geom_w={args.geom_w} seed={args.seed} | train={len(tr_data)} val={len(va_data)}", flush=True)

    use_rc = (args.rel_mode in ("rel_full", "rel_shuffled")) and (not args.no_rel_cond)
    if args.arch == "flat":
        net = FlatCrossFlowNet(d_text=tr_data[0][1].shape[1]).cuda()
    else:
        net = HACRelFlowNet(d_text=tr_data[0][1].shape[1], use_rel_cond=use_rc).cuda()
    n_params = sum(p.numel() for p in net.parameters()) / 1e6
    print(f"  Model parameters: {n_params:.2f} M", flush=True)

    geom_loss_fn = DifferentiableHolisticLoss("cuda") if args.geom_w > 0 else None
    opt = torch.optim.AdamW(net.parameters(), 3e-4, weight_decay=0.02)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, 1e-5)
    rng = np.random.default_rng(args.seed)
    MAX_T = 192
    t0 = time.time()

    for step in range(1, args.steps + 1):
        idxs = rng.integers(0, len(tr_data), size=20)
        B = len(idxs)
        lens = [min(len(tr_data[i][2]), MAX_T) for i in idxs]
        Tm = max(lens)
        tlens = [len(tr_data[i][1]) for i in idxs]
        Lm = max(tlens)

        X1 = np.zeros((B, Tm, 133), np.float32)
        BD = np.zeros((B, Tm), np.float32)
        HB = np.zeros((B, Tm, 2), bool)
        HD = np.zeros((B, Tm, 2), np.float32)
        FO = np.zeros((B, Tm), np.float32)
        PAD = np.ones((B, Tm), bool)
        TXT = np.zeros((B, Lm, tr_data[0][1].shape[1]), np.float32)
        TPAD = np.ones((B, Lm), bool)
        DUR = np.array([np.log(max(len(tr_data[i][2]), 16)) for i in idxs], np.float32)

        for bi, i in enumerate(idxs):
            L = lens[bi]
            X1[bi, :L] = tr_data[i][2][:L]
            if args.rel_mode == "rel_shuffled":
                j = int(rng.integers(len(tr_data)))
                bd_s, hb_s, hd_s, fo_s = tr_data[j][3], tr_data[j][4], tr_data[j][5], tr_data[j][6]
                k_ = np.minimum(np.arange(L), len(bd_s) - 1)
                BD[bi, :L], HB[bi, :L], HD[bi, :L], FO[bi, :L] = bd_s[k_], hb_s[k_], hd_s[k_], fo_s[k_]
            else:
                BD[bi, :L], HB[bi, :L], HD[bi, :L], FO[bi, :L] = tr_data[i][3][:L], tr_data[i][4][:L], tr_data[i][5][:L], tr_data[i][6][:L]
            PAD[bi, :L] = False
            Lt = tlens[bi]
            TXT[bi, :Lt] = tr_data[i][1][:Lt]
            TPAD[bi, :Lt] = False

        X1_t = torch.from_numpy(X1).cuda()
        BD_t = torch.from_numpy(BD).cuda()
        HB_t = torch.from_numpy(HB).cuda()
        HD_t = torch.from_numpy(HD).cuda()
        FO_t = torch.from_numpy(FO).cuda()
        PAD_t = torch.from_numpy(PAD).cuda()
        TXT_t = torch.from_numpy(TXT).cuda()
        TPAD_t = torch.from_numpy(TPAD).cuda()
        DUR_t = torch.from_numpy(DUR).cuda()

        t_n = torch.rand(B, device="cuda")
        x0 = torch.randn_like(X1_t)
        xt = (1.0 - t_n[:, None, None]) * X1_t + t_n[:, None, None] * x0
        v_tgt = x0 - X1_t

        # Per-articulator quality conditioning [B, Tm, 4] with 15% drop for CFG
        rq = None
        if use_rc:
            q_body = 1.0 - BD_t
            q_lh = (~HB_t[:, :, 0]).float() * torch.exp(-0.8 * HD_t[:, :, 0])
            q_rh = (~HB_t[:, :, 1]).float() * torch.exp(-0.8 * HD_t[:, :, 1])
            q_face = 1.0 - FO_t
            rq = torch.stack([q_body, q_lh, q_rh, q_face], dim=-1)
            drop = torch.rand(B, 1, 1, device="cuda") < 0.15
            rq = torch.where(drop, torch.full_like(rq, 0.5), rq)

        v_pred = net(xt, t_n, TXT_t, TPAD_t, rq, PAD_t)
        w = ambient_articulator_weights(BD_t, HB_t, HD_t, FO_t, t_n, args.rel_mode) * (~PAD_t)[..., None].float()
        # Slightly boost face/mouthing channel weight so 13 dims aren't swamped by 90 hand dims!
        w[:, :, 120:133] *= 2.0
        loss_flow = (((v_pred - v_tgt) ** 2) * w).sum() / w.sum().clamp(min=1.0)
        loss_dur = F.l1_loss(net.predict_duration(TXT_t, TPAD_t), DUR_t)
        loss = loss_flow + 0.10 * loss_dur

        loss_g = torch.tensor(0.0, device="cuda")
        if geom_loss_fn is not None:
            x1_hat = (xt - t_n[:, None, None] * v_pred).clamp(-8.0, 8.0)
            eff_bd = BD_t if args.rel_mode != "plain" else torch.zeros_like(BD_t)
            eff_fo = FO_t if args.rel_mode != "plain" else torch.zeros_like(FO_t)
            loss_g = geom_loss_fn(x1_hat, X1_t, t_n, eff_bd, eff_fo, ~PAD_t)
            loss = loss + args.geom_w * loss_g

        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 500 == 0 or step == args.steps:
            print(f"  step {step:4d}/{args.steps} | flow={float(loss_flow):.4f} geom={float(loss_g):.4f} dur={float(loss_dur):.4f} ({time.time()-t0:.1f}s)", flush=True)

    # Strictly text-only sampling on val (self-predicted duration, 25 Heun/Euler steps, requesting reliable=1.0!)
    out_dir = HAC_OUT / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    net.eval()
    preds = {}
    gen = torch.Generator(device="cuda").manual_seed(args.seed + 2000)
    with torch.no_grad():
        for cid, txt_np, _, _, _, _, _ in va_data:
            txt_t = torch.from_numpy(txt_np[None]).cuda()
            tpad_t = torch.zeros(1, len(txt_np), dtype=torch.bool, device="cuda")
            T_hat = int(np.clip(round(float(torch.exp(net.predict_duration(txt_t, tpad_t)).item())), 32, 240))
            x = torch.randn(1, T_hat, 133, device="cuda", generator=gen)
            rq_hi = torch.ones(1, T_hat, 4, device="cuda") if use_rc else None
            rq_mid = torch.full((1, T_hat, 4), 0.5, device="cuda") if use_rc else None
            n_steps = 25
            ts = torch.linspace(1.0, 0.0, n_steps + 1, device="cuda")
            for k in range(n_steps):
                dt = ts[k] - ts[k + 1]
                v = net(x, ts[k : k + 1], txt_t, tpad_t, rq_hi, None)
                if use_rc and args.rel_cfg > 1.0:
                    v_u = net(x, ts[k : k + 1], txt_t, tpad_t, rq_mid, None)
                    v = v_u + args.rel_cfg * (v - v_u)
                x = x - dt * v
            preds[cid] = x[0].cpu().numpy().astype(np.float32)

    np.savez_compressed(out_dir / "val_preds.npz", **preds)
    (out_dir / "meta.json").write_text(json.dumps(vars(args) | dict(n_params_m=round(n_params, 2), n_val=len(preds)), indent=2))
    print(f"Saved {len(preds)} text-only val predictions -> {out_dir}", flush=True)


def eval_runs(run_names, pose_folder="ours_v3"):
    """Comprehensive non-circular holistic evaluation on unseen signers 1-3 (84 clean clips):
      1. Cross-reference shared-path DTW-SL against BOTH NSA and Ours_v3 (Arm, Palm, Fing, Contact, Mouth, Head)
      2. Independent Two-Camera GT movement realism (XY/Z SD vs real 2-Cam human SD)
      3. Non-manual Mouthing Dynamics ratio (Msp), Head motion SD, Hand-Flash%, and >6 Hz Jitter!
    """
    from against_two_cameras import names, reference
    from scipy.signal import butter, filtfilt
    from scipy.spatial.transform import Rotation
    from slp.evaluation.metrics import dtw_path, palm_frames

    torch.set_num_threads(8)
    fk = SMPLXJoints("cpu", load_stats=True)
    fm = FastSMPLXFace(device="cpu")
    mean, std = soke_stats()
    b_hp, a_hp = butter(2, 6.0 / 12.0, btype="high")

    val_cids = [c["name"] for c in names() if how2sign_signer(c["name"]) in (1, 2, 3) and c["name"] != "3HCjTYIijec_9-2-rgb_front"]
    print(f"Holistic non-circular T2M evaluation on {len(val_cids)} clean unseen-signer How2Sign val clips")

    # Compute independent Two-Camera GT movement SDs
    tc_z, tc_xy = [], []
    for cid in val_cids:
        _, Y, ok = reference(cid)
        both = ok[:, :2].all(1)
        for wi in (4, 5):
            m = ok[:, wi] & both
            if m.sum() > 24:
                rel = (Y - Y[:, :2].mean(1, keepdims=True))[m, wi]
                rel -= rel.mean(0)
                tc_z.append(rel[:, 2].std() * 100.0)
                tc_xy.append(np.sqrt(0.5 * (rel[:, 0].var() + rel[:, 1].var())) * 100.0)
    print(f"  Independent 2-Camera GT wrist movement SD (median): XY={np.median(tc_xy):.2f} cm, Depth={np.median(tc_z):.2f} cm")

    def _feat_pack(x_norm):
        x2 = x_norm[::2]
        j, l, r = (v.numpy() for v in fk(x2, normalised=True))
        ew = j[:, [18, 19, 20, 21]] - j[:, [16, 17]].mean(1, keepdims=True)
        ew_c = (ew - ew.mean(0)).reshape(len(ew), -1)
        nose = j[:, 55]
        cont = np.stack([
            np.linalg.norm(j[:, 20] - nose, axis=-1),
            np.linalg.norm(j[:, 21] - nose, axis=-1),
            np.linalg.norm(j[:, 20] - j[:, 21], axis=-1),
        ], 1)
        lh, rh = l - l[:, :1], r - r[:, :1]
        lf, rf = palm_frames(lh), palm_frames(rh)
        pnorm = np.stack([lf[:, :, 2], rf[:, :, 2]], 1)
        tips = np.concatenate([(lh @ lf)[:, [4, 8, 12, 16, 20]], (rh @ rf)[:, [4, 8, 12, 16, 20]]], 1)
        xr = x2 * std + mean
        bp = xr[:, :30].reshape(len(xr), 10, 3)
        R_h = Rotation.from_rotvec(bp[:, 0]).as_matrix() @ Rotation.from_rotvec(bp[:, 3]).as_matrix()
        with torch.no_grad():
            L3 = fm(torch.zeros(len(xr), 3), torch.from_numpy(xr[:, 120:123].astype(np.float32)), torch.from_numpy(xr[:, 123:133].astype(np.float32))).numpy()
        m_in = np.linalg.norm(L3[:, 45] - L3[:, 49], axis=-1) * 1000.0
        m_wid = np.linalg.norm(L3[:, 31] - L3[:, 37], axis=-1) * 1000.0
        return dict(ew=ew_c, cont=cont, pnorm=pnorm, tips=tips, R_h=R_h, m_in=m_in, m_wid=m_wid)

    refs = {"nsa": {}, "ours": {}}
    for cid in val_cids:
        for rk, tk in (("nsa", "nsa"), ("ours", "ours_v3")):
            ld = load_holistic_clip(tk, "val", cid, pose_folder)
            if ld is not None:
                refs[rk][cid] = (_feat_pack(ld[0]), ld[4][::2])

    def _score_ref(fp, ref_pack, occ_ref):
        c_arm = np.linalg.norm(fp["ew"][:, None] - ref_pack["ew"][None], axis=-1) / np.sqrt(4)
        c_palm = np.degrees(np.arccos(np.clip((fp["pnorm"][:, None] * ref_pack["pnorm"][None]).sum(-1), -1.0, 1.0))).mean(-1)
        c_fng = np.linalg.norm(fp["tips"][:, None] - ref_pack["tips"][None], axis=-1).mean(-1)
        w_n = np.exp(-ref_pack["cont"] / 0.22)
        w_n = w_n / np.maximum(w_n.sum(-1, keepdims=True), 1e-6)
        c_cnt = (np.abs(fp["cont"][:, None] - ref_pack["cont"][None]) * w_n[None]).sum(-1)
        tr = np.einsum("tik,sjk,ij->ts", fp["R_h"], ref_pack["R_h"], np.eye(3))
        c_hed = np.degrees(np.arccos(np.clip((tr - 1.0) * 0.5, -1.0, 1.0)))
        c_mth = np.abs(fp["m_in"][:, None] - ref_pack["m_in"][None])
        tot = c_arm / 0.10 + c_palm / 45.0 + c_fng / 0.05 + 0.5 * c_cnt / 0.10
        pi, ti = dtw_path(tot)
        lp = max(len(fp["ew"]), len(ref_pack["ew"])) / max(min(len(fp["ew"]), len(ref_pack["ew"])), 1)
        vis = occ_ref[ti] < 0.25
        m_err = float(c_mth[pi, ti][vis].mean() if vis.sum() >= 3 else c_mth[pi, ti].mean()) * lp
        near = (ref_pack["cont"][ti] < 0.20).any(-1)
        cnt_err = 100.0 * float(c_cnt[pi, ti][near].mean() if near.any() else c_cnt[pi, ti].mean()) * lp
        msp = float(fp["m_in"].std()) / max(float(ref_pack["m_in"].std()), 0.5)
        return (
            100.0 * float(c_arm[pi, ti].mean()) * lp,
            float(c_palm[pi, ti].mean()) * lp,
            100.0 * float(c_fng[pi, ti].mean()) * lp,
            cnt_err, m_err,
            float(c_hed[pi, ti].mean()) * lp,
            msp,
        )

    print("\n" + "=" * 158)
    print(f"{'Run':28s} | {'vsNSA Arm/Plm/Fng/Cnt/Mth/Hed':>30s} | {'vsV3 Arm/Plm/Fng/Cnt/Mth/Hed':>30s} | {'Z/XYsd':>9s} {'Msp':>4s} {'LenR':>4s} | {'Flsh%':>5s} {'Jit>6':>5s}")
    print("-" * 158)

    groups = {}
    for rn in run_names:
        rdir = HAC_OUT / rn
        meta = json.loads((rdir / "meta.json").read_text())
        preds = np.load(rdir / "val_preds.npz")
        r_nsa, r_v3, zs, xys, lrs, fls, jts = [], [], [], [], [], [], []
        for cid in val_cids:
            if cid not in preds:
                continue
            xn = preds[cid]
            j, _, _ = (v.numpy() for v in fk(xn, normalised=True))
            wr = (j[:, [20, 21]] - j[:, [16, 17]].mean(1, keepdims=True)) * 100.0
            wc = wr - wr.mean(0, keepdims=True)
            zs.append(float(wc[:, :, 2].std()))
            xys.append(float(np.sqrt(0.5 * (wc[:, :, 0].var() + wc[:, :, 1].var()))))
            if len(wr) > 15:
                jts.append(float(np.sqrt((filtfilt(b_hp, a_hp, wr, axis=0) ** 2).mean())))
            xr = xn * std + mean
            fl = ((np.abs(np.diff(np.linalg.norm(xr[:, 30:75], axis=-1))) > 1.5).mean() + (np.abs(np.diff(np.linalg.norm(xr[:, 75:120], axis=-1))) > 1.5).mean()) * 50.0
            fls.append(float(fl))
            f_ref, _, _ = reference(cid)
            lrs.append(len(xn) / max(int(f_ref.max()) + 1, 1))
            fp = _feat_pack(xn)
            if cid in refs["nsa"]:
                r_nsa.append(_score_ref(fp, *refs["nsa"][cid]))
            if cid in refs["ours"]:
                r_v3.append(_score_ref(fp, *refs["ours"][cid]))
        mn = np.mean(r_nsa, 0)
        mv = np.mean(r_v3, 0)
        row = list(mn[:6]) + list(mv[:6]) + [float(np.median(zs)), float(np.median(xys)), float(mv[6]), float(np.mean(lrs)), float(np.mean(fls)), float(np.mean(jts))]
        gkey = (
            f"{meta['target']}_{meta['arch']}_{meta['rel_mode']}_g{meta['geom_w']}"
            f"_rc{meta.get('rel_cfg', 1.0)}_nrc{int(meta.get('no_rel_cond', False))}"
        )
        groups.setdefault(gkey, []).append(row)
        print(
            f"{rn:28s} | {mn[0]:4.1f}/{mn[1]:4.1f}/{mn[2]:4.2f}/{mn[3]:4.1f}/{mn[4]:4.1f}/{mn[5]:4.1f} | "
            f"{mv[0]:4.1f}/{mv[1]:4.1f}/{mv[2]:4.2f}/{mv[3]:4.1f}/{mv[4]:4.1f}/{mv[5]:4.1f} | "
            f"{row[12]:4.1f}/{row[13]:4.1f} {row[14]:4.2f} {row[15]:4.2f} | {row[16]:5.2f} {row[17]:5.3f}"
        )

    print("\n=== 3-SEED AGGREGATED SUMMARY (MEAN +- STD) ===")
    for gk, vals in groups.items():
        A = np.asarray(vals)
        mu, sd = A.mean(0), A.std(0)
        print(
            f"  {gk:36s} (n={len(vals)}) | vsNSA A={mu[0]:5.2f}+-{sd[0]:.2f} P={mu[1]:4.1f} F={mu[2]:4.2f} C={mu[3]:4.2f} M={mu[4]:4.2f} H={mu[5]:4.1f} "
            f"| vsV3 A={mu[6]:5.2f}+-{sd[6]:.2f} P={mu[7]:4.1f} F={mu[8]:4.2f} C={mu[9]:4.2f} M={mu[10]:4.2f} H={mu[11]:4.1f} "
            f"| Z={mu[12]:.2f} XY={mu[13]:.2f} Msp={mu[14]:.2f} Flsh={mu[16]:.2f}% Jit={mu[17]:.3f}"
        )


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    pc = sub.add_parser("cache_tokens")
    pc.add_argument("train_ids")
    pc.add_argument("val_ids")

    pt = sub.add_parser("train")
    pt.add_argument("name")
    pt.add_argument("--train-ids", required=True)
    pt.add_argument("--val-ids", required=True)
    pt.add_argument("--target", choices=["nsa", "ours_v3"], required=True)
    pt.add_argument("--arch", choices=["flat", "hac"], default="hac")
    pt.add_argument("--rel-mode", choices=["plain", "rel_full", "rel_shuffled"], default="rel_full")
    pt.add_argument("--geom-w", type=float, default=0.5)
    pt.add_argument("--rel-cfg", type=float, default=1.3)
    pt.add_argument("--no-rel-cond", action="store_true")
    pt.add_argument("--pose-folder", default="ours_v3")
    pt.add_argument("--steps", type=int, default=2500)
    pt.add_argument("--seed", type=int, default=0)

    pe = sub.add_parser("eval")
    pe.add_argument("runs", nargs="+")
    pe.add_argument("--pose-folder", default="ours_v3")

    args = p.parse_args()
    if args.cmd == "cache_tokens":
        cache_token_sequences(args.train_ids, args.val_ids)
    elif args.cmd == "train":
        train_model(args)
    else:
        eval_runs(args.runs, args.pose_folder)


if __name__ == "__main__":
    main()
