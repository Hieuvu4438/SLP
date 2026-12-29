"""KEEPSIGN-Style Downstream Pose-Quality Benchmark on CSL-Daily (552 clips, 10 signers, 276 cross-signer sentences).

Directly proves whether replacing SOKE or SignSparK pseudo-GT with our holistic `ours_v3` pseudo-GT improves real
human-annotated linguistic recoverability on UNSEEN signers (5-fold signer-disjoint CV across 10 signers, zero `test` split):
  - Protocol 14A (Training-free, zero model bias): Holistic Cross-Signer Sentence ID (276 pairs, chance R@1=0.36%)
    decomposed by articulator: Body Depth, Body 3D, Hands+Palm, Face/Mouthing, Head NMF, and Holistic Combined.
  - Protocol 14B (Trained Pose-to-Language Understanding, identical Temporal Transformer encoder, 5 signer-disjoint folds):
      Task 1: Multi-Label Gloss Recognition (human-annotated Chinese glosses -> mAP, Micro-F1, Recall@5)
      Task 2: Sign-to-Text Contrastive Retrieval (frozen google/mt5-base Chinese sentence embeddings -> R@1, R@5, R@10, AUC)
    Compares on IDENTICAL clips, folds, encoder, and hyperparameters:
      - SOKE (released 133D SMPL-X)
      - SignSparK (released body+hands+FLAME 296D)
      - Ours_v3 (full holistic 133D: KinFuse-v2 depth + Swing-Twist WiLoR hands + Occlusion-Aware 3D face/head)
      - Ablations of Ours_v3: w/o depth (2D body), w/o face/head (zeroed NMF), w/o hands (body+face only)
      - Plus unified 3D geometric comparison (SOKE vs Ours_v3 in identical 3D joint+palm+mouth+head coordinates)

Usage:
  python benchmark_pose_quality_slr.py --pose-dir ours_v3_csl [--seeds 0 1 2] [--epochs 45]
"""

import sys as _sys; from pathlib import Path as _Path; _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if p.name == 'src' and (p / '_paths.py').exists()))); import _paths  # noqa: E402,F401
import argparse
import io
import json
import pickle
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from clips import OUT, corpus  # noqa: E402
from fit_face import FastSMPLXFace  # noqa: E402
from second_signer import D, pack, pairs, score as score_ret, table  # noqa: E402
from signspark import Clips as SSClips  # noqa: E402
from slp.data.sign_smplx import feats133  # noqa: E402
from slp.evaluation.metrics import palm_frames  # noqa: E402
from slp.evaluation.smplx_fk import SMPLXJoints  # noqa: E402

TXT_CACHE_CSL = OUT / "downstream_slp/csl_val_mt5_emb.npz"


def get_csl_text_embs(clip_rows):
    if TXT_CACHE_CSL.exists():
        z = np.load(TXT_CACHE_CSL)
        if all(r["name"] in z for r in clip_rows):
            return {r["name"]: z[r["name"]].astype(np.float32) for r in clip_rows}
    from transformers import AutoTokenizer, MT5EncoderModel

    TXT_CACHE_CSL.parent.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained("google/mt5-base", local_files_only=True)
    enc = MT5EncoderModel.from_pretrained("google/mt5-base", local_files_only=True).to(dev).eval()
    out = {}
    with torch.inference_mode():
        for a in range(0, len(clip_rows), 32):
            batch = clip_rows[a : a + 32]
            bt = tok([r["text"] for r in batch], padding=True, truncation=True, max_length=64, return_tensors="pt").to(dev)
            h = enc(**bt).last_hidden_state.float()
            m = bt["attention_mask"][..., None].float()
            p = F.normalize((h * m).sum(1) / m.sum(1).clamp(min=1.0), dim=-1)
            for i, r in enumerate(batch):
                out[r["name"]] = p[i].cpu().numpy().astype(np.float16)
    np.savez_compressed(TXT_CACHE_CSL, **out)
    return {k: v.astype(np.float32) for k, v in out.items()}


def extract_unified_3d_geom(fk, fm, pose_dict, stride=2):
    """Unified 3D articulator kinematics [T, 71] from a SOKE-format SMPL-X .pkl:
      - elbows & wrists rel shoulder mid [4*3 = 12]
      - L/R wrist-to-nose & wrist-to-wrist contact vecs [3*3 = 9]
      - L/R palm normals + palm axes [4*3 = 12]
      - L/R fingertips in palm frame [10*3 = 30]
      - 3D head rotvec [3] + 3D inner/outer mouth open + width [3] + jaw_x & top-1 expr [2] -> total 71D.
    """
    q = slice(0, None, stride)
    f133 = feats133(pose_dict)[q]
    j, l, r = (x.numpy().astype(np.float32) for x in fk(f133, normalised=False))
    T = len(f133)
    sh = j[:, [16, 17]].mean(1, keepdims=True)
    ew = (j[:, [18, 19, 20, 21]] - sh).reshape(T, 12)
    nose = j[:, 55]
    c_vec = np.concatenate([j[:, 20] - nose, j[:, 21] - nose, j[:, 21] - j[:, 20]], axis=-1)  # [T, 9]
    lh, rh = l - l[:, :1], r - r[:, :1]
    lf, rf = palm_frames(lh), palm_frames(rh)
    p_ori = np.concatenate([lf[:, :, 2], lf[:, :, 0], rf[:, :, 2], rf[:, :, 0]], axis=-1)  # [T, 12]
    tips = np.concatenate([(lh @ lf)[:, [4, 8, 12, 16, 20]], (rh @ rf)[:, [4, 8, 12, 16, 20]]], 1).reshape(T, 30)

    bp = np.asarray(pose_dict["smplx_body_pose"][q], np.float32).reshape(T, 21, 3)
    head_rv = bp[:, 11] + bp[:, 14]
    jaw = np.asarray(pose_dict["smplx_jaw_pose"][q], np.float32)
    expr = np.asarray(pose_dict["smplx_expr"][q], np.float32)
    with torch.no_grad():
        L3 = fm(torch.zeros(T, 3), torch.from_numpy(jaw), torch.from_numpy(expr)).numpy()
    m_in = np.linalg.norm(L3[:, 45] - L3[:, 49], axis=-1, keepdims=True) * 10.0  # decimeter scale
    m_out = np.linalg.norm(L3[:, 34] - L3[:, 40], axis=-1, keepdims=True) * 10.0
    m_wid = np.linalg.norm(L3[:, 31] - L3[:, 37], axis=-1, keepdims=True) * 10.0
    nmf = np.concatenate([head_rv, m_in, m_out, m_wid, jaw[:, :1], expr[:, :1] * 0.1], axis=-1)  # [T, 8]
    return np.concatenate([ew, c_vec, p_ori, tips, nmf], axis=-1).astype(np.float32)


class PoseLangEncoder(nn.Module):
    """Identical Temporal Transformer for fair KEEPSIGN-style pose-quality comparison across pseudo-GT sources."""

    def __init__(self, d_in, d_txt, n_gloss, d=192, n_layers=3, heads=4):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(d_in, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(0.15),
            nn.Linear(d, d), nn.LayerNorm(d),
        )
        self.register_buffer("freq", torch.exp(torch.linspace(np.log(0.02), np.log(2.5), d // 2)))
        layer = nn.TransformerEncoderLayer(d, heads, 3 * d, 0.2, "gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.attn_pool = nn.Linear(d, 1)
        self.txt_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d_txt))
        self.gls_head = nn.Linear(d, n_gloss)
        self.logit_scale = nn.Parameter(torch.tensor(np.log(12.0), dtype=torch.float32))

    def forward(self, x, pad):
        B, T, _ = x.shape
        pos = torch.arange(T, device=x.device, dtype=x.dtype)[None, :, None] * self.freq
        h = self.proj(x) + torch.cat([pos.sin(), pos.cos()], -1)
        h = self.enc(h, src_key_padding_mask=pad)
        w = self.attn_pool(h).squeeze(-1).masked_fill(pad, -1e9)
        w = torch.softmax(w, dim=-1)
        pooled = (h * w[..., None]).sum(1)
        z_txt = F.normalize(self.txt_head(pooled), dim=-1)
        logits_gls = self.gls_head(pooled)
        return z_txt, logits_gls


def average_precision(y_true, y_score):
    """Compute macro/micro AP without sklearn dependency."""
    order = np.argsort(-y_score)
    yt = y_true[order]
    n_pos = yt.sum()
    if n_pos == 0:
        return np.nan
    tp = np.cumsum(yt)
    prec = tp / np.arange(1, len(yt) + 1)
    return float((prec * yt).sum() / n_pos)


def run_5fold_slr(feat_bank, clip_rows, txt_embs, gloss_mat, seeds=(0, 1, 2), epochs=50, label=""):
    """5-fold signer-disjoint cross-validation across all 10 CSL-Daily signers (2 unseen signers per fold!)."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    signers = sorted({r["signer"] for r in clip_rows})
    # Deterministic 5 folds of 2 signers each
    folds = [set(signers[2 * k : 2 * k + 2]) for k in range(5)]
    n_gloss = gloss_mat.shape[1]
    d_in = next(iter(feat_bank.values())).shape[1]
    d_txt = next(iter(txt_embs.values())).shape[0]

    # Map unique sentences for retrieval evaluation
    uniq_txts = sorted({r["text"] for r in clip_rows})
    txt_to_id = {t: i for i, t in enumerate(uniq_txts)}
    # Mean embedding per unique sentence
    sent_embs = np.zeros((len(uniq_txts), d_txt), np.float32)
    for r in clip_rows:
        sent_embs[txt_to_id[r["text"]]] = txt_embs[r["name"]]
    sent_embs_t = F.normalize(torch.from_numpy(sent_embs).to(dev), dim=-1)

    seed_metrics = []
    for sd in seeds:
        torch.manual_seed(sd)
        np.random.seed(sd)
        all_z, all_gpred, all_gtrue, all_sid = [], [], [], []
        for fi, val_signers in enumerate(folds):
            tr_idx = [i for i, r in enumerate(clip_rows) if r["signer"] not in val_signers]
            va_idx = [i for i, r in enumerate(clip_rows) if r["signer"] in val_signers]
            # Per-fold standardization using ONLY training signers!
            tr_cat = np.concatenate([feat_bank[clip_rows[i]["name"]] for i in tr_idx], axis=0)
            mu = tr_cat.mean(0, keepdims=True)
            st = np.maximum(tr_cat.std(0, keepdims=True), 1e-4)

            def _prep(idxs):
                xs = [((feat_bank[clip_rows[i]["name"]] - mu) / st).astype(np.float32) for i in idxs]
                ts = np.stack([txt_embs[clip_rows[i]["name"]] for i in idxs])
                gs = gloss_mat[idxs]
                sids = np.array([txt_to_id[clip_rows[i]["text"]] for i in idxs], np.int64)
                return xs, ts, gs, sids

            tr_x, tr_t, tr_g, tr_s = _prep(tr_idx)
            va_x, va_t, va_g, va_s = _prep(va_idx)

            net = PoseLangEncoder(d_in, d_txt, n_gloss).to(dev)
            opt = torch.optim.AdamW(net.parameters(), 8e-4, weight_decay=0.03)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, 2e-5)
            # Class-balanced pos_weight for multi-label gloss recognition
            pos_cnt = np.maximum(tr_g.sum(0), 1.0)
            pw = torch.from_numpy(np.clip((len(tr_g) - pos_cnt) / pos_cnt, 1.0, 20.0).astype(np.float32)).to(dev)
            rng = np.random.default_rng(sd * 10 + fi)

            for ep in range(epochs):
                net.train()
                perm = rng.permutation(len(tr_x))
                for a in range(0, len(perm), 32):
                    bi = perm[a : a + 32]
                    if len(bi) < 4:
                        continue
                    lens = [min(len(tr_x[i]), 120) for i in bi]
                    Tm = max(lens)
                    xb = np.zeros((len(bi), Tm, d_in), np.float32)
                    pb = np.ones((len(bi), Tm), bool)
                    for k_, i in enumerate(bi):
                        L = lens[k_]
                        # Mild temporal jitter + Gaussian noise regularization
                        xb[k_, :L] = tr_x[i][:L] + rng.normal(0, 0.03, (L, d_in)).astype(np.float32)
                        pb[k_, :L] = False
                    xt = torch.from_numpy(xb).to(dev)
                    pt = torch.from_numpy(pb).to(dev)
                    tt = torch.from_numpy(tr_t[bi]).to(dev)
                    gt = torch.from_numpy(tr_g[bi]).to(dev)

                    z_p, g_log = net(xt, pt)
                    scale = net.logit_scale.exp().clamp(1.0, 30.0)
                    # Symmetric contrastive loss against sentence text embeddings
                    logits = scale * (z_p @ tt.T)
                    labels = torch.arange(len(bi), device=dev)
                    loss_c = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
                    loss_g = F.binary_cross_entropy_with_logits(g_log, gt, pos_weight=pw)
                    loss = loss_c + 1.5 * loss_g
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()
                sched.step()

            net.eval()
            with torch.no_grad():
                for a in range(0, len(va_x), 64):
                    sub = va_x[a : a + 64]
                    lens = [min(len(x), 120) for x in sub]
                    Tm = max(lens)
                    xb = np.zeros((len(sub), Tm, d_in), np.float32)
                    pb = np.ones((len(sub), Tm), bool)
                    for k_, x in enumerate(sub):
                        xb[k_, : lens[k_]] = x[: lens[k_]]
                        pb[k_, : lens[k_]] = False
                    zp, gl = net(torch.from_numpy(xb).to(dev), torch.from_numpy(pb).to(dev))
                    all_z.append(zp.cpu().numpy())
                    all_gpred.append(torch.sigmoid(gl).cpu().numpy())
                all_gtrue.append(va_g)
                all_sid.append(va_s)

        Z = np.concatenate(all_z, 0)
        GP = np.concatenate(all_gpred, 0)
        GT = np.concatenate(all_gtrue, 0)
        SID = np.concatenate(all_sid, 0)

        # Retrieval against ALL 276 unique sentences!
        sims = Z @ sent_embs.T  # [552, 276]
        ranks = []
        for i in range(len(SID)):
            s_own = sims[i, SID[i]]
            rk = int((sims[i] > s_own).sum()) + 1
            ranks.append(rk)
        ranks = np.asarray(ranks)
        r1 = 100.0 * (ranks <= 1).mean()
        r5 = 100.0 * (ranks <= 5).mean()
        r10 = 100.0 * (ranks <= 10).mean()
        auc = 100.0 * (1.0 - (ranks - 1).mean() / max(len(uniq_txts) - 1, 1))
        # Gloss recognition: Micro-AP & Macro-AP & Top-5 gloss recall
        micro_ap = 100.0 * average_precision(GT.reshape(-1), GP.reshape(-1))
        macro_ap = 100.0 * float(np.nanmean([average_precision(GT[:, j], GP[:, j]) for j in range(n_gloss)]))
        # Recall@5 glosses per clip
        top5 = np.argsort(-GP, axis=1)[:, :5]
        rec5 = 100.0 * float(np.mean([GT[i, top5[i]].sum() / max(GT[i].sum(), 1.0) for i in range(len(GT))]))
        seed_metrics.append((r1, r5, r10, auc, micro_ap, macro_ap, rec5))

    A = np.asarray(seed_metrics)
    mu, sd = A.mean(0), A.std(0)
    print(
        f"  {label:38s} | S2T Ret: R@1={mu[0]:5.2f}+-{sd[0]:.2f} R@5={mu[1]:5.2f}+-{sd[1]:.2f} R@10={mu[2]:5.2f} AUC={mu[3]:5.2f} "
        f"| Gloss SLR: mAP(mic)={mu[4]:5.2f}+-{sd[4]:.2f} mAP(mac)={mu[5]:5.2f} Rec@5={mu[6]:5.2f}",
        flush=True,
    )
    return dict(label=label, mean=mu.tolist(), std=sd.tolist())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pose-dir", default="ours_v3_csl")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--epochs", type=int, default=45)
    p.add_argument("--stride", type=int, default=2)
    args = p.parse_args()

    t0 = time.time()
    torch.set_num_threads(8)
    fk = SMPLXJoints("cpu", load_stats=False)
    fm = FastSMPLXFace(device="cpu")
    ss_csl = SSClips("csl_dev")
    there = set(ss_csl.names())
    pdir = OUT / "poses" / args.pose_dir / "csl/val"

    P = pairs(500, seed=0, split="val")
    P = [pr for pr in P if pr[0]["name"] in there and pr[1]["name"] in there and (pdir / f"{pr[0]['name']}.pkl").exists() and (pdir / f"{pr[1]['name']}.pkl").exists()]
    clip_rows = []
    seen_nm = set()
    for pr in P:
        for r in pr:
            if r["name"] not in seen_nm:
                seen_nm.add(r["name"])
                clip_rows.append(r)
    print(f"Benchmarking {len(P)} CSL-Daily cross-signer pairs ({len(clip_rows)} clips, {len({r['signer'] for r in clip_rows})} signers)", flush=True)

    # Build top-150 gloss vocabulary across these clips
    g_cnt = Counter()
    for r in clip_rows:
        g_cnt.update(str(r["gloss"]).split())
    top_g = [g for g, c in g_cnt.most_common(150) if c >= 3]
    g2i = {g: i for i, g in enumerate(top_g)}
    gloss_mat = np.zeros((len(clip_rows), len(top_g)), np.float32)
    for i, r in enumerate(clip_rows):
        for g in str(r["gloss"]).split():
            if g in g2i:
                gloss_mat[i, g2i[g]] = 1.0
    print(f"Gloss recognition target: {len(top_g)} frequent Chinese glosses (mean {gloss_mat.sum(1).mean():.1f} glosses/clip)", flush=True)

    txt_embs = get_csl_text_embs(clip_rows)

    # Load ALL pose feature banks on IDENTICAL clips!
    banks = {k: {} for k in (
        "soke_133", "ss_296", "ours_133",
        "soke_geom71", "ours_geom71",
        "ours_geom_no_depth", "ours_geom_no_face", "ours_geom_no_hands",
    )}
    # Also per-articulator banks for Protocol 14A zero-shot cross-signer ID
    ret_banks = {k: {} for k in (
        "soke_holistic", "ours_holistic", "ss_holistic",
        "soke_hands_palm", "ours_hands_palm",
    )}

    for idx, r in enumerate(clip_rows, 1):
        nm = r["name"]
        d_soke = pickle.load(open(D / "CSL-Daily/poses_video_level" / f"{nm}.pkl", "rb"))
        d_ours = pickle.load(open(pdir / f"{nm}.pkl", "rb"))
        st = slice(0, None, args.stride)

        banks["soke_133"][nm] = feats133(d_soke)[st].astype(np.float32)
        banks["ours_133"][nm] = feats133(d_ours)[st].astype(np.float32)

        zv = np.load(io.BytesIO(ss_csl.t.get(nm.encode())), allow_pickle=False)
        ss_cat = np.concatenate([
            zv["body_features"][:, 66:], zv["left_features"][:, :90],
            zv["right_features"][:, :90], zv["face_features"],
        ], axis=-1)[st].astype(np.float32)  # 60+90+90+56 = 296D
        banks["ss_296"][nm] = ss_cat

        g_s = extract_unified_3d_geom(fk, fm, d_soke, stride=args.stride)
        g_o = extract_unified_3d_geom(fk, fm, d_ours, stride=args.stride)
        banks["soke_geom71"][nm] = g_s
        banks["ours_geom71"][nm] = g_o

        # Ablations of ours_geom71:
        # indices: 0..12 = ew(4*3: z is 2,5,8,11), 12..21 = contact(3*3: z is 14,17,20), 21..33 = palm, 33..63 = tips, 63..71 = face+head
        g_nod = g_o.copy(); g_nod[:, [2, 5, 8, 11, 14, 17, 20]] = 0.0
        g_nof = g_o.copy(); g_nof[:, 63:71] = 0.0
        g_noh = g_o.copy(); g_noh[:, 21:63] = 0.0
        banks["ours_geom_no_depth"][nm] = g_nod
        banks["ours_geom_no_face"][nm] = g_nof
        banks["ours_geom_no_hands"][nm] = g_noh

        # Protocol 14A centered sequences (stride 3 for fast exact 276x276 DTW)
        ctr = lambda x: (x - x.mean(0, keepdims=True)).astype(np.float32)
        ret_banks["soke_holistic"][nm] = ctr(g_s[::2])
        ret_banks["ours_holistic"][nm] = ctr(g_o[::2])
        ret_banks["ss_holistic"][nm] = ctr(ss_cat[::2])
        ret_banks["soke_hands_palm"][nm] = ctr(g_s[::2, 21:63])
        ret_banks["ours_hands_palm"][nm] = ctr(g_o[::2, 21:63])

    print("\n" + "=" * 115)
    print(f"PROTOCOL 14A: TRAINING-FREE HOLISTIC CROSS-SIGNER SENTENCE ID ({len(P)} pairs, chance R@1={100/len(P):.2f}%)")
    print("=" * 115)
    for k, title in (
        ("soke_hands_palm", "SOKE released — Hands + Palm only (42D)"),
        ("ours_hands_palm", "Ours v3 — Swing-Twist WiLoR Hands+Palm (42D)"),
        ("soke_holistic",   "SOKE released — Full Holistic 3D (71D)"),
        ("ss_holistic",     "SignSparK released — Full Holistic (296D)"),
        ("ours_holistic",   "Ours v3 — Full Holistic 3D (71D)"),
    ):
        A = [ret_banks[k][pr[0]["name"]] for pr in P]
        B = [ret_banks[k][pr[1]["name"]] for pr in P]
        d_ = A[0].shape[1]
        (a, a0), (b, b0) = pack(A), pack(B)
        one = lambda s: np.ones((len(s), 1), np.float32)  # noqa: E731
        score_ret(table(a, a0, b, b0, one(a), one(b), d_, True), title)

    print("\n" + "=" * 125)
    print(f"PROTOCOL 14B: KEEPSIGN-STYLE DOWNSTREAM SLR & SIGN-TO-TEXT RETRIEVAL (5-Fold Signer-Disjoint CV, 10 signers, {len(args.seeds)} seeds)")
    print("=" * 125)
    for k, title in (
        ("soke_133",           "Native 133D: SOKE released"),
        ("ss_296",             "Native 296D: SignSparK released"),
        ("ours_133",           "Native 133D: Ours v3 (Holistic)"),
        ("soke_geom71",        "Unified 3D Geom 71D: SOKE released"),
        ("ours_geom71",        "Unified 3D Geom 71D: Ours v3 (Full)"),
        ("ours_geom_no_depth", "  Ablation: Ours v3 w/o 3D Depth (2D)"),
        ("ours_geom_no_face",  "  Ablation: Ours v3 w/o Face & Head"),
        ("ours_geom_no_hands", "  Ablation: Ours v3 w/o Hands & Palm"),
    ):
        run_5fold_slr(banks[k], clip_rows, txt_embs, gloss_mat, seeds=args.seeds, epochs=args.epochs, label=title)
    print(f"\nTotal benchmark time: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
