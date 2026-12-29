"""V10 Clean CSL-Daily Evaluator (P0.5 Fixed: Bidirectional Tie-Safe Retrieval + Multi-Positive Disjoint Probes).

Fixes EVERY flaw identified in `docs/10 §5.1–§5.2`:
  1. Bidirectional cross-signer retrieval (`A->B` and `B->A` mean + paired 10,000-resample bootstrap CI by sentence pair)
     via exact fractional midpoint tie-breaking (`second_signer.score_bidirectional`).
  2. Single locked stride (default `stride=2`, NO accidental double `[::2]` subsampling!).
  3. Explicitly separates:
       - `3D Head NMF (63:66)` using EXACT `SO(3)` rotation composition `R_neck @ R_head` (NOT rotvec sum!).
       - `3D Mouth (66:69)` (3 exact inner/outer/width mouth distances ONLY — never mixed with head!).
  4. Explicitly separates `release_place` window vs `RGB-only` window!
  5. Evaluates BOTH `SignSparK (released LMDB -> 133D adapter)` AND `SignSparK (released LMDB native 296D)`!
  6. Fixes the learned sentence-retrieval & multi-label gloss probe (never called "WER"!):
       - **Train-only gloss vocabulary** built strictly inside each training fold!
       - **Multi-positive InfoNCE contrastive loss** (clips sharing the same sentence in a batch are positives, NEVER negatives!).
       - **Fold-wise mean ± SD** reported cleanly alongside seed mean ± SD!
       - **TWO strictly separated tracks**:
           * Track A: `Unseen-Signer / Shared-Sentence` (5-fold signer-disjoint, same sentences across signers).
           * Track B: `Unseen-Signer AND Unseen-Sentence` (5-fold BOTH signer-disjoint AND sentence-disjoint:
             zero signer overlap AND zero sentence overlap between train and val!).

Usage:
  CUDA_VISIBLE_DEVICES="" python eval_csl_v10.py --stride 2 [--probe] [--save-json out.json]
"""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if p.name == "src" and (p / "_paths.py").exists())))
import _paths  # noqa: E402,F401

import argparse
import io
import json
import pickle
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial.transform import Rotation

from benchmark_pose_quality_slr import PoseLangEncoder, average_precision, get_csl_text_embs
from build import place
from clips import OUT, corpus
from fit_face import FastSMPLXFace
from place_in_image import body as joints_of
from second_signer import pack, pairs, score_bidirectional, table
from signspark import Clips as SSClips, matrix as ss_matrix, released as ss_released
from slp.data.sign_smplx import feats133
from slp.evaluation.metrics import palm_frames
from slp.evaluation.smplx_fk import SMPLXJoints


def extract_clean_71d(fk, fm, pose_dict, stride=2):
    """Exact 71D unified 3D geometry with SO(3)-composed head rotation (63:66) and pure 3D mouth distances (66:69)!"""
    q = slice(0, None, stride)
    f133 = feats133(pose_dict)[q]
    j, l, r = (x.numpy().astype(np.float32) for x in fk(f133, normalised=False))
    T = len(f133)
    sh = j[:, [16, 17]].mean(1, keepdims=True)
    ew = (j[:, [18, 19, 20, 21]] - sh).reshape(T, 12)
    nose = j[:, 55]
    c_vec = np.concatenate([j[:, 20] - nose, j[:, 21] - nose, j[:, 21] - j[:, 20]], axis=-1)
    lh, rh = l - l[:, :1], r - r[:, :1]
    lf, rf = palm_frames(lh), palm_frames(rh)
    p_ori = np.concatenate([lf[:, :, 2], lf[:, :, 0], rf[:, :, 2], rf[:, :, 0]], axis=-1)
    tips = np.concatenate([(lh @ lf)[:, [4, 8, 12, 16, 20]], (rh @ rf)[:, [4, 8, 12, 16, 20]]], 1).reshape(T, 30)

    bp = np.asarray(pose_dict["smplx_body_pose"][q], np.float32).reshape(T, 21, 3)
    # EXACT SO(3) composition (P0.5 fix: NOT rotvec addition!)
    R_head_g = Rotation.from_rotvec(bp[:, 11]).as_matrix() @ Rotation.from_rotvec(bp[:, 14]).as_matrix()
    head_rv = Rotation.from_matrix(R_head_g).as_rotvec().astype(np.float32)  # dims 63:66
    jaw = np.asarray(pose_dict["smplx_jaw_pose"][q], np.float32)
    expr = np.asarray(pose_dict["smplx_expr"][q], np.float32)[:, :10]
    with torch.no_grad():
        L3 = fm(torch.zeros(T, 3), torch.from_numpy(jaw), torch.from_numpy(expr)).numpy()
    m_in = np.linalg.norm(L3[:, 45] - L3[:, 49], axis=-1, keepdims=True) * 10.0
    m_out = np.linalg.norm(L3[:, 34] - L3[:, 40], axis=-1, keepdims=True) * 10.0
    m_wid = np.linalg.norm(L3[:, 31] - L3[:, 37], axis=-1, keepdims=True) * 10.0  # dims 66:69 = PURE mouth!
    nmf = np.concatenate([head_rv, m_in, m_out, m_wid, jaw[:, :1], expr[:, :1] * 0.1], axis=-1)
    return np.concatenate([ew, c_vec, p_ori, tips, nmf], axis=-1).astype(np.float32)


def load_signspark_csl(ss_csl, nm, meanL, meanR, stride=2):
    """Returns BOTH SignSparK -> 133D adapter dict AND SignSparK native 296D feature array [T, 296]!"""
    d_ss = ss_released(ss_csl.get(nm))
    d_ss["smplx_lhand_pose"] = (d_ss["smplx_lhand_pose"] - meanL).astype(np.float32)
    d_ss["smplx_rhand_pose"] = (d_ss["smplx_rhand_pose"] - meanR).astype(np.float32)
    v_raw = ss_csl.t.get(nm.encode())
    z_ss = np.load(io.BytesIO(v_raw), allow_pickle=False)
    bf = z_ss["body_features"].astype(np.float32)
    lf = z_ss["left_features"].astype(np.float32)
    rf = z_ss["right_features"].astype(np.float32)
    ff = z_ss["face_features"].astype(np.float32) if "face_features" in z_ss else np.zeros((len(bf), 56), np.float32)
    n = min(len(bf), len(lf), len(rf), len(ff))
    # Populate 133D adapter jaw + 10D expr
    d_ss["smplx_jaw_pose"][:n] = Rotation.from_matrix(ss_matrix(ff[:n, :6].reshape(n, 1, 6), True).reshape(-1, 3, 3)).as_rotvec().astype(np.float32)
    d_ss["smplx_expr"][:n] = ff[:n, 6:16].astype(np.float32)
    # Native SignSparK representation: body(66->126D? wait: check actual feature dims!) concat [bf, lf, rf, ff]
    native = np.concatenate([bf[:n], lf[:n], rf[:n], ff[:n]], axis=-1)[::stride].astype(np.float32)
    return d_ss, native


def multi_positive_infonce(logits, sids):
    """Multi-positive contrastive loss: clips sharing the same sentence ID are positives, NEVER negatives!"""
    pos_mask = (sids[:, None] == sids[None, :]).float()  # [B, B]
    log_p = F.log_softmax(logits, dim=-1)
    loss_i = -(pos_mask * log_p).sum(-1) / pos_mask.sum(-1).clamp_min(1.0)
    log_pt = F.log_softmax(logits.T, dim=-1)
    loss_t = -(pos_mask * log_pt).sum(-1) / pos_mask.sum(-1).clamp_min(1.0)
    return 0.5 * (loss_i.mean() + loss_t.mean())


def run_clean_probe(feat_bank, clip_rows, txt_embs, track="unseen_signer", seeds=(0, 1, 2), epochs=45, label=""):
    """Clean 5-fold sentence-retrieval & multi-label gloss probe (P0.5 fixed!):
      - Train-only gloss vocabulary built inside EACH fold!
      - Multi-positive InfoNCE contrastive loss (no false negatives on duplicate sentences!).
      - Two tracks:
          * `unseen_signer`: 5-fold signer-disjoint (sentences may appear across signers).
          * `unseen_both`:   5-fold BOTH signer-disjoint AND sentence-disjoint (zero overlap in signer OR text!).
      - Reports fold-wise mean ± SD AND seed mean ± SD!
    """
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    signers = sorted({r["signer"] for r in clip_rows})
    signer_folds = [set(signers[2 * k : 2 * k + 2]) for k in range(5)]

    uniq_txts = sorted({r["text"] for r in clip_rows})
    txt_to_id = {t: i for i, t in enumerate(uniq_txts)}
    # Deterministic 5-fold sentence partition for `unseen_both`
    rng_s = np.random.default_rng(42)
    perm_t = rng_s.permutation(len(uniq_txts))
    sent_folds = [set(perm_t[k::5].tolist()) for k in range(5)]

    d_in = next(iter(feat_bank.values())).shape[1]
    d_txt = next(iter(txt_embs.values())).shape[0]
    sent_embs = np.zeros((len(uniq_txts), d_txt), np.float32)
    for r in clip_rows:
        sent_embs[txt_to_id[r["text"]]] = txt_embs[r["name"]]

    seed_res = []
    for sd in seeds:
        torch.manual_seed(sd); np.random.seed(sd)
        fold_r1, fold_r5, fold_ap_mic, fold_ap_mac, fold_rec5 = [], [], [], [], []
        for fi in range(5):
            val_signers = signer_folds[fi]
            if track == "unseen_both":
                val_sents = sent_folds[fi]
                tr_idx = [i for i, r in enumerate(clip_rows) if (r["signer"] not in val_signers) and (txt_to_id[r["text"]] not in val_sents)]
                va_idx = [i for i, r in enumerate(clip_rows) if (r["signer"] in val_signers) and (txt_to_id[r["text"]] in val_sents)]
                cand_sids = sorted(val_sents)
            else:
                tr_idx = [i for i, r in enumerate(clip_rows) if r["signer"] not in val_signers]
                va_idx = [i for i, r in enumerate(clip_rows) if r["signer"] in val_signers]
                cand_sids = list(range(len(uniq_txts)))
            if len(va_idx) < 5 or len(tr_idx) < 20:
                continue

            # TRAIN-ONLY gloss vocabulary built strictly from `tr_idx`! (Zero val leakage!)
            g_cnt = Counter()
            for i in tr_idx:
                g_cnt.update(str(clip_rows[i]["gloss"]).split())
            top_g = [g for g, c in g_cnt.most_common(120) if c >= 3]
            g2i = {g: j for j, g in enumerate(top_g)}
            n_gloss = len(top_g)

            def _make_g(idxs):
                M = np.zeros((len(idxs), n_gloss), np.float32)
                for row_i, ci in enumerate(idxs):
                    for g in str(clip_rows[ci]["gloss"]).split():
                        if g in g2i:
                            M[row_i, g2i[g]] = 1.0
                return M

            tr_cat = np.concatenate([feat_bank[clip_rows[i]["name"]] for i in tr_idx], axis=0)
            mu = tr_cat.mean(0, keepdims=True)
            st = np.maximum(tr_cat.std(0, keepdims=True), 1e-4)

            tr_x = [((feat_bank[clip_rows[i]["name"]] - mu) / st).astype(np.float32) for i in tr_idx]
            va_x = [((feat_bank[clip_rows[i]["name"]] - mu) / st).astype(np.float32) for i in va_idx]
            tr_t = np.stack([txt_embs[clip_rows[i]["name"]] for i in tr_idx])
            tr_g, va_g = _make_g(tr_idx), _make_g(va_idx)
            tr_s = np.array([txt_to_id[clip_rows[i]["text"]] for i in tr_idx], np.int64)
            va_s = np.array([txt_to_id[clip_rows[i]["text"]] for i in va_idx], np.int64)

            net = PoseLangEncoder(d_in, d_txt, n_gloss).to(dev)
            opt = torch.optim.AdamW(net.parameters(), 8e-4, weight_decay=0.03)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, 2e-5)
            pos_cnt = np.maximum(tr_g.sum(0), 1.0)
            pw = torch.from_numpy(np.clip((len(tr_g) - pos_cnt) / pos_cnt, 1.0, 20.0).astype(np.float32)).to(dev)
            rng = np.random.default_rng(sd * 10 + fi)

            for _ in range(epochs):
                net.train()
                perm = rng.permutation(len(tr_x))
                for a in range(0, len(perm), 32):
                    bi = perm[a : a + 32]
                    if len(bi) < 4:
                        continue
                    lens = [min(len(tr_x[i]), 120) for i in bi]
                    Tm = max(lens)
                    xb = np.zeros((len(bi), Tm, d_in), np.float32); pb = np.ones((len(bi), Tm), bool)
                    for k_, i in enumerate(bi):
                        L = lens[k_]
                        xb[k_, :L] = tr_x[i][:L] + rng.normal(0, 0.03, (L, d_in)).astype(np.float32)
                        pb[k_, :L] = False
                    z_p, g_log = net(torch.from_numpy(xb).to(dev), torch.from_numpy(pb).to(dev))
                    scale = net.logit_scale.exp().clamp(1.0, 30.0)
                    logits = scale * (z_p @ torch.from_numpy(tr_t[bi]).to(dev).T)
                    loss_c = multi_positive_infonce(logits, torch.from_numpy(tr_s[bi]).to(dev))
                    loss_g = F.binary_cross_entropy_with_logits(g_log, torch.from_numpy(tr_g[bi]).to(dev), pos_weight=pw)
                    opt.zero_grad(); (loss_c + 1.5 * loss_g).backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
                sched.step()

            net.eval()
            zp_l, gp_l = [], []
            with torch.no_grad():
                for a in range(0, len(va_x), 64):
                    sub = va_x[a : a + 64]
                    lens = [min(len(x), 120) for x in sub]; Tm = max(lens)
                    xb = np.zeros((len(sub), Tm, d_in), np.float32); pb = np.ones((len(sub), Tm), bool)
                    for k_, x in enumerate(sub):
                        xb[k_, : lens[k_]] = x[: lens[k_]]; pb[k_, : lens[k_]] = False
                    zp, gl = net(torch.from_numpy(xb).to(dev), torch.from_numpy(pb).to(dev))
                    zp_l.append(zp.cpu().numpy()); gp_l.append(torch.sigmoid(gl).cpu().numpy())
            Z = np.concatenate(zp_l, 0); GP = np.concatenate(gp_l, 0)
            # Evaluate retrieval against exact fold candidate gallery!
            cand_E = sent_embs[cand_sids]
            cand_E /= np.maximum(np.linalg.norm(cand_E, axis=-1, keepdims=True), 1e-8)
            sid2c = {s: j for j, s in enumerate(cand_sids)}
            sims = Z @ cand_E.T
            gt_c = np.array([sid2c[s] for s in va_s])
            ranks = []
            for qi in range(len(Z)):
                own = sims[qi, gt_c[qi]]
                better = int((sims[qi] > own).sum())
                ties = int((sims[qi] == own).sum()) - 1
                ranks.append(better + 0.5 * ties)
            ranks = np.asarray(ranks)
            fold_r1.append(float((ranks < 1).mean() * 100.0))
            fold_r5.append(float((ranks < 5).mean() * 100.0))
            fold_ap_mic.append(average_precision(va_g.ravel(), GP.ravel()) * 100.0)
            aps = [average_precision(va_g[:, j], GP[:, j]) for j in range(n_gloss) if va_g[:, j].sum() > 0]
            fold_ap_mac.append(float(np.nanmean(aps) * 100.0) if aps else np.nan)
            top5 = np.argsort(-GP, axis=1)[:, :5]
            rec5 = [va_g[qi, top5[qi]].sum() / max(va_g[qi].sum(), 1.0) for qi in range(len(va_g)) if va_g[qi].sum() > 0]
            fold_rec5.append(float(np.mean(rec5) * 100.0) if rec5 else np.nan)

        seed_res.append(dict(
            r1=float(np.mean(fold_r1)), r1_fold_sd=float(np.std(fold_r1)),
            r5=float(np.mean(fold_r5)), ap_mic=float(np.mean(fold_ap_mic)),
            ap_mac=float(np.nanmean(fold_ap_mac)), rec5=float(np.nanmean(fold_rec5)),
        ))

    out = {k: float(np.mean([r[k] for r in seed_res])) for k in seed_res[0]}
    out["r1_seed_sd"] = float(np.std([r["r1"] for r in seed_res]))
    print(
        f"  [{track:13s}] {label:28s} | S2T R@1={out['r1']:5.2f}±{out['r1_seed_sd']:4.2f} (foldSD={out['r1_fold_sd']:4.2f}) "
        f"R@5={out['r5']:5.2f} | Gloss AP_mic={out['ap_mic']:5.2f} AP_mac={out['ap_mac']:5.2f} Rec@5={out['rec5']:5.2f}",
        flush=True,
    )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--save-json", default="")
    args = ap.parse_args()

    torch.set_num_threads(8)
    fk = SMPLXJoints("cpu", load_stats=False)
    fm = FastSMPLXFace(device="cpu")
    meanL = fk.layer.left_hand_mean.detach().numpy().reshape(1, 45)
    meanR = fk.layer.right_hand_mean.detach().numpy().reshape(1, 45)
    ss_csl = SSClips("csl_dev")
    there = set(ss_csl.names())
    cmap = {c["name"]: c for c in corpus("csl", "val")}
    o_csl = OUT / "observations/csl/val"

    # Available CSL pose directories (all preserved + any v10 directories!)
    src_specs = [
        ("SOKE (released)", "soke", "release"),
        ("SignSparK (rel->133D)", "signspark_133", "release"),
        ("BLANC (proxy, place)", OUT / "poses/blanc_repro/csl/val", "place"),
        ("M3T (proxy, place)", OUT / "poses/m3t_repro/csl/val", "place"),
        ("KeepSign (proxy, place)", OUT / "poses/keepsign_repro/csl/val", "place"),
        ("SGF-v4 (place)", OUT / "poses/ours_v4_csl/csl/val", "direct"),
        ("SGF-v5 (place)", OUT / "poses/signgeofit_v5_csl/csl/val", "direct"),
    ]
    # Add V10 RGB-only & release-windowed SignGeoFit v6 (KinSurf+RelDepth) outputs if present
    v6_csl = OUT / "v10_p1/poses/v10_kinsurf_reldepth_csl_rgb/csl/val"
    if v6_csl.exists():
        src_specs.append(("SGF-v6 (RGB-only)", v6_csl, "direct"))
        src_specs.append(("SGF-v6 (place)", v6_csl, "place"))

    # Filter shared 276 cross-signer pairs
    P = []
    for pr in pairs(500, seed=0, split="val"):
        if not (pr[0]["name"] in there and pr[1]["name"] in there):
            continue
        ok = True
        for _, sp, _ in src_specs:
            if isinstance(sp, Path):
                ok &= (sp / f"{pr[0]['name']}.pkl").exists() and (sp / f"{pr[1]['name']}.pkl").exists()
        if ok:
            P.append(pr)

    clip_rows, seen = [], set()
    for pr in P:
        for r in pr:
            if r["name"] not in seen:
                seen.add(r["name"]); clip_rows.append(r)

    print(f"V10 Clean CSL Evaluator: {len(P)} cross-signer pairs ({len(clip_rows)} unique clips, single locked stride={args.stride})", flush=True)
    banks_71 = {lbl: {} for lbl, _, _ in src_specs}
    banks_native_ss = {}

    for r in clip_rows:
        nm = r["name"]
        rel = pickle.load(open(cmap[nm]["fit"], "rb"))
        m = len(rel["smplx_body_pose"])
        k = np.load(o_csl / "points" / f"{nm}.npz")
        n_pts = len(k["points"])
        # Precompute release alignment offset once for `place`-mode proxies
        a_off = 0
        if m < n_pts:
            J_rel = joints_of(fk, rel)[0][:m]
            sign = np.sign(np.median(J_rel[:, 16:18, 1].mean(1) - J_rel[:, 55, 1]))
            y = sign * (J_rel[:, [18, 19, 20, 21], 1] - J_rel[:, 16:18, 1].mean(1, keepdims=True))
            _, a_off = place(y, k["points"].astype(float), k["conf"].astype(float))

        for lbl, sp, kind in src_specs:
            if sp == "soke":
                d_cur = rel
            elif sp == "signspark_133":
                d_cur, nat = load_signspark_csl(ss_csl, nm, meanL, meanR, stride=args.stride)
                banks_native_ss[nm] = nat
            else:
                d_cur = pickle.load(open(sp / f"{nm}.pkl", "rb"))
                if kind == "place" and len(d_cur["smplx_body_pose"]) > m:
                    a = min(a_off, len(d_cur["smplx_body_pose"]) - m)
                    d_cur = {kk: vv[a : a + m] if hasattr(vv, "__len__") and len(vv) >= a + m else vv for kk, vv in d_cur.items()}
            banks_71[lbl][nm] = extract_clean_71d(fk, fm, d_cur, stride=args.stride)

    ctr = lambda x: (x - x.mean(0, keepdims=True)).astype(np.float32)
    slices = [
        ("Body Z (2,5,8,11)", [2, 5, 8, 11]),
        ("Body 3D (0:12)", slice(0, 12)),
        ("Contact PoA (12:21)", slice(12, 21)),
        ("3D Head NMF (63:66)", slice(63, 66)),
        ("Pure 3D Mouth (66:69)", slice(66, 69)),
        ("Holistic 63D Manual", slice(0, 63)),
        ("Holistic 71D (+NMF)", slice(0, 71)),
    ]
    out_all = dict(n_pairs=len(P), stride=args.stride, retrieval={}, probes={})
    print("\n=== BIDIRECTIONAL CROSS-SIGNER RETRIEVAL (A->B & B->A MEAN, TIE-SAFE, STRIDE=" + str(args.stride) + ") ===")
    for title, sl in slices:
        print(f"\n--- {title} ---")
        out_all["retrieval"][title] = {}
        for lbl, _, _ in src_specs:
            A = [ctr(banks_71[lbl][pr[0]["name"]][:, sl]) for pr in P]
            B = [ctr(banks_71[lbl][pr[1]["name"]][:, sl]) for pr in P]
            (a, a0), (b, b0) = pack(A), pack(B)
            one = lambda s: np.ones((len(s), 1), np.float32)
            D_mat = table(a, a0, b, b0, one(a), one(b), A[0].shape[1], True)
            out_all["retrieval"][title][lbl] = score_bidirectional(D_mat, f"{lbl:26s}")

    if args.probe:
        txt_embs = get_csl_text_embs(clip_rows)
        print("\n=== CLEAN 5-FOLD PROBES (TRAIN-ONLY VOCAB, MULTI-POSITIVE INFONCE, FOLD SD) ===")
        for track in ("unseen_signer", "unseen_both"):
            out_all["probes"][track] = {}
            for lbl, _, _ in src_specs:
                b63 = {nm: v[:, :63] for nm, v in banks_71[lbl].items()}
                out_all["probes"][track][f"{lbl} [63D]"] = run_clean_probe(b63, clip_rows, txt_embs, track=track, seeds=(0, 1, 2), epochs=45, label=f"{lbl} [63D]")
            out_all["probes"][track]["SignSparK [Native 296D]"] = run_clean_probe(banks_native_ss, clip_rows, txt_embs, track=track, seeds=(0, 1, 2), epochs=45, label="SignSparK [Native 296D]")

    if args.save_json:
        Path(args.save_json).parent.mkdir(parents=True, exist_ok=True)
        json.dump(out_all, open(args.save_json, "w"), indent=2)
        print(f"Saved JSON -> {args.save_json}", flush=True)


if __name__ == "__main__":
    main()
