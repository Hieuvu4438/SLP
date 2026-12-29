"""Complete Fairplay SLP Pseudo-GT Benchmark Evaluator (Vòng 8 — Filling EVERY Cell of Table A!).

Evaluates ALL competing SLP Pseudo-GT pipelines apples-to-apples across ALL 4 Benchmarks:
  1. SGNify Clean (57 signs, 1,493 central frames, 2,000-resample sign bootstrap SE):
       SOKE (OSX+WiLoR+Eq.S1 repro), SignSparK (NLF+WiLoR+SMIRK repro), BLANC (Eq.11-12), M3T/LaCRoS (Eq.0.C),
       KEEPSIGN (Eq.12-14+6D SG), SignGeoFit v4 (world/canon), SignGeoFit v5 (world/canon).
  2. SGNify-Blur (57 signs, 1,493 central frames on IDENTICAL directional motion blur `hands*_blur`):
       SOKE_blur, SignSparK_blur, BLANC_blur, M3T_blur, KEEPSIGN_blur, SignGeoFit_v5_blur!
  3. How2Sign Two-Camera Unseen 1-3 (84 clips / 127 tracks, 4,099 hand frames + True 3D Contact + Mesh Penetration):
       NSA/SOKE (official), SignSparK (repro, all 84 clips!), BLANC (Eq.11-12), M3T/LaCRoS (Eq.0.C),
       KEEPSIGN (Eq.12-14+6D SG), SignGeoFit v4, SignGeoFit v5!
  4. CSL-Daily Zero-Shot (552 clips / 276 pairs + 5-Fold Signer-Disjoint SLR, 3 seeds, EXACT `place()` window):
       SOKE (official), SignSparK (official — NOW converted to Unified 63D/71D with flat_hand_mean & 56D FLAME!),
       BLANC (Eq.11-12 repro), M3T/LaCRoS (Eq.0.C repro), KEEPSIGN (Eq.12-14+6D SG, NLF init), SignGeoFit v4 & v5!

Usage:
  CUDA_VISIBLE_DEVICES="" python audit_v8_slp_tableA_complete.py [--part sgnify|blur|h2s|csl|all]
"""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if p.name == "src" and (p / "_paths.py").exists())))
import _paths  # noqa: E402,F401

import argparse
import io
import pickle
from collections import Counter
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from audit_v6_full_benchmark import eval_h2s_all_papers
from audit_v7_master_benchmark import _pred_pkl_dir
from benchmark_pose_quality_slr import extract_unified_3d_geom, get_csl_text_embs, run_5fold_slr
from build import place
from clips import OUT, corpus
from eval_sgnify_official_mesh import build_central_cache, load_eval_meta
from fit_face import FastSMPLXFace
from place_in_image import body as joints_of
from second_signer import pack, pairs, score as score_ret, table
from signspark import Clips as SSClips, matrix as ss_matrix, released as ss_released
from slp.data.sign_smplx import feats133
from slp.evaluation.smplx_fk import SMPLXJoints
from third_party_sgnify import eval_with_bootstrap


def run_sgnify_clean(fk):
    print("=" * 165)
    print("TABLE A-1: SGNIFY CLEAN (57 SIGNS, 1,493 CENTRAL FRAMES) — ALL SLP PSEUDO-GT PIPELINES (+ 2,000 BOOTSTRAP SE)")
    print("=" * 165)
    meta = load_eval_meta()
    cache = build_central_cache(meta)
    for folder, lbl in (
        ("soke_repro", "SOKE (OSX+WiLoR+Eq.S1 repro)"),
        ("signspark_repro", "SignSparK (NLF+WiLoR repro)"),
        ("blanc_repro", "BLANC (Eq.11-12 repro)"),
        ("m3t_repro", "M3T/LaCRoS (Eq.0.C repro)"),
        ("keepsign_repro", "KEEPSIGN (Eq.12-14+SG repro)"),
        ("signgeofit_v5_canon", "SignGeoFit v5 (canonical)"),
        ("signgeofit_v5_world", "SignGeoFit v5 (world)"),
    ):
        eval_with_bootstrap(meta, cache, lbl, _pred_pkl_dir(fk, folder))


def run_sgnify_blur(fk):
    print("\n" + "=" * 165)
    print("TABLE A-2: SGNIFY-BLUR (DIRECTIONAL MOTION BLUR L=21px ON FASTEST 30% FRAMES, 1,493 CENTRAL FRAMES) — ALL SLP PIPELINES")
    print("=" * 165)
    meta = load_eval_meta()
    cache = build_central_cache(meta)
    for folder, lbl in (
        ("soke_repro_blur", "SOKE (repro, blur)"),
        ("signspark_repro_blur", "SignSparK (repro, blur)"),
        ("blanc_repro_blur", "BLANC (repro, blur)"),
        ("m3t_repro_blur", "M3T/LaCRoS (repro, blur)"),
        ("keepsign_repro_blur", "KEEPSIGN (repro, blur+rep)"),
        ("signgeofit_v5_blur", "SignGeoFit v5 (blur+Rray+gate)"),
    ):
        eval_with_bootstrap(meta, cache, lbl, _pred_pkl_dir(fk, folder))


def run_h2s_signspark(fk):
    print("\n" + "=" * 165)
    print("TABLE A-3: HOW2SIGN 2-CAM UNSEEN 1-3 (EXACT 84 CLIPS / 127 TRACKS) — SIGNSPARK REPRO + ALL SLP PIPELINES")
    print("=" * 165)
    eval_h2s_all_papers(["signspark_repro", "blanc_repro", "m3t_repro", "keepsign_repro", "ours_v4", "signgeofit_v5"])


def run_csl_all_slp(fk):
    print("\n" + "=" * 165)
    print("TABLE A-4: CSL-DAILY 552 CLIPS / 276 PAIRS & 5-FOLD SIGNER-DISJOINT SLR — ALL SLP PIPELINES (EXACT place() WINDOW!)")
    print("=" * 165)
    fm = FastSMPLXFace(device="cpu")
    ss_csl = SSClips("csl_dev")
    there = set(ss_csl.names())
    cmap = {c["name"]: c for c in corpus("csl", "val")}
    o_csl = OUT / "observations/csl/val"
    meanL = fk.layer.left_hand_mean.detach().numpy().reshape(1, 45)
    meanR = fk.layer.right_hand_mean.detach().numpy().reshape(1, 45)

    p_v5 = OUT / "poses/signgeofit_v5_csl/csl/val"
    p_bl = OUT / "poses/blanc_repro/csl/val"
    p_ks = OUT / "poses/keepsign_repro/csl/val"

    P = [
        pr for pr in pairs(500, seed=0, split="val")
        if pr[0]["name"] in there and pr[1]["name"] in there
        and (p_v5 / f"{pr[0]['name']}.pkl").exists() and (p_v5 / f"{pr[1]['name']}.pkl").exists()
        and (p_bl / f"{pr[0]['name']}.pkl").exists() and (p_bl / f"{pr[1]['name']}.pkl").exists()
        and (p_ks / f"{pr[0]['name']}.pkl").exists() and (p_ks / f"{pr[1]['name']}.pkl").exists()
    ]
    clip_rows, seen = [], set()
    for pr in P:
        for r in pr:
            if r["name"] not in seen:
                seen.add(r["name"])
                clip_rows.append(r)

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
    txt_embs = get_csl_text_embs(clip_rows)

    # Evaluate the 3 newly filled CSL pipelines: SignSparK (official Unified 63D/71D!), BLANC (repro), KEEPSIGN (repro, NLF init)
    banks_276 = {"SignSparK(off)": {}, "BLANC(repro)  ": {}, "KEEPSIGN(repr)": {}}
    banks_133 = {"SignSparK(off)": {}, "BLANC(repro)  ": {}, "KEEPSIGN(repr)": {}}
    banks_63 = {"SignSparK(off)": {}, "BLANC(repro)  ": {}, "KEEPSIGN(repr)": {}}
    banks_71 = {"SignSparK(off)": {}, "BLANC(repro)  ": {}, "KEEPSIGN(repr)": {}}
    corrs = []

    for r in clip_rows:
        nm = r["name"]
        rel = pickle.load(open(cmap[nm]["fit"], "rb"))
        d5 = pickle.load(open(p_v5 / f"{nm}.pkl", "rb"))
        m = len(d5["smplx_body_pose"])
        k = np.load(o_csl / "points" / f"{nm}.npz")

        # Exact active window alignment for full-video repros (BLANC, KEEPSIGN)
        dbl = pickle.load(open(p_bl / f"{nm}.pkl", "rb"))
        dks = pickle.load(open(p_ks / f"{nm}.pkl", "rb"))
        n_full = min(len(dbl["smplx_body_pose"]), len(dks["smplx_body_pose"]), len(k["points"]))
        if m < n_full:
            J_rel = joints_of(fk, rel)[0][:m]
            sign = np.sign(np.median(J_rel[:, 16:18, 1].mean(1) - J_rel[:, 55, 1]))
            y = sign * (J_rel[:, [18, 19, 20, 21], 1] - J_rel[:, 16:18, 1].mean(1, keepdims=True))
            sc, a = place(y, k["points"][:n_full].astype(float), k["conf"][:n_full].astype(float))
            corrs.append(sc)
        else:
            a = 0
            corrs.append(1.0)
        a = min(a, max(0, n_full - m))

        dbl_w = {kk: vv[a : a + m] if hasattr(vv, "__len__") and len(vv) >= a + m else vv for kk, vv in dbl.items()}
        dks_w = {kk: vv[a : a + m] if hasattr(vv, "__len__") and len(vv) >= a + m else vv for kk, vv in dks.items()}

        # Official SignSparK converted fairly into SMPL-X 133D (subtracting flat_hand_mean + loading 56D FLAME jaw/expr!)
        d_ss = ss_released(ss_csl.get(nm))
        d_ss["smplx_lhand_pose"] = (d_ss["smplx_lhand_pose"] - meanL).astype(np.float32)
        d_ss["smplx_rhand_pose"] = (d_ss["smplx_rhand_pose"] - meanR).astype(np.float32)
        v_raw = ss_csl.t.get(nm.encode())
        if v_raw is not None:
            z_ss = np.load(io.BytesIO(v_raw), allow_pickle=False)
            if "face_features" in z_ss:
                ff = z_ss["face_features"].astype(np.float64)
                nf = min(len(ff), len(d_ss["smplx_jaw_pose"]))
                d_ss["smplx_jaw_pose"][:nf] = Rotation.from_matrix(ss_matrix(ff[:nf, :6].reshape(nf, 1, 6), True).reshape(-1, 3, 3)).as_rotvec().astype(np.float32)
                d_ss["smplx_expr"][:nf] = ff[:nf, 6:16].astype(np.float32)

        for tag, d_cur in (("SignSparK(off)", d_ss), ("BLANC(repro)  ", dbl_w), ("KEEPSIGN(repr)", dks_w)):
            f133 = feats133(d_cur)[::2].copy()
            f133[:, 120:133] -= f133[:, 120:133].mean(0, keepdims=True)
            f133[:, [0, 1, 2, 9, 10, 11]] -= f133[:, [0, 1, 2, 9, 10, 11]].mean(0, keepdims=True)
            banks_133[tag][nm] = f133
            g = extract_unified_3d_geom(fk, fm, d_cur, stride=2)
            banks_276[tag][nm] = g[::2]
            banks_63[tag][nm] = g[:, :63]
            gc = g.copy()
            gc[:, 63:71] -= gc[:, 63:71].mean(0, keepdims=True)
            banks_71[tag][nm] = gc

    print(f"Aligned {len(clip_rows)} clips ({len(P)} pairs, median place_corr={np.median(corrs):.3f})", flush=True)
    ctr = lambda x: (x - x.mean(0, keepdims=True)).astype(np.float32)
    for title, sl in (
        ("Body 3D (0:12)", slice(0, 12)),
        ("Body DEPTH (2,5,8,11)", [2, 5, 8, 11]),
        ("Contact PoA 3D (12:21)", slice(12, 21)),
        ("Left Palm (21:27)", slice(21, 27)),
        ("Right Palm (27:33)", slice(27, 33)),
        ("Fingertips L+R (33:63)", slice(33, 63)),
        ("3D Face/Mouth (63:68)", slice(63, 68)),
        ("Full Holistic 63D Manual", slice(0, 63)),
        ("Full Holistic 71D (+NMF)", slice(0, 71)),
    ):
        for tag in ("SignSparK(off)", "BLANC(repro)  ", "KEEPSIGN(repr)"):
            A = [ctr(banks_276[tag][pr[0]["name"]][:, sl]) for pr in P]
            B = [ctr(banks_276[tag][pr[1]["name"]][:, sl]) for pr in P]
            (a, a0), (b, b0) = pack(A), pack(B)
            one = lambda s: np.ones((len(s), 1), np.float32)
            score_ret(table(a, a0, b, b0, one(a), one(b), A[0].shape[1], True), f"{tag} | {title}")

    print("\n=== PROTOCOL 14B (5-FOLD SIGNER-DISJOINT SLR & S2T, 3 SEEDS) ===", flush=True)
    for tag in ("SignSparK(off)", "BLANC(repro)  ", "KEEPSIGN(repr)"):
        run_5fold_slr(banks_133[tag], clip_rows, txt_embs, gloss_mat, seeds=(0, 1, 2), epochs=45, label=f"{tag} 133D (ctr NMF)")
        run_5fold_slr(banks_63[tag], clip_rows, txt_embs, gloss_mat, seeds=(0, 1, 2), epochs=45, label=f"{tag} 63D Manual")
        run_5fold_slr(banks_71[tag], clip_rows, txt_embs, gloss_mat, seeds=(0, 1, 2), epochs=45, label=f"{tag} 71D (+ctr NMF)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["sgnify", "blur", "h2s", "csl", "all"], default="all")
    args = ap.parse_args()
    torch.set_num_threads(8)
    fk = SMPLXJoints("cpu", load_stats=False)
    if args.part in ("sgnify", "all"):
        run_sgnify_clean(fk)
    if args.part in ("blur", "all"):
        run_sgnify_blur(fk)
    if args.part in ("h2s", "all"):
        run_h2s_signspark(fk)
    if args.part in ("csl", "all"):
        run_csl_all_slp(fk)


if __name__ == "__main__":
    main()
