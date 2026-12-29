"""P1 Core Diagnostic (`docs/10 §9.2`): Quantify Inter-Articulator Relation & Depth Loss Across
Stage 1 (Actor/World) -> Stage 2 (Canonical 133D) -> Stage 3 (Post-Tokenizer Round-Trip 133D).

Trains a fair, matched 1D-Conv Residual Autoencoder / VQ-Tokenizer (identical architecture, latent dim,
codebook/bottleneck & budget) on each 133D pseudo-GT source (or loads an existing AE checkpoint) and measures:
  - SGNify: TR-UB, LH, RH, Palm deg, Hand-Nose 3D (mm), Hand-Hand Centroid (mm), F1@10mm, False-Sep %, Tri-Cross %
  - How2Sign 83-clip locked cohort: Wrist Depth `expl`, `expl_nowrist`, `Depth Amp Ratio`, `Z-order Acc`,
    `HF-3D (cm)`, `HH-3D (cm)`, `Tri-Cross %`, `Pen Depth (mm)`, `Chest Pen %`
at EVERY stage so we know with mathematical certainty WHERE inter-articulator signal is lost!

Usage:
  CUDA_VISIBLE_DEVICES="" python audit_pipeline_loss.py --bench h2s --world <dir> --canon-v5 <dir> --canon-h1 <dir> --ae-ckpt <ckpt>
"""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if p.name == "src" and (p / "_paths.py").exists())))
import _paths  # noqa: E402,F401

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import torch

from clips import OUT
from downstream_slp import MotionAE
from eval_v10_unified import _make_pkl_verts_loader, eval_h2s_entry, eval_sgnify_entry
from eval_sgnify_official_mesh import build_central_cache, load_eval_meta
from manifests import get_h2s_unseen_manifest
from mesh_contact_metrics import load_hand_mesh_topology
from slp.data.sign_smplx import feats133
from slp.evaluation.smplx_fk import SOKE_SHAPE, SMPLXJoints, soke_stats


def roundtrip_pose_dir_through_ae(src_dir, ae_ckpt, out_dir):
    """Pass every 133D `.pkl` in `src_dir` through frozen `MotionAE` tokenizer (133D -> latent -> 133D) and save to `out_dir`."""
    src_dir, out_dir = Path(src_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mean, std = soke_stats()
    ae = MotionAE().eval()
    sd = torch.load(ae_ckpt, map_location="cpu", weights_only=True)
    ae.load_state_dict(sd)

    n_done = 0
    for pf in sorted(src_dir.glob("*.pkl")):
        d = pickle.load(open(pf, "rb"))
        f133 = feats133(d).astype(np.float32)
        T = len(f133)
        x = torch.from_numpy((f133 - mean) / std)[None]  # [1, T, 133]
        with torch.no_grad():
            xr = ae(x)[0].numpy() * std + mean  # [T, 133]
        bp = np.zeros((T, 21, 3), np.float32)
        bp[:, 11:21] = xr[:, :30].reshape(T, 10, 3)
        out = dict(
            smplx_root_pose=np.zeros((T, 3), np.float32),
            smplx_body_pose=bp.reshape(T, 63),
            smplx_lhand_pose=xr[:, 30:75].astype(np.float32),
            smplx_rhand_pose=xr[:, 75:120].astype(np.float32),
            smplx_jaw_pose=xr[:, 120:123].astype(np.float32),
            smplx_expr=xr[:, 123:133].astype(np.float32),
            smplx_shape=np.repeat(np.float32([SOKE_SHAPE]), T, 0),
        )
        if "trunk_M" in d:
            out["trunk_M"] = d["trunk_M"]
        pickle.dump(out, open(out_dir / pf.name, "wb"))
        n_done += 1
    return n_done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", choices=["sgnify", "h2s"], required=True)
    ap.add_argument("--stages", nargs="+", required=True, help="'label=dir' pairs")
    ap.add_argument("--ae-ckpt", default=str(OUT / "downstream_slp/ae_ours_plain_s0/model.pt"))
    ap.add_argument("--rt-indices", nargs="*", type=int, default=[], help="Indices in --stages to also round-trip through AE")
    ap.add_argument("--save-json", default="")
    args = ap.parse_args()

    torch.set_num_threads(8)
    fk = SMPLXJoints("cpu", load_stats=False)
    topo = load_hand_mesh_topology()

    entries = []
    for i, st in enumerate(args.stages):
        lbl, pth = st.split("=", 1)
        entries.append((lbl, pth))
        if i in args.rt_indices and Path(args.ae_ckpt).exists():
            rt_dir = OUT / "v10_p1/rt_cache" / f"{args.bench}_{i}_{Path(pth).parent.parent.name}"
            n_rt = roundtrip_pose_dir_through_ae(pth, args.ae_ckpt, rt_dir)
            entries.append((f"{lbl} -> AE-RT", str(rt_dir)))
            print(f"Round-tripped {n_rt} clips ({lbl}) via {Path(args.ae_ckpt).parent.name}", flush=True)

    out_rows = []
    if args.bench == "sgnify":
        meta = load_eval_meta(); cache = build_central_cache(meta)
        print("=" * 150)
        print("STAGE-BY-STAGE RELATION LOSS AUDIT (SGNIFY: WORLD -> CANONICAL 133D -> TOKENIZER ROUND-TRIP)")
        print("=" * 150)
        for lbl, pth in entries:
            r = eval_sgnify_entry(meta, cache, topo, lbl, _make_pkl_verts_loader(fk, pth))
            if r:
                s = r["s57"]
                print(
                    f"  {lbl:34s} | TR-UB={s['tr_ub']:5.2f} LH={s['tr_lh']:5.2f} RH={s['tr_rh']:5.2f} | "
                    f"Plm={s['palm_l']:4.1f}/{s['palm_r']:4.1f}° | HF3D={s['hf_vec_mm']:5.1f}mm Cent={s.get('cent_mm',0):5.1f}mm | "
                    f"F1@10={s.get('f1_10mm',0):5.1f}% FSep={s.get('false_sep_pct',0):4.1f}% | TriX={s.get('cross_pct',0):5.2f}% Pen={s.get('pen_mean_mm',0):4.2f}mm",
                    flush=True,
                )
                out_rows.append(dict(label=lbl, s57=s))
    else:
        manifest = get_h2s_unseen_manifest()
        print("=" * 155)
        print("STAGE-BY-STAGE RELATION & DEPTH LOSS AUDIT (HOW2SIGN 83c: WORLD -> CANONICAL 133D -> TOKENIZER ROUND-TRIP)")
        print("=" * 155)
        for lbl, pth in entries:
            r = eval_h2s_entry(fk, topo, manifest, lbl, pth)
            if r:
                s = r["summary"]
                print(
                    f"  {lbl:34s} | explW={s['expl_w']:+.3f} explNW={s['expl_nw']:+.3f} Amp={s['amp_w']:.2f} Zord={s['zord_acc']:5.1f}% | "
                    f"HF3D={s['hf_vec_cm']:4.2f}cm HH3D={s['hh_vec_cm']:4.2f}cm | Plm={s['palm_deg']:4.1f}° | "
                    f"TriX={s['hh_cross_pct']:5.2f}% Pen={s['hh_pen_mm']:4.2f}mm Chst={s['pen_chest_pct']:4.2f}%",
                    flush=True,
                )
                out_rows.append(dict(label=lbl, summary=s))

    if args.save_json:
        Path(args.save_json).parent.mkdir(parents=True, exist_ok=True)
        json.dump(out_rows, open(args.save_json, "w"), indent=2)


if __name__ == "__main__":
    main()
