"""Table 3 (Vòng 7): CSL-Daily 276 Cross-Signer Pairs + 5-Fold Signer-Disjoint SLR for SignGeoFit v5."""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if p.name == "src" and (p / "_paths.py").exists())))
import _paths  # noqa: E402,F401

import pickle
from collections import Counter
import numpy as np
import torch

from benchmark_pose_quality_slr import extract_unified_3d_geom, get_csl_text_embs, run_5fold_slr
from clips import OUT
from fit_face import FastSMPLXFace
from second_signer import pack, pairs, score as score_ret, table
from signspark import Clips as SSClips
from slp.data.sign_smplx import feats133
from slp.evaluation.smplx_fk import SMPLXJoints


def main():
    torch.set_num_threads(8)
    fk = SMPLXJoints("cpu", load_stats=False)
    fm = FastSMPLXFace(device="cpu")
    ss_csl = SSClips("csl_dev")
    there = set(ss_csl.names())
    p_v5 = OUT / "poses/signgeofit_v5_csl/csl/val"
    P = [
        pr for pr in pairs(500, seed=0, split="val")
        if pr[0]["name"] in there and pr[1]["name"] in there
        and (p_v5 / f"{pr[0]['name']}.pkl").exists() and (p_v5 / f"{pr[1]['name']}.pkl").exists()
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

    g5_b, b_v5_133, b_v5_63, b_v5_71 = {}, {}, {}, {}
    lh_zero = []
    for r in clip_rows:
        nm = r["name"]
        d5 = pickle.load(open(p_v5 / f"{nm}.pkl", "rb"))
        st = d5.get("hand_state", np.ones((len(d5["smplx_body_pose"]), 2)))
        lh_zero.append((st[:, 0] == 0).mean())
        f133 = feats133(d5)[::2].copy()
        f133[:, 120:133] -= f133[:, 120:133].mean(0, keepdims=True)
        f133[:, [0, 1, 2, 9, 10, 11]] -= f133[:, [0, 1, 2, 9, 10, 11]].mean(0, keepdims=True)
        b_v5_133[nm] = f133
        g5 = extract_unified_3d_geom(fk, fm, d5, stride=2)
        g5_b[nm] = g5[::2]
        b_v5_63[nm] = g5[:, :63]
        g5c = g5.copy()
        g5c[:, 63:71] -= g5c[:, 63:71].mean(0, keepdims=True)
        b_v5_71[nm] = g5c

    print(f"=== PROTOCOL 14A (CSL-DAILY {len(P)} PAIRS): SIGNGEOFIT V5 (L-hand rest rate={100*np.mean(lh_zero):.1f}%) ===", flush=True)
    ctr = lambda x: (x - x.mean(0, keepdims=True)).astype(np.float32)
    for title, sl in (
        ("Body 3D (0:12)", slice(0, 12)),
        ("Body DEPTH (2,5,8,11)", [2, 5, 8, 11]),
        ("Contact PoA 3D (12:21)", slice(12, 21)),
        ("Left Palm (21:27)", slice(21, 27)),
        ("Right Palm (27:33)", slice(27, 33)),
        ("Fingertips L+R (33:63)", slice(33, 63)),
        ("Full Holistic 63D Manual", slice(0, 63)),
        ("Full Holistic 71D (+NMF)", slice(0, 71)),
    ):
        A = [ctr(g5_b[pr[0]["name"]][:, sl]) for pr in P]
        B = [ctr(g5_b[pr[1]["name"]][:, sl]) for pr in P]
        (a, a0), (b, b0) = pack(A), pack(B)
        one = lambda s: np.ones((len(s), 1), np.float32)
        score_ret(table(a, a0, b, b0, one(a), one(b), A[0].shape[1], True), f"SignGeoFit_v5 | {title}")

    print("\n=== PROTOCOL 14B (5-FOLD SIGNER-DISJOINT SLR & S2T RETRIEVAL, 3 SEEDS): SIGNGEOFIT V5 ===", flush=True)
    for label, bk in (
        ("SignGeoFit v5 133D (ctr NMF)", b_v5_133),
        ("SignGeoFit v5 63D Manual", b_v5_63),
        ("SignGeoFit v5 71D (+ctr NMF)", b_v5_71),
    ):
        run_5fold_slr(bk, clip_rows, txt_embs, gloss_mat, seeds=(0, 1, 2), epochs=45, label=label)


if __name__ == "__main__":
    main()
