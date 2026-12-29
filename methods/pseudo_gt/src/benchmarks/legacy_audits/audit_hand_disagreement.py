"""Audit cross-model geometric disagreement (WiLoR 2D vs RTMW 2D) & blur as hand-failure predictors. (CPU)

Grounded in docs/sources/B_reconstruction_techniques.md Sec. 4b:
  Tests whether cross-model disagreement ||wilor_kp2d - rtmw_kp2d|| / shoulder_width predicts true 3D hand error
  against the two-camera skeleton on How2Sign val (123 clips), compared against raw RTMW hand confidence and NLF-L wrist
  uncertainty. Reports Spearman correlation, AUROC for large errors (>3 cm 3D tip error or >30 deg palm error),
  and error-rejection curves (error remaining after dropping top 10%, 20%, 30% flagged frames).
"""

import sys as _sys; from pathlib import Path as _Path; _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if p.name == 'src' and (p / '_paths.py').exists()))); import _paths  # noqa: E402,F401
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from against_two_cameras import REF, names  # noqa: E402
from clips import OUT, how2sign_signer  # noqa: E402
from hands_two_cameras import TIPS, normal as hand_normal, reference as hand_ref  # noqa: E402

VAL = OUT / "observations/how2sign/val"
BAD = "3HCjTYIijec_9-2-rgb_front"


def auroc(scores, labels):
    """Exact rank-based AUROC (higher score = more likely positive/failure)."""
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1)
    return float((ranks[labels == 1].sum() - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))


def main():
    rows = []
    for c in names():
        cid = c["name"]
        if cid == BAD:
            continue
        f_idx, ref = hand_ref(cid)
        kp = np.load(VAL / "points" / f"{cid}.npz")
        zh = np.load(VAL / "hands1" / f"{cid}.npz")
        zb = np.load(VAL / "body" / f"{cid}.npz")
        pts2d = kp["points"].astype(float)
        cnf2d = kp["conf"].astype(float)
        sh_w = np.median(np.linalg.norm(pts2d[:, 5] - pts2d[:, 6], axis=-1))
        h3 = zh["xyz"].astype(float)
        h2 = zh["points"].astype(float)
        ndbt = zb["doubt"].astype(float)

        for z, (hsl, w_smplx) in enumerate([(slice(91, 112), 20), (slice(112, 133), 21)]):
            Y, K, palm = ref[z]
            n_use = min(len(f_idx), len(h3))
            fi = f_idx[:n_use]
            fi = fi[fi < len(h3)]
            Y, K, palm = Y[: len(fi)], K[: len(fi)], palm[: len(fi)]
            X = h3[fi, z] - h3[fi, z, :1]
            m = palm & (np.abs(X).sum((1, 2)) > 0)
            if m.sum() < 20:
                continue
            Xm, Ym, Km = X[m], Y[m], K[m]
            Xm = Xm * np.median(np.linalg.norm(Ym[:, 9], axis=-1)) / np.median(np.linalg.norm(Xm[:, 9], axis=-1))
            na, _ = hand_normal(Xm)
            nb, _ = hand_normal(Ym)
            palm_err = np.degrees(np.arccos(np.clip((na * nb).sum(-1), -1, 1)))
            tip_err = np.linalg.norm((Xm - Ym)[:, TIPS], axis=-1).mean(-1) * 100.0  # cm

            # Predictors (all strictly front-view monocular observables!)
            fim = fi[m]
            # 1) Cross-model 2D hand disagreement (WiLoR projected 2D vs RTMW 2D), normalized by shoulder width
            dis_2d = np.linalg.norm(h2[fim, z] - pts2d[fim, hsl], axis=-1).mean(-1) / max(sh_w, 1.0) * 33.0  # approx cm
            # 2) Negative RTMW hand confidence (lower conf -> higher risk)
            neg_rtmw_conf = -cnf2d[fim, hsl].mean(-1)
            # 3) NLF-L wrist uncertainty (cm)
            nlf_u = ndbt[fim, w_smplx] * 100.0
            # 4) Hand speed in 2D (proxy for motion blur!)
            v2 = np.zeros(len(pts2d))
            v2[1:] = np.linalg.norm(pts2d[1:, hsl.start] - pts2d[:-1, hsl.start], axis=-1) / max(sh_w, 1.0) * 33.0 * 24.0  # cm/s
            spd = v2[fim]

            for i in range(len(fim)):
                rows.append((z, how2sign_signer(cid), palm_err[i], tip_err[i], dis_2d[i], neg_rtmw_conf[i], nlf_u[i], spd[i]))

    A = np.asarray(rows, dtype=float)
    print(f"Hand failure predictor audit on {len(A)} clean two-camera hand frames (near={int((A[:,0]==0).sum())}, far={int((A[:,0]==1).sum())})")
    for target_name, col, thresh in [("Tip 3D error (cm, fail > 3.5cm)", 3, 3.5), ("Palm angle error (deg, fail > 25deg)", 2, 25.0)]:
        err = A[:, col]
        fail = (err > thresh).astype(int)
        print(f"\n=== Target: {target_name} (mean={err.mean():.2f}, fail_rate={100*fail.mean():.1f}%) ===")
        # Also build combined z-score predictor (disagreement + neg_conf + speed)
        z_norm = lambda v: (v - v.mean()) / max(v.std(), 1e-6)
        comb = z_norm(A[:, 4]) + z_norm(A[:, 5]) + 0.5 * z_norm(A[:, 7])
        preds = [
            ("WiLoR-RTMW 2D disagreement", A[:, 4]),
            ("Neg RTMW hand confidence", A[:, 5]),
            ("NLF-L wrist uncertainty", A[:, 6]),
            ("2D wrist speed (blur proxy)", A[:, 7]),
            ("Combined (dis + conf + spd)", comb),
        ]
        for pname, sc in preds:
            rho = spearmanr(sc, err).statistic
            auc = auroc(sc, fail)
            # Error remaining after dropping top 10%, 20%, 30% highest-risk frames
            rems = []
            for drop in (0.10, 0.20, 0.30):
                cut = np.percentile(sc, 100 * (1 - drop))
                rems.append(err[sc <= cut].mean())
            print(f"  {pname:28s}: rho={rho:+.3f} AUROC={auc*100:5.1f}% | mean_err drop 0/10/20/30% = {err.mean():.2f} -> {rems[0]:.2f} / {rems[1]:.2f} / {rems[2]:.2f}")


if __name__ == "__main__":
    main()
