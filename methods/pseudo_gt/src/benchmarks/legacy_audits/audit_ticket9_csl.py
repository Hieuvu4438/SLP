"""Ticket 9: Apples-to-apples CSL-Daily val Criterion 1f evaluation (276 cross-signer sentences) on exact matched SOKE window. (CPU)"""

import sys as _sys; from pathlib import Path as _Path; _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if p.name == 'src' and (p / '_paths.py').exists()))); import _paths  # noqa: E402,F401
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from build import place  # noqa: E402
from clips import OUT  # noqa: E402
from place_in_image import body as joints_of  # noqa: E402
from second_signer import D, pack, pairs, score, table  # noqa: E402
from second_signer_axes import SMPLX, path  # noqa: E402
from signspark import Clips, released  # noqa: E402
from slp.evaluation.smplx_fk import SMPLXJoints  # noqa: E402


def main():
    torch.set_num_threads(8)
    fk = SMPLXJoints("cpu", load_stats=False)
    P = pairs(500, seed=0, split="val")
    ss = Clips("csl_dev")
    there = set(ss.names())
    P = [p for p in P if p[0]["name"] in there and p[1]["name"] in there]
    uniq = sorted({r["name"] for pair in P for r in pair})

    # Find exact SOKE active window [a0 : a0 + m] for every one of the 552 clips via build.place()
    win = {}
    soke_arms = {}
    trims = []
    for nm in uniq:
        d = pickle.load(open(D / "CSL-Daily/poses_video_level" / f"{nm}.pkl", "rb"))
        J = joints_of(fk, d)[0]
        soke_arms[nm] = J[:, [18, 19, 20, 21]] - J[:, [16, 17]].mean(1, keepdims=True)
        kp = np.load(OUT / f"observations/csl/val/points/{nm}.npz")
        m, n = len(J), len(kp["points"])
        if m < n:
            sgn = np.sign(np.median(J[:, 16:18, 1].mean(1) - J[:, 55, 1]))
            y_rel = sgn * (J[:, [18, 19, 20, 21], 1] - J[:, 16:18, 1].mean(1, keepdims=True))
            _, a0 = place(y_rel, kp["points"], kp["conf"])
        else:
            a0, m = 0, min(m, n)
        win[nm] = slice(a0, a0 + m)
        trims.append(n - m)
    print(f"Aligned {len(win)} CSL val clips to exact SOKE active window (median trim={np.median(trims):.0f} frames, p90={np.percentile(trims, 90):.0f})")

    def get_arms(src, nm):
        if src == "soke":
            return soke_arms[nm]
        if src == "signspark":
            x = joints_of(fk, released(ss.get(nm)))[0][:, SMPLX]
            return x[:, 2:6] - x[:, :2].mean(1, keepdims=True)
        if src == "nlf_l":
            zb = np.load(OUT / f"observations/csl/val/body/{nm}.npz")
            j = zb["joints"].astype(np.float64)[:, SMPLX[:6]]
            rel = j[:, 2:6] - j[:, :2].mean(1, keepdims=True)
            arm = np.median(np.linalg.norm(j[:, 2] - j[:, 0], axis=-1) + np.linalg.norm(j[:, 4] - j[:, 2], axis=-1))
            rel = rel * (0.53 / max(arm, 1e-6))
            step = int(zb["step"]) if "step" in zb else 1
            n_full = len(np.load(OUT / f"observations/csl/val/points/{nm}.npz")["points"])
            if step > 1:
                st = np.arange(len(rel), dtype=np.float64) * step
                dt = np.clip(np.arange(n_full, dtype=np.float64), 0, st[-1])
                out = np.empty((n_full, 4, 3), np.float64)
                for q in range(4):
                    for c in range(3):
                        out[:, q, c] = np.interp(dt, st, rel[:, q, c])
                rel = out
            return rel[win[nm]]
        z = np.load(OUT / f"observations/csl/val/{src}/{nm}.npz")["points"]
        return z[win[nm], 7:11]

    for src in ("soke", "signspark", "lifter_unseen", "nlf_l", "kinv2_no_phys_w"):
        A, B = ([get_arms(src, p[k]["name"])[::2] for p in P] for k in (0, 1))
        A, B = ([x - x.mean(0) for x in V] for V in (A, B))
        print(f"\n=== {src} (MATCHED SOKE ACTIVE WINDOW, 276 CSL VAL SENTENCES) ===")
        print("  movement (sd, cm) across/up/depth:", (100 * np.std(np.concatenate(A), (0, 1))).round(2))
        res = {}
        for axes, nm_a in (((0,), "across"), ((1,), "up"), ((2,), "DEPTH only"), ((0, 1), "image plane"), ((0, 1, 2), "all three")):
            k = len(axes)
            (a, a0), (b, b0) = (pack([x[..., list(axes)].reshape(len(x), -1) for x in V]) for V in (A, B))
            one = lambda s: np.ones((len(s), 4), np.float32)  # noqa: E731
            res[nm_a] = score(table(a, a0, b, b0, one(a), one(b), k, True), nm_a)
        print(f"  >>> DELTA (all three - image plane): R@1 = {res['all three']['r1'] - res['image plane']['r1']:+.1f} | "
              f"R@5 = {res['all three']['r5'] - res['image plane']['r5']:+.1f} | AUC = {res['all three']['auc'] - res['image plane']['auc']:+.1f}")
        for title, shift in (("same sentence", 0), ("another sentence", 1)):
            rs = []
            for i in range(len(A)):
                x, y = A[i], B[(i + shift) % len(B)]
                I, J_ = path(x[..., :2].reshape(len(x), -1).astype(np.float64), y[..., :2].reshape(len(y), -1).astype(np.float64))
                u, v = x[I], y[J_]
                rs.append([[np.corrcoef(u[:, q, c], v[:, q, c])[0, 1] if u[:, q, c].std() > 1e-3 and v[:, q, c].std() > 1e-3 else np.nan for c in range(3)] for q in range(4)])
            rm = np.nanmedian(np.array(rs), 0)
            print(f"  {title:17s} corr(across/up/depth): LW={rm[2].round(2)} RW={rm[3].round(2)} LE={rm[0].round(2)} RE={rm[1].round(2)}")


if __name__ == "__main__":
    main()
