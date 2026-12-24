"""Which joint rotation loses the hand? Swap true rotations into V23 along the arm (CPU).

Alignment is fixed: the DTW path of the 12 upper-body joints for the unmodified prediction.
All swaps are oracles for error attribution, never a generation method.
"""

import sys

import numpy as np
import pandas as pd
import torch
from common import NAMES, OUT, load, split
from joblib import Parallel, delayed
from probes import KinemaSMPLX, _fast_dtw_path, cost, norm

from methods.chereme_anchor_flow.geometry import extract_chereme_state

# SOKE upper-body order: neck, collars, head, shoulders, elbows, wrists
J = dict(neck=[0], collar=[1, 2], head=[3], shoulder=[4, 5], elbow=[6, 7], wrist=[8, 9], fingers=list(range(10, 40)))
ORDER = ["collar", "shoulder", "elbow", "wrist", "fingers"]
FK = None


def geo(a, b):
    return np.degrees(np.arccos((((a * b).sum((-2, -1)) - 1) / 2).clip(-1, 1)))


def points(r, e):
    j, lh, rh = FK.forward_from_rotmats(torch.as_tensor(r).float(), torch.as_tensor(e).float())
    st = extract_chereme_state(j[None], lh[None], rh[None])
    b = st["body"][0].numpy()
    h = np.stack((st["lhand"][0].numpy(), st["rhand"][0].numpy()), 1)
    return b, h, st["palm_rot"][0].numpy()


def swivel(b, side):
    """Signed angle of the elbow around the shoulder-wrist axis, zero pointing down."""
    s, e, w = b[:, 1 + side], b[:, 3 + side], b[:, 5 + side]
    n = (w - s) / norm(w - s)[:, None].clip(1e-6)
    down = np.array([0.0, -1.0, 0.0])
    u = down - (n @ down)[:, None] * n
    u = u / norm(u)[:, None].clip(1e-6)
    v = np.cross(n, u)
    d = e - s
    return np.degrees(np.arctan2((d * v).sum(-1), (d * u).sum(-1)))


def flex(b, side):
    s, e, w = b[:, 1 + side], b[:, 3 + side], b[:, 5 + side]
    a, c = s - e, w - e
    return np.degrees(np.arccos(((a * c).sum(-1) / (norm(a) * norm(c))).clip(-1, 1)))


def one(ids, seqs, gts, tag):
    global FK
    torch.set_num_threads(1)
    FK = FK or KinemaSMPLX().eval()
    rows = []
    with torch.no_grad():
        for idx, x, y in zip(ids, seqs, gts):
            rp, _, ep, _ = (z[0].numpy() for z in FK.soke_to_rotmats_and_expr(torch.as_tensor(x).float()[None]))
            rg, _, eg, miss = (z[0].numpy() for z in FK.soke_to_rotmats_and_expr(torch.as_tensor(y).float()[None]))
            ok = ~miss
            bp, _, _ = points(rp, ep)
            bg, hg, qg = points(rg, eg)
            i, j = _fast_dtw_path(cost(bp, bg))
            obs = ok[j]
            row = dict(idx=idx, tag=tag)

            def errs(r, e, name):
                b, h, q = points(r, e)
                wr = 100 * norm((b[:, 5:7] - b[:, :1]) - (bg[j, 5:7] - bg[j, :1]))
                tip = 100 * norm((h + (b[:, 5:7] - b[:, :1])[:, :, None] - hg[j] - (bg[j, 5:7] - bg[j, :1])[:, :, None])[:, :, 4::4]).mean(-1)
                row[f"wrist_{name}"] = wr.mean()
                row[f"palm_{name}"] = geo(q, qg[j])[obs].mean() if obs.any() else np.nan
                row[f"tips_{name}"] = tip[obs].mean() if obs.any() else np.nan

            a, t = rp[i], rg[j]
            errs(a, ep[i], "pred")
            for k in ORDER:  # one joint at a time
                r = a.copy()
                r[:, J[k]] = t[:, J[k]]
                errs(r, ep[i], "fix_" + k)
            r = a.copy()
            for k in ORDER:  # cumulative from proximal to distal
                r[:, J[k]] = t[:, J[k]]
                errs(r, ep[i], "upto_" + k)
            for k, ix in J.items():
                row["geo_" + k] = geo(a[:, ix], t[:, ix]).mean()
                # Angular dispersion about the chordal mean, prediction over truth
                def disp(z):
                    u, _, vt = np.linalg.svd(z.mean(0))
                    return np.mean(geo(z, (u @ vt)[None]) ** 2) ** 0.5
                row["amp_" + k] = np.mean([disp(rp[:, m]) for m in ix]) / max(1e-3, np.mean([disp(rg[:, m]) for m in ix]))
            for s, n in enumerate("LR"):
                sp, sg = swivel(bp[i], s), swivel(bg[j], s)
                row["swivel_" + n] = np.abs((sp - sg + 180) % 360 - 180).mean()
                row["flex_" + n] = np.abs(flex(bp[i], s) - flex(bg[j], s)).mean()
                row["flexbias_" + n] = (flex(bp[i], s) - flex(bg[j], s)).mean()
            rows.append(row)
    return rows


def main(c):
    va = split(c)
    out = []
    for tag, src in (("free", load(f"{c}_free")), ("codec", load(f"{c}_codec"))):
        ids = np.linspace(0, len(va.inputs) - 1, 150, dtype=int) if tag == "codec" else np.arange(len(va.inputs))[:: 1 if c != "how2sign" else 2]
        parts = np.array_split(ids, 40)
        res = Parallel(n_jobs=8)(delayed(one)(p, [src[k] for k in p], [va.targets[k] for k in p], tag) for p in parts)
        out += [r for x in res for r in x]
    df = pd.DataFrame(out)
    df.to_csv(OUT / f"{c}_chain.csv", index=False)
    print(c)
    print(df.groupby("tag").mean().drop(columns="idx").T.round(2).to_string())


if __name__ == "__main__":
    for c in sys.argv[1:] or NAMES:
        main(c)
