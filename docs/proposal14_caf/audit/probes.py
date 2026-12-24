"""Exploratory validation probes, separate from the official evaluator and model."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from scipy.spatial.distance import cdist

from methods.chereme_anchor_flow.geometry import KinemaSMPLX, extract_chereme_state
from methods.chereme_anchor_flow.objectives import _fast_dtw_path
from methods.chereme_anchor_flow.render_vis import CORPORA
from slp.data.sign_smplx import load_sign_smplx_split
from slp.evaluation.metrics import dtw_cost, dtw_path, pairwise_part_cost


def norm(x):
    return np.linalg.norm(x, axis=-1)


def angle(x, y):
    return np.degrees(np.arccos(((x * y).sum(-1) / (norm(x) * norm(y)).clip(1e-10)).clip(-1, 1)))


def state(fk, x):
    t = torch.as_tensor(x).float()[None]
    j, left, right = fk.forward_soke(t)
    st = extract_chereme_state(j, left, right)
    body, lh, rh, lc, rc, rot = [
        st[k][0].numpy() for k in ("body", "lhand", "rhand", "lhand_c", "rhand_c", "palm_rot")
    ]
    valid = fk.unnormalize(t)[0, :, 30:120].reshape(-1, 2, 45).abs().amax(-1).numpy() >= 1e-5
    return body, np.stack((lh, rh), 1), np.stack((lc, rc), 1), rot, valid, x[:, 120:]


def cost(x, y):
    return sum(cdist(u, v) for u, v in zip(x.transpose(1, 0, 2), y.transpose(1, 0, 2))) / x.shape[1]


def measure(p, g, check=False):
    b, h, c, r, _, face = p
    a, k, d, q, valid, gtface = g
    cb = cost(b, a)
    i, j = _fast_dtw_path(cb)
    if check:
        assert np.array_equal((i, j), dtw_path(cb))
        np.testing.assert_allclose(
            cost(h[:, 0], k[:, 0]), pairwise_part_cost(h[:, 0], k[:, 0]), atol=1e-6
        )
    body, steps = dtw_cost(cb)
    assert steps == len(i) and np.isclose(cb[i, j].sum(), body)
    hand, handstep = np.mean(
        [
            (v, 100 * v / n)
            for v, n in (dtw_cost(cost(h[:, side], k[:, side])) for side in range(2))
        ],
        axis=0,
    )
    w, u = b[:, 5:7] - b[:, :1], a[:, 5:7] - a[:, :1]
    wp, wg = w[i], u[j]
    ix = np.linspace(0, len(w) - 1, len(u)).round().astype(int)

    def rel(z):
        return z[:, 0] - z[:, 1]

    def rms(x):
        return np.sqrt(np.mean((x - x.mean(0)) ** 2))

    def ratio(x, y):
        return rms(x) / max(1e-6, rms(y))

    obs = valid[j]
    so3 = np.degrees(np.arccos((((r[i] * q[j]).sum((-2, -1)) - 1) / 2).clip(-1, 1)))
    tip = 100 * norm(c[i, :, 4::4] - d[j, :, 4::4]).mean(-1)
    dw = 100 * norm(wp - wg)
    dr = 100 * norm(rel(wp) - rel(wg))

    def near(z):
        return norm(rel(z))

    # Three consecutive frames under threshold, anywhere in the clip
    def closest(z):
        return 100 * np.lib.stride_tricks.sliding_window_view(near(z), 3).max(1).min()

    def mean(x):
        return x.mean() if x.size else np.nan

    keep = obs.all(1)
    hits = ((dw <= 12) & (so3 <= 45) & (tip <= 2.5)).all(1) & (dr <= 15)
    out = dict(
        T=len(a),
        P=len(b),
        body=body,
        hand=hand,
        body_step=100 * body / steps,
        hand_step=handstep,
        steps=steps,
        wrist=dw.mean(),
        rel=dr.mean(),
        rel_phase=100 * norm(rel(w[ix]) - rel(u)).mean(),
        so3=mean(so3[obs]),
        tip=mean(tip[obs]),
        both=keep.sum(),
        hits=(hits & keep).sum(),
        hand_shared=100 * norm(h[i] - k[j]).mean(),
        zero=1 - valid.mean(),
        face_amp=ratio(face, gtface),
        nose=100 * norm(b[i, -1] - a[j, -1]).mean(),
        face_mae=np.abs(face[i] - gtface[j]).mean(),
        near_g=closest(u),
        near_p=closest(w),
        amp=ratio(w, u),
        shape_amp=ratio(c, d),
        speed=norm(np.diff(w, axis=0)).mean() / max(norm(np.diff(u, axis=0)).mean(), 1e-6),
        tip_world=mean(
            100 * norm((h[i, :, 4::4] + wp[:, :, None]) - (k[j, :, 4::4] + wg[:, :, None]))[obs]
        ),
        tail=mean(dw[j >= 0.8 * len(u)]),
        phase_wrist=100 * norm(w[ix] - u).mean(),
    )
    for side, name in enumerate("LR"):
        sh, el, wr = (x + side for x in (1, 3, 5))
        low = u[:, side, 1] < -0.35
        out.update(
            {
                name + "_" + key: val
                for key, val in dict(
                    shoulder=100 * norm(b[i, sh] - a[j, sh]).mean(),
                    elbow=100 * norm(b[i, el] - a[j, el]).mean(),
                    upper=angle(b[i, el] - b[i, sh], a[j, el] - a[j, sh]).mean(),
                    fore=angle(b[i, wr] - b[i, el], a[j, wr] - a[j, el]).mean(),
                    wrist=dw[:, side].mean(),
                    depth=100 * np.abs(wp[:, side, 2] - wg[:, side, 2]).mean(),
                    tip=mean(tip[:, side][obs[:, side]]),
                    amp=ratio(w[:, side], u[:, side]),
                    low=low.sum(),
                    lift=100 * mean((w[ix, side, 1] - u[:, side, 1])[low]),
                    missing=1 - valid[:, side].mean(),
                    up_g=100 * np.percentile(u[:, side, 1], 95),
                    up_p=100 * np.percentile(w[:, side, 1], 95),
                ).items()
            }
        )
    return out


def split(corpus):
    cfg = yaml.safe_load(Path(CORPORA[corpus][0]).read_text())
    return load_sign_smplx_split(cfg, "val")


@torch.no_grad()
def audit(corpus, folder):
    torch.set_num_threads(2)
    fk = KinemaSMPLX().eval()
    sp = split(corpus)
    data = {
        m: np.load(folder / f"{corpus}_{m}.npz")
        for m in ("free", "matched", "swap", "oracle", "codec")
    }
    assert len(data["free"]) == len(sp.inputs)
    rows = []
    for idx, item in enumerate(sp.inputs):
        gt = state(fk, sp.targets[idx])
        poses = {"free": data["free"][str(idx)]}
        if str(idx) in data["matched"]:
            poses.update({m: v[str(idx)] for m, v in data.items() if m != "free"})
            x = poses["matched"]
            # Negative controls in normalized pose coordinates. No proposed output uses these.
            poses["shrink"] = x.mean(0) + 0.7 * (x - x.mean(0))
            poses["cut"] = x[: round(0.8 * len(x))]
            poses["fast"] = x[np.linspace(0, len(x) - 1, round(0.8 * len(x))).round().astype(int)]
            assert len(poses["oracle"]) == len(gt[0]) == len(poses["codec"])
        for mode, x in poses.items():
            rows.append(dict(idx=idx, mode=mode, **measure(state(fk, x), gt, idx == 0)))
        if idx % 200 == 0:
            print(corpus, idx)
    df = pd.DataFrame(rows)
    df.to_csv(folder / f"{corpus}.csv", index=False)
    print(df.groupby("mode")[["P", "T", "wrist", "hand", "body", "so3", "tip", "amp"]].mean())


if __name__ == "__main__":
    audit(sys.argv[2], Path(sys.argv[1]))
