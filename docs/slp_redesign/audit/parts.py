"""One body-part diagnosis for every system with stored validation output. (CPU)

usage: parts.py <corpus> [system ...]      a system is a name below, a pilot output, or run:<experiment> of scripts/run.py
Frames are paired by the SOKE body DTW path. "amp" = movement around the clip mean, median over clips, GT = 1.
"spread" = deviation from the system's grand mean over all clips, GT = 1 (low = regression to the mean).
"""

import collections
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
from joblib import Parallel, delayed
from kit import ROOT, joints, split
from kit import load as load_new

RUNS = Path("outputs/runs")
EXT = {
    "SignNMFlow": dict(phoenix="signmflow_v2_main_phoenix_smplx/signmflow/seed0_20261116-185137-965824", csl="signmflow_v2_main_csl_smplx/signmflow/seed0_20261116-185337-969580", how2sign="signmflow_v2_main_how2sign_smplx_soke/signmflow/seed0_20261118-125753-011324"),
    "MoRAE-v2": dict(phoenix="morae_v2ctrl_phoenix_only/morae_slp/seed0_20261126-051306-101792", csl="morae_v2ctrl_csl_60k_cont/morae_slp/seed0_20261126-165759-601412"),
}
PART = dict(neck_head=[0, 3], collar=[1, 2], shoulder_R=[5], elbow_R=[7], wrist_R=[9], fingers_R=list(range(25, 40)), shoulder_L=[4], elbow_L=[6], wrist_L=[8], fingers_L=list(range(10, 25)))
ZONES = np.array([-0.35, -0.22, -0.08, 0.05, 0.20])  # wrist height above the neck joint: rest | belly | chest | shoulder | face | above


def outputs(c, name, sp):
    """{clip index: motion}"""
    key = {x["name"]: i for i, x in enumerate(sp.inputs)}
    base = {Path(x["name"]).name: i for i, x in enumerate(sp.inputs)}
    if name == "GT":
        return {i: sp.targets[i] for i in range(len(sp.inputs))}
    if name == "other signer":  # same sentence, another validation clip
        by = collections.defaultdict(list)
        for i, x in enumerate(sp.inputs):
            by[x["text"]].append(i)
        return {i: sp.targets[v[(k + 1) % len(v)]] for v in by.values() if len(v) > 1 for k, i in enumerate(v)}
    if name == "mean pose":
        t = torch.load(ROOT / "cache" / f"{c}_train.pt", weights_only=False)["X"].mean(0).numpy() if (ROOT / "cache" / f"{c}_train.pt").exists() else np.zeros(133, np.float32)
        return {i: np.repeat(t[None], len(sp.targets[i]), 0) for i in range(len(sp.inputs))}
    if name == "MaDiS":
        return {base[f.stem]: pickle.load(open(f, "rb"))["feats_rst"] for f in Path(f"third_party/MaDiS/results/madis/madis_{c}_dev/val_rank_0").glob("*.pkl") if f.stem in base}
    if name in EXT:
        z = np.load(RUNS / EXT[name][c] / "predictions.npz")
        return {key[k.replace("__", "/")]: z[k] for k in z.files}
    if name.startswith("run:"):  # newest finished official run of an experiment: run:<experiment>
        f = max(RUNS.glob(f"{name[4:]}/plan_render_refine/seed*/predictions.npz"), key=lambda q: q.stat().st_mtime)
        z = np.load(f)
        return {key[k.replace("__", "/")]: z[k] for k in z.files}
    if name.startswith("caf:"):  # runs of docs/caf_sign_improve
        z = np.load(f"outputs/caf_improve/pred/{c}_{name[4:]}.npz")
        return {int(k): z[k] for k in z.files}
    if name == "JEPA-RAE":
        z = np.load("outputs/multimask_jepa_rae_phoenix_full_seed17/soke_cli_dev_full_c4_best/predictions_25fps.npz")
        return {base[Path(k.replace("__", "/")).name]: z[k] for k in z.files}
    if name == "BiDiFlow":
        z = np.load(f"outputs/motion_alignment/bind/{c}/base_600_0/val_predictions.npz")
        return {base[Path(k.replace("__", "/")).name]: z[k] for k in z.files}
    if name in ("V23", "SES", "base-hot"):
        from common import load

        return load(f"{c}_" + {"V23": "free", "SES": "cldahot", "base-hot": "b1hot"}[name])
    return dict(enumerate(load_new(f"{c}_{name}")))


FK = None


@torch.no_grad()
def state(x):
    from methods.chereme_anchor_flow.geometry import KinemaSMPLX, canonical_hand_coords, palm_orthonormal_frame

    global FK
    torch.set_num_threads(1)
    FK = FK or KinemaSMPLX().eval()
    t = torch.as_tensor(np.asarray(x, np.float32))
    b, h = joints(FK, t)
    rot, _, _, zero = FK.soke_to_rotmats_and_expr(t)
    p = palm_orthonormal_frame(h)
    c = canonical_hand_coords(h, p)
    tip = c[:, :, [3, 4, 6, 8, 10, 12, 14, 16, 18, 20]].flatten(2)
    return dict(body=b.numpy(), wrist=(b[:, 5:7] - b[:, :1]).numpy(), elbow=(b[:, 3:5] - b[:, :1]).numpy(), palm=p.numpy(), tip=tip.numpy(), rot=rot.flatten(2).numpy(), ok=~zero.numpy())


def clip(gt, xs, book):
    from slp.evaluation.metrics import _pairwise_jpe, dtw_path

    g = state(gt)
    n = np.diff(g["wrist"], axis=0)
    out = {}

    def code(s, side):
        d = ((s["tip"][:, side, None] - book[None]) ** 2).sum(-1)
        return d.argmin(1)

    gc = [code(g, s) for s in (0, 1)]
    gz = [np.digitize(g["wrist"][:, s, 1], ZONES) for s in (0, 1)]

    def held(w):
        d = np.linalg.norm(w[:, 0] - w[:, 1], axis=-1)
        return min(max(d[i : i + 3]) for i in range(max(1, len(d) - 2)))

    def rms(z):
        return np.sqrt(((z - z.mean(0)) ** 2).reshape(len(z), -1).sum(-1).mean())

    gu = g["wrist"][:, :, 1] > -0.35
    for name, x in xs.items():
        p = state(x)
        i, j = dtw_path(_pairwise_jpe(p["body"], g["body"]))
        r = dict(n=1)
        for s, k in ((1, "R"), (0, "L")):
            up = gu[j, s]
            ok = up & g["ok"][j, s]
            r[f"wrist_cm_{k}"] = (100 * np.linalg.norm(p["wrist"][i, s] - g["wrist"][j, s], axis=-1)[up].sum(), up.sum())
            r[f"elbow_cm_{k}"] = (100 * np.linalg.norm(p["elbow"][i, s] - g["elbow"][j, s], axis=-1)[up].sum(), up.sum())
            a = np.degrees(np.arccos((((p["palm"][i, s] * g["palm"][j, s]).sum((-2, -1)) - 1) / 2).clip(-1, 1)))
            r[f"palm_deg_{k}"] = (a[ok].sum(), ok.sum())
            q = 100 * np.linalg.norm((p["tip"][i, s] - g["tip"][j, s]).reshape(len(i), -1, 3), axis=-1).mean(-1)
            r[f"finger_cm_{k}"] = (q[ok].sum(), ok.sum())
            pc = code(p, s)
            r[f"shape_acc_{k}"] = (100 * (pc[i] == gc[s][j])[ok].sum(), ok.sum())
            z = np.digitize(p["wrist"][:, s, 1], ZONES)
            r[f"zone_acc_{k}"] = (100 * (z[i] == gz[s][j])[up].sum(), up.sum())
            v = np.linalg.norm(np.diff(p["wrist"][:, s], axis=0), axis=-1).mean() / max(np.linalg.norm(n[:, s], axis=-1).mean(), 1e-5)
            f = np.linalg.norm(np.diff(p["tip"][:, s], axis=0), axis=-1).mean() / max(np.linalg.norm(np.diff(g["tip"][:, s], axis=0), axis=-1).mean(), 1e-5)
            r[f"speed_wrist_{k}"], r[f"speed_finger_{k}"] = v, f
            out.setdefault(("hist", name, k), np.bincount(pc[p["wrist"][:, s, 1] > -0.35], minlength=len(book)))
        for k, ix in PART.items():
            r[f"amp_{k}"] = rms(p["rot"][:, ix]) / max(rms(g["rot"][:, ix]), 1e-4)
            z = p["rot"][:, ix].reshape(len(p["rot"]), -1)
            r[f"sum_{k}"] = (z.sum(0), (z**2).sum(), len(z))
            d = (p["rot"][i][:, ix].reshape(len(i), len(ix), 3, 3) * g["rot"][j][:, ix].reshape(len(i), len(ix), 3, 3)).sum((-2, -1))
            r[f"rot_deg_{k}"] = (np.degrees(np.arccos(((d - 1) / 2).clip(-1, 1))).mean(-1).sum(), len(i))
        pu = p["wrist"][:, :, 1] > -0.35
        r["hands_used_acc"] = (100 * (pu[i] == gu[j]).all(1).sum(), len(i))
        both = gu[j].all(1)
        rel = (p["wrist"][i, 0] - p["wrist"][i, 1]) - (g["wrist"][j, 0] - g["wrist"][j, 1])
        r["two_hand_rel_cm"] = (100 * np.linalg.norm(rel, axis=-1)[both].sum(), both.sum())
        r["meet_gt"], r["meet_hit"], r["meet_out"] = float(held(g["wrist"]) < 0.15), float(held(g["wrist"]) < 0.15 and held(p["wrist"]) < 0.15), float(held(p["wrist"]) < 0.15)

        def sync(w):
            v = np.linalg.norm(np.diff(w, axis=0), axis=-1)
            return np.corrcoef(v.T)[0, 1] if len(v) > 8 and v.std(0).min() > 1e-5 else np.nan

        r["sync"] = (sync(p["wrist"]), sync(g["wrist"]))
        out[name] = r
    return out


def main(c, names):
    sp = split(c)
    outs = {}
    for n in names:
        try:
            outs[n] = outputs(c, n, sp)
        except (FileNotFoundError, KeyError) as e:
            print("skip", n, repr(e)[:90])
    f = ROOT / "cache" / f"book_{c}.npy"
    if not f.exists():  # 32 handshape classes from ground-truth train frames
        from sklearn.cluster import KMeans

        tr = split(c, "train")
        ids = np.random.default_rng(0).choice(len(tr.inputs), 600, False)
        s = Parallel(n_jobs=12)(delayed(state)(tr.targets[int(i)]) for i in ids)
        z = np.concatenate([q["tip"][(q["wrist"][:, k, 1] > -0.35) & q["ok"][:, k], k] for q in s for k in (0, 1)])
        np.save(f, KMeans(32, n_init=4, random_state=0).fit(z[:: max(1, len(z) // 60000)]).cluster_centers_)
    book = np.load(f)
    ids = range(len(sp.inputs))
    if c == "how2sign":
        ids = np.sort(np.random.default_rng(0).choice(len(sp.inputs), 600, False)).tolist()
    R = Parallel(n_jobs=12, batch_size=4)(delayed(clip)(sp.targets[i], {n: np.asarray(o[i], np.float32) for n, o in outs.items() if i in o}, book) for i in ids)
    table = {}
    for n in outs:
        rows = [r[n] for r in R if n in r]
        t = dict(clips=len(rows))
        for k, v in rows[0].items():
            if k.startswith("sum_"):
                m, s, q = (sum(r[k][z] for r in rows) for z in range(3))
                t["spread_" + k[4:]] = float(np.sqrt(max(0, s / q - ((m / q) ** 2).sum())))
            elif k == "sync":
                a = np.array([r[k] for r in rows])
                a = a[np.isfinite(a).all(1)]
                t["sync_corr_with_gt"] = float(np.corrcoef(a.T)[0, 1]) if len(a) > 10 else float("nan")
                t["sync_mean"] = float(a[:, 0].mean()) if len(a) else float("nan")
            elif isinstance(v, tuple):
                t[k] = float(sum(r[k][0] for r in rows) / max(1, sum(r[k][1] for r in rows)))
            elif k.startswith(("amp_", "speed_")):
                t[k] = float(np.median([r[k] for r in rows]))
            elif k.startswith("meet"):
                t[k] = float(sum(r[k] for r in rows))
        for k in "RL":
            h = sum(r["hist", n, k] for r in R if n in r).astype(float)
            h = h[h > 0] / h.sum()
            t[f"shapes_used_{k}"] = float(np.exp(-(h * np.log(h)).sum()))
        t["meet_recall"] = 100 * t.pop("meet_hit") / max(1, t["meet_gt"])
        table[n] = t
    for n, t in table.items():
        for k in [k for k in t if k.startswith("spread_")]:
            t[k] /= table["GT"][k] if n != "GT" else 1
    for k in [k for k in table["GT"] if k.startswith("spread_")]:
        table["GT"][k] = 1.0
    g = ROOT / f"parts_{c}.json"
    old = json.loads(g.read_text()) if g.exists() else {}
    g.write_text(json.dumps({**old, **table}, indent=1))
    keys = [k for k in table["GT"]]
    print(c)
    print(f"{'':22s}" + "".join(f"{n[:12]:>13s}" for n in table))
    for k in keys:
        print(f"{k:22s}" + "".join(f"{t.get(k, float('nan')):13.2f}" for t in table.values()))


if __name__ == "__main__":
    a = sys.argv[2:] or ["mean pose", "other signer", "MaDiS", "SignNMFlow", "MoRAE-v2", "JEPA-RAE", "BiDiFlow", "V23", "base-hot", "SES"]
    main(sys.argv[1], ["GT"] + a)
