from pathlib import Path

from audit_setup import fk
import numpy as np
import pickle
from clips import OUT


import csv
from collections import defaultdict
from eval_sgnify_official_mesh import (
    load_eval_meta,
    build_central_cache,
    SGNIFY_OBS,
    run_smplx_verts,
)
import signgeofit as sf
import reproduce_baselines as rp

meta = load_eval_meta()
cache = build_central_cache(meta)
masks = np.load(SGNIFY_OBS / "blur_masks.npz")
ub = meta["ub"]
local = {int(v): i for i, v in enumerate(ub)}
reg_ids = [20, 25, 34, 31, 21, 40, 49, 46]
reg = meta["J_reg"][reg_ids][:, ub]
print("joint regressor mass inside UB", reg.sum(1))
L, R = [np.array([local[v] for v in meta[side]]) for side in ["lh", "rh"]]
means = [getattr(fk.layer, side + "_hand_mean").numpy().reshape(45) for side in ["left", "right"]]
originalf, originalik = sf.self_calibrate_focal, rp._solve_ik_wrist


def no_twist(*args, **kwargs):
    kwargs["use_swing_twist"] = False
    return originalik(*args, **kwargs)


def fixed_f(pts, path, h, w):
    return max(h, w)


def tr(a, b):
    diff = a.astype(float) - b.astype(float)
    return np.linalg.norm(diff - diff.mean(1, keepdims=True), axis=2).mean(1) * 1000


def normal(j, o, k):
    v = np.cross(j[:, o + 1] - j[:, o], j[:, o + k] - j[:, o])
    return v / np.linalg.norm(v, axis=1, keepdims=True)


res = defaultdict(lambda: defaultdict(list))
angles = defaultdict(list)
focal = []
diffs = []
data = []
for sign, cls in meta["sign_cls"].items():
    i = cache[f"{sign}__idx"]
    g = cache[f"{sign}__v"]
    gj = np.einsum("jv,nvc->njc", reg, g, optimize=True)
    U = np.setdiff1d(np.arange(len(ub)), L) if cls == "0" else np.arange(len(ub))
    for tag in [
        "signgeofit_v5_world",
        "no_ray",
        "f_max",
        "no_twist",
        "K1",
        "signspark_repro",
        "blanc_repro",
        "keepsign_repro",
        "ours_v4_actor",
        "signgeofit_v5_blur",
        "keepsign_repro_blur",
        "signspark_repro_blur",
        "K1_blur",
    ]:
        if tag in ["no_ray", "f_max", "no_twist", "K1", "K1_blur", "signgeofit_v5_world"]:
            # Face estimation is independent of the wrist stages in world mode.
            saved = pickle.loads(
                (OUT / "poses/signgeofit_v5_world/sgnify/val" / f"{sign}.pkl").read_bytes()
            )
            sf.fit_face_hybrid = lambda *a, **k: dict(
                jaw_pose=saved["smplx_jaw_pose"],
                expr=saved["smplx_expr"],
                doubt_face=saved["doubt_face"],
                face_occ=saved["face_occ"],
            )
            sf.self_calibrate_focal = fixed_f if tag == "f_max" else originalf
            rp._solve_ik_wrist = no_twist if tag == "no_twist" else originalik
            hands = "hands1_blur" if tag == "K1_blur" else ("hands1" if tag == "K1" else "hands3")
            d = sf.build_clip_v5(
                None,
                fk,
                None,
                dict(name=sign),
                SGNIFY_OBS,
                "kinv2_no_phys_w",
                hands,
                *means,
                30.0,
                use_rray=tag != "no_ray",
                mode="world",
            )[0]
            if tag == "signgeofit_v5_world":
                diffs.append(
                    max(
                        np.max(abs(d[k] - saved[k]))
                        for k in ("smplx_body_pose", "smplx_lhand_pose", "smplx_rhand_pose")
                    )
                )
                focal.append(
                    d["focal_px"] / max(np.load(SGNIFY_OBS / "points" / f"{sign}.npz")["size"])
                )
        else:
            d = pickle.loads((OUT / "poses" / tag / "sgnify/val" / f"{sign}.pkl").read_bytes())
        assert i.max() < len(d["smplx_body_pose"])
        p = run_smplx_verts(
            fk,
            *[
                np.asarray(d["smplx_" + k][i], np.float32)
                for k in (
                    "root_pose",
                    "body_pose",
                    "lhand_pose",
                    "rhand_pose",
                    "jaw_pose",
                    "expr",
                    "shape",
                )
            ],
        )[:, ub]
        pj = np.einsum("jv,nvc->njc", reg, p, optimize=True)
        vals = {"ub": tr(p[:, U], g[:, U])}
        for hand, ids, off, idx in [("L", L, 0, 0), ("R", R, 4, 1)]:
            valid = hand == "R" or cls != "0"
            err = tr(p[:, ids], g[:, ids])
            vals[hand] = err if valid else np.array([])
            vals[hand + "mask"] = vals[hand][masks[sign][i, idx]] if valid else np.array([])
            for k in (2, 3):
                if valid:
                    dot = (normal(pj, off, k) * normal(gj, off, k)).sum(1)
                    angles[tag, hand, k].extend(np.degrees(np.arccos(dot.clip(-1, 1))))
        for key, x in vals.items():
            res[tag][key].append([x.sum(), len(x)])
        res[tag]["vertexUB"].append([vals["ub"].sum() * len(U), len(U) * len(i)])
        data.append(
            [
                sign,
                cls,
                tag,
                len(i),
                *[round(x.mean(), 5) if len(x) else None for x in vals.values()],
            ]
        )
with open(Path(__file__).with_name("sgnify_by_sign.csv"), "w") as out:
    w = csv.writer(out)
    w.writerow(["sign", "class", "tag", "N", "UB", "L", "L_mask", "R", "R_mask"])
    w.writerows(data)
print(
    "maximum world pose rebuild error",
    max(diffs),
    "focal/maxsize",
    np.percentile(focal, [0, 50, 100]),
)
ns = len(meta["sign_cls"])
counts = np.random.default_rng(209).multinomial(ns, np.ones(ns) / ns, 10000)


def avg(t, k, boot=False):
    a = np.array(res[t][k])
    s, n = (counts @ a).T if boot else a.sum(0)
    return s / n


keys = ["ub", "vertexUB", "L", "R", "Lmask", "Rmask"]
print("N", [(k, np.sum(res["no_ray"][k], 0)[1]) for k in keys])
print(keys, "palm ring L/R then pinky L/R")
for t in res:
    print(
        t,
        np.round(
            [avg(t, k) for k in keys] + [np.median(angles[t, h, j]) for j in (2, 3) for h in "LR"],
            4,
        ),
    )
for a in ["signgeofit_v5_world", "signgeofit_v5_blur", "K1_blur"]:
    for b in res:
        if ("blur" in b) != ("blur" in a) or a == b:
            continue
        print(
            a,
            "-",
            b,
            "paired 95% CI in order UB/L/R" + ("/Lmask/Rmask" if "blur" in b else ""),
            [
                np.round(np.percentile(avg(a, k, True) - avg(b, k, True), [2.5, 97.5]), 3).tolist()
                for k in ["ub", "L", "R"] + (["Lmask", "Rmask"] if "blur" in b else [])
            ],
        )
