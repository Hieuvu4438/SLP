from audit_setup import fk
import numpy as np
import pickle
from clips import OUT


from scipy.spatial.transform import Rotation
from eval_sgnify_official_mesh import (
    load_eval_meta,
    build_central_cache,
    SGNIFY_OBS,
    run_smplx_verts,
    tr_v2v,
)
from third_party_sgnify import make_third_party_loader
from audit_v7_master_benchmark import _pred_pkl_dir


def world(sign, i):
    # v4 assembly from audit_v7_dataset_signals.audit_5_sgnify_residual_breakdown
    zb = np.load(SGNIFY_OBS / "body" / f"{sign}.npz")
    d = pickle.loads((OUT / "poses/ours_v4_actor/sgnify/val" / f"{sign}.pkl").read_bytes())
    x = zb["pose"][i].astype(float)
    f = np.diag([1.0, -1.0, -1.0])
    r = Rotation.from_matrix(f @ Rotation.from_rotvec(x[:, :3]).as_matrix()).as_rotvec()
    p = x[:, 3:66].reshape(-1, 21, 3).copy()

    def chain(root, bp):
        v = np.concatenate((root[:, None], bp.reshape(-1, 21, 3)), 1)
        R = Rotation.from_rotvec(v.reshape(-1, 3)).as_matrix().reshape(-1, 22, 3, 3)
        g = {0: R[:, 0]}
        for j, up in [
            (3, 0),
            (6, 3),
            (9, 6),
            (13, 9),
            (14, 9),
            (16, 13),
            (17, 14),
            (18, 16),
            (19, 17),
            (20, 18),
            (21, 19),
        ]:
            g[j] = g[up] @ R[:, j]
        return g

    g = chain(r, p)
    h = chain(d["smplx_root_pose"][i], d["smplx_body_pose"][i])
    for j in [20, 21]:
        p[:, j - 1] = Rotation.from_matrix(g[j - 2].transpose(0, 2, 1) @ h[j]).as_rotvec()
    beta = np.repeat(np.median(zb["betas"].astype("f"), 0, keepdims=True), len(i), 0)
    return run_smplx_verts(
        fk,
        r,
        p.reshape(-1, 63),
        *[d["smplx_" + k][i] for k in ("lhand_pose", "rhand_pose", "jaw_pose", "expr")],
        beta,
    )


meta = load_eval_meta()
cache = build_central_cache(meta)
pred = {
    k: make_third_party_loader(k) for k in ("dexavatar", "pixie", "pymafx", "osx", "frankmocap")
}
pred.update(
    {k: _pred_pkl_dir(fk, k) for k in ("smplerx", "signgeofit_v5_world", "signspark_repro")}
)
pred["v4_world"] = world
data = {k: {} for k in pred}
for nm, cls in meta["sign_cls"].items():
    fi = cache[nm + "__idx"]
    gt = cache[nm + "__v"]
    idx = meta["ub"]
    subsets = [
        ~np.isin(idx, meta["lh"]) if cls == "0" else np.ones(len(idx), bool),
        np.isin(idx, meta["lh"]) & (cls != "0"),
        np.isin(idx, meta["rh"]),
        np.isin(idx, meta["face"]),
        ~np.isin(idx, np.r_[meta["lh"], meta["rh"], meta["face"]]),
    ]
    for k, fn in pred.items():
        v = fn(nm, fi)
        if v is None:
            print("missing", k, nm)
            continue
        v = v[:, idx]
        assert v.shape == gt.shape and np.isfinite(v).all()
        data[k][nm] = [
            tr_v2v(v[:, s], gt[:, s]).mean(1) * 1000 if s.any() else np.array([]) for s in subsets
        ]
common = sorted(set.intersection(*map(set, data.values())))
for k, rows in data.items():
    for signs in (list(rows), common):
        print(
            k,
            len(signs),
            "UB L R Face B-HF (frame-weighted)",
            np.round([np.concatenate([rows[nm][j] for nm in signs]).mean() for j in range(5)], 3),
        )
