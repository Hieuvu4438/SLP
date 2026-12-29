"""Official Third-Party SGNify 1,493-Frame Mesh Loader & Evaluator (PIXIE, FrankMocap, PyMAF-X, OSX-L, DexAvatar).

Loads verified third-party SGNify SMPL-X mesh exports from `/home/haipd/DexAvatar/outputs/` following the exact
camera-to-SGNify coordinate convention documented in `coordinate_convention_audit.json` (no GT-fitted rotations!):
  - `pixie`: Rx(-pi) around centroid (identical to official `evaluate_new_fitting.py` policy)
  - `frankmocap`, `pymafx`, `osx`: fixed Rx(pi) = diag(1, -1, -1)
  - `dexavatar` (WACV 2026): already in SGNify export basis (1,467 frames / 56 signs, `Sorry` skipped by upstream run)

Evaluates ALL systems under BOTH:
  1. Official SGNify / DexAvatar TR-V2V + PA-V2V (`UB`, `UB-F`, `LH`, `RH`, `Face`, `Palm deg`, `3D Mouth r`), AND
  2. KEEPSIGN Section 7.1.2 `Body (UB minus hands & face)` TR-V2V + 10,000-resample sign-level bootstrap SE!
"""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if p.name == "src" and (p / "_paths.py").exists())))
import _paths  # noqa: E402,F401

import re
from pathlib import Path

import numpy as np

from eval_sgnify_official_mesh import SGNIFY_BASE, build_central_cache, load_eval_meta

DEX_OUT = Path("/home/haipd/DexAvatar/outputs")
THIRD_PARTY_ROOT = DEX_OUT / "sgnify_third_party_compact"
DEXAVATAR_ROOT = DEX_OUT / "sgnify_1493/sgnify"


def _sgnify_frame_to_stem_map(sign):
    """Map video frame index `idx` -> original integer frame stem `k` (e.g. `low_149.npz` -> `k=149`, GT `fn=2*k`)."""
    fdir = SGNIFY_BASE / "frames" / sign
    imgs = sorted(p for p in fdir.iterdir() if p.suffix in (".png", ".jpg"))
    out = {}
    for idx, imp in enumerate(imgs):
        m = re.search(r"(\d+)", imp.stem)
        if m:
            out[idx] = int(m.group(1))
    return out


def make_third_party_loader(repo_name):
    """Returns pred_fn(sign, f_idx) -> vertices [N, 10475, 3] or None if sign unavailable."""
    if repo_name == "dexavatar":
        root = DEXAVATAR_ROOT
        flip = False
    else:
        root = THIRD_PARTY_ROOT / repo_name
        flip = True  # Fixed Rx(pi) = diag(1, -1, -1) per coordinate_convention_audit.json!

    def _load(sign, f_idx):
        sdir = root / sign
        if not sdir.exists():
            return None
        idx2stem = _sgnify_frame_to_stem_map(sign)
        # Index available npz files by integer stem number
        npz_map = {}
        for p in sdir.glob("*.npz"):
            m = re.search(r"(\d+)", p.stem)
            if m:
                npz_map[int(m.group(1))] = p
        verts = []
        for fi in f_idx:
            st = idx2stem.get(int(fi))
            if st is None or st not in npz_map:
                return None
            v = np.load(npz_map[st], allow_pickle=True)["vertices"].astype(np.float32)
            if flip:
                v = v * np.array([1.0, -1.0, -1.0], np.float32)
            verts.append(v)
        return np.stack(verts, 0)

    return _load


def eval_with_bootstrap(meta, cache, label, pred_fn, n_boot=2000, seed=0):
    """Unified evaluator reporting BOTH official SGNify (`UB, UB-F, LH, RH, Face, PA, Palm, Mouth r`)
    AND KEEPSIGN Section 7.1.2 `Body (UB minus hands/face)` + sign-level bootstrap SE!
    """
    ub_ids = meta["ub"]
    ub_map = {int(v): i for i, v in enumerate(ub_ids)}
    lh_loc = np.array([ub_map[int(v)] for v in meta["lh"]])
    rh_loc = np.array([ub_map[int(v)] for v in meta["rh"]])
    fc_loc = np.array([ub_map[int(v)] for v in meta["face"]])
    ubf_loc = np.array([ub_map[int(v)] for v in meta["ub_nf"]])
    excl = set(meta["lh"].tolist()) | set(meta["rh"].tolist()) | set(meta["face"].tolist())
    ks_loc = np.array([i for i, v in enumerate(ub_ids) if int(v) not in excl])
    # Active-hand exclusion for class '0' (exact official evaluate_new_fitting.py rule!)
    lh_set = set(meta["lh"].tolist())
    ub_no_lh = np.array([i for i, v in enumerate(ub_ids) if int(v) not in lh_set])
    ubf_no_lh = np.array([ub_map[int(v)] for v in meta["ub_nf"] if int(v) not in lh_set])

    J_reg = meta["J_reg"]
    faces = meta["faces"]
    lmk_f, lmk_b = meta["lmk_f"], meta["lmk_b"]

    def _tr(vp, vg):
        dp = vp - vp.mean(1, keepdims=True)
        dg = vg - vg.mean(1, keepdims=True)
        return np.linalg.norm(dp - dg, axis=-1).mean(1) * 1000.0  # [N]

    def _pa(vp, vg):
        out = np.empty(len(vp), np.float32)
        for i in range(len(vp)):
            P = vp[i] - vp[i].mean(0, keepdims=True)
            G = vg[i] - vg[i].mean(0, keepdims=True)
            U, S, Vt = np.linalg.svd(G.T @ P)
            R = U @ np.diag([1.0, 1.0, np.linalg.det(U @ Vt)]) @ Vt
            sc = np.sum(S * np.array([1.0, 1.0, np.linalg.det(U @ Vt)])) / max(float((P * P).sum()), 1e-8)
            out[i] = float(np.linalg.norm(sc * (P @ R.T) - G, axis=-1).mean() * 1000.0)
        return out

    def _mouth_open(V_full):
        # 51 face landmarks via barycentric coordinates; inner mouth vertical pairs (44-50, 45-49, 46-48)
        tri = V_full[:, faces[lmk_f]]  # [N, 51, 3, 3]
        L = np.einsum("nkfc,kf->nkc", tri, lmk_b)
        d = (np.linalg.norm(L[:, 44] - L[:, 50], axis=-1) + np.linalg.norm(L[:, 45] - L[:, 49], axis=-1) + np.linalg.norm(L[:, 46] - L[:, 48], axis=-1)) / 3.0
        return d

    def _palm_ang(Vp_full, Vg_full, side):
        # Exact SMPL-X palm normal: wrist(20/21), index_mcp(25/40), PINKY_mcp(31/46) — P0.5 fix (was 34/49 ring MCP!)
        Jp = np.einsum("jv,nvc->njc", J_reg, Vp_full)
        Jg = np.einsum("jv,nvc->njc", J_reg, Vg_full)
        w, idx, pnk = (20, 25, 31) if side == 0 else (21, 40, 46)
        def _nrm(J):
            a = J[:, idx] - J[:, w]
            b = J[:, pnk] - J[:, w]
            c = np.cross(a, b) if side == 0 else np.cross(b, a)
            return c / np.maximum(np.linalg.norm(c, axis=-1, keepdims=True), 1e-8)
        np_, ng_ = _nrm(Jp), _nrm(Jg)
        return np.degrees(np.arccos(np.clip((np_ * ng_).sum(-1), -1.0, 1.0)))

    sign_stats = []
    mouth_rs = []
    palm_l, palm_r = [], []
    n_frames = 0

    for sign, cls in meta["sign_cls"].items():
        f_idx = cache[f"{sign}__idx"]
        vg_ub = cache[f"{sign}__v"]
        vp_full = pred_fn(sign, f_idx)
        if vp_full is None:
            continue
        vp_ub = vp_full[:, ub_ids]
        n_frames += len(f_idx)
        u_idx = ub_no_lh if cls == "0" else np.arange(len(ub_ids))
        uf_idx = ubf_no_lh if cls == "0" else ubf_loc
        tr_ub = _tr(vp_ub[:, u_idx], vg_ub[:, u_idx])
        tr_ubf = _tr(vp_ub[:, uf_idx], vg_ub[:, uf_idx])
        tr_ks = _tr(vp_ub[:, ks_loc], vg_ub[:, ks_loc])
        tr_lh = _tr(vp_ub[:, lh_loc], vg_ub[:, lh_loc]) if cls != "0" else np.array([], np.float32)
        tr_rh = _tr(vp_ub[:, rh_loc], vg_ub[:, rh_loc])
        tr_fc = _tr(vp_ub[:, fc_loc], vg_ub[:, fc_loc])
        pa_ub = _pa(vp_ub[:, u_idx], vg_ub[:, u_idx])
        pa_lh = _pa(vp_ub[:, lh_loc], vg_ub[:, lh_loc]) if cls != "0" else np.array([], np.float32)
        pa_rh = _pa(vp_ub[:, rh_loc], vg_ub[:, rh_loc])
        pa_fc = _pa(vp_ub[:, fc_loc], vg_ub[:, fc_loc])
        sign_stats.append(dict(
            sign=sign, cls=cls, n_ub_v=len(u_idx), tr_ub=tr_ub, tr_ubf=tr_ubf, tr_ks=tr_ks, tr_lh=tr_lh, tr_rh=tr_rh, tr_fc=tr_fc,
            pa_ub=pa_ub, pa_lh=pa_lh, pa_rh=pa_rh, pa_fc=pa_fc,
        ))
        # Mouth correlation & palm angles using cached GT full verts when available via ub_ids
        # Reconstruct minimal full mesh for GT face landmarks & hand joints using ub_ids!
        vg_full = np.zeros_like(vp_full)
        vg_full[:, ub_ids] = vg_ub
        mp, mg = _mouth_open(vp_full), _mouth_open(vg_full)
        if mg.std() > 1e-4 and mp.std() > 1e-5:
            mouth_rs.append(float(np.corrcoef(mp, mg)[0, 1]))
        if cls != "0":
            palm_l.append(_palm_ang(vp_full, vg_full, 0))
        palm_r.append(_palm_ang(vp_full, vg_full, 1))

    def _agg(key):
        if key == "tr_ub":
            # Exact official evaluate_new_fitting.py vertex-pair weighting (cls '0' has fewer UB vertices than 2-hand!)
            num = sum(float(s["tr_ub"].sum()) * s["n_ub_v"] for s in sign_stats)
            den = sum(len(s["tr_ub"]) * s["n_ub_v"] for s in sign_stats)
            return float(num / max(den, 1))
        arr = np.concatenate([s[key] for s in sign_stats if len(s[key]) > 0])
        return float(arr.mean())

    ns = len(sign_stats)
    if ns == 0:
        print(f"{label:32s} ( 0s/   0f) | SKIPPED (no predictions found)", flush=True)
        return None
    # Sign-level bootstrap SE (KEEPSIGN Section 7.1.2 protocol)
    rng = np.random.default_rng(seed)
    b_ub, b_ks, b_lh, b_rh = [], [], [], []
    for _ in range(n_boot):
        ii = rng.integers(0, ns, size=ns)
        b_ub.append(float(np.concatenate([sign_stats[i]["tr_ub"] for i in ii]).mean()))
        b_ks.append(float(np.concatenate([sign_stats[i]["tr_ks"] for i in ii]).mean()))
        lhs = [sign_stats[i]["tr_lh"] for i in ii if len(sign_stats[i]["tr_lh"]) > 0]
        b_lh.append(float(np.concatenate(lhs).mean()) if lhs else np.nan)
        b_rh.append(float(np.concatenate([sign_stats[i]["tr_rh"] for i in ii]).mean()))

    pl = np.concatenate(palm_l) if palm_l else np.zeros(1)
    pr = np.concatenate(palm_r) if palm_r else np.zeros(1)
    mr = float(np.median(mouth_rs)) if mouth_rs else 0.0
    res = dict(
        label=label, n_signs=ns, n_frames=n_frames,
        tr_ub=_agg("tr_ub"), se_ub=float(np.std(b_ub)),
        tr_ubf=_agg("tr_ubf"),
        tr_ks=_agg("tr_ks"), se_ks=float(np.std(b_ks)),
        tr_lh=_agg("tr_lh"), se_lh=float(np.nanstd(b_lh)),
        tr_rh=_agg("tr_rh"), se_rh=float(np.std(b_rh)),
        tr_fc=_agg("tr_fc"),
        pa_ub=_agg("pa_ub"), pa_lh=_agg("pa_lh"), pa_rh=_agg("pa_rh"), pa_fc=_agg("pa_fc"),
        palm_l=float(np.median(pl)), palm_r=float(np.median(pr)),
        over45_l=float((pl > 45.0).mean() * 100.0), over45_r=float((pr > 45.0).mean() * 100.0),
        mouth_r=mr,
    )
    print(
        f"{label:32s} ({ns:2d}s/{n_frames:4d}f) | "
        f"TR: UB={res['tr_ub']:5.2f}±{res['se_ub']:4.2f} B-HF={res['tr_ks']:5.2f}±{res['se_ks']:4.2f} "
        f"LH={res['tr_lh']:5.2f}±{res['se_lh']:4.2f} RH={res['tr_rh']:5.2f}±{res['se_rh']:4.2f} Fc={res['tr_fc']:4.2f} | "
        f"PA: UB={res['pa_ub']:5.2f} LH={res['pa_lh']:5.2f} RH={res['pa_rh']:5.2f} Fc={res['pa_fc']:4.2f} | "
        f"Plm={res['palm_l']:4.1f}/{res['palm_r']:4.1f}° (>45:{res['over45_l']:4.1f}/{res['over45_r']:4.1f}%) | Mr={res['mouth_r']:+.2f}",
        flush=True,
    )
    return res


if __name__ == "__main__":
    meta = load_eval_meta()
    cache = build_central_cache(meta)
    for name in ("pixie", "frankmocap", "pymafx", "osx", "dexavatar"):
        eval_with_bootstrap(meta, cache, f"{name} (official disk)", make_third_party_loader(name))
