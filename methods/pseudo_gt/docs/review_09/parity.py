"""Compare the local pairwise/DP implementation to pure functions in the SOKE checkout.

Only the mathematical functions are loaded to avoid importing the upstream CUDA model.
Both implementations receive identical SMPL-X joint arrays. This tests cost and DP,
not data loaders, decoding, tokenization, checkpoints or official evaluation splits.
"""

import ast
from functools import partial
from math import isinf
from pathlib import Path
import pickle
import numpy as np
from audit_setup import fk
from clips import OUT
from slp.data.sign_smplx import feats133
from slp.evaluation.smplx_fk import UPPER_BODY_IDX, soke_stats
from slp.evaluation.metrics import pairwise_part_cost, dtw_cost
from scipy.spatial.transform import Rotation

checkout = Path(__file__).resolve().parents[4] / "third_party/SOKE/mGPT"
api = {key: getattr(np, key) for key in ("array", "zeros", "full", "argmin", "inf", "ndim")}
api.update(np=np, isinf=isinf)
for path, wanted in [
    ("utils/human_models.py", {"rigid_transform_3D", "rigid_align"}),
    ("metrics/dtw.py", {"dtw", "_traceback", "l2_dist_align"}),
]:
    source = checkout / path
    module = ast.parse(source.read_text())
    module.body = [n for n in module.body if isinstance(n, ast.FunctionDef) and n.name in wanted]
    assert {n.name for n in module.body} == wanted
    exec(compile(module, str(source), "exec"), api)
names = sorted((OUT / "val_slp_clean.txt").read_text().split()[:40])
gen = np.load(OUT / "hac_relflow/v3_hac_amb_s0/val_preds.npz")
mu, sd = soke_stats()
out = []
contrast = []
for nm in names:
    x = feats133(pickle.loads((OUT / "poses/ours_v3/how2sign/val" / f"{nm}.pkl").read_bytes()))
    y = gen[nm].astype("f") * sd + mu

    def xyz(z):
        return [v.numpy().astype(float) for v in fk(z, normalised=False)]

    ref = xyz(x)
    pred = xyz(y)
    small = x.copy()
    for j in [24, 27]:
        small[:, j : j + 3] = (
            Rotation.from_rotvec(x[:, j : j + 3]) * Rotation.from_euler("z", 90, degrees=True)
        ).as_rotvec()
    wr = xyz(small)
    if nm in names[:5]:
        for a, b, ids in zip(pred, ref, [UPPER_BODY_IDX, None, None]):
            a, b = a[:9], b[:11]
            for mode, zero in [("root", 0), ("procrustes", None)]:
                fn = partial(api["l2_dist_align"], wanted=ids, align_idx=zero)
                val, C, *_ = api["dtw"](a, b, fn)
                D = pairwise_part_cost(a, b, ids, align=mode)
                s, _ = dtw_cost(D)
                out.append([abs(val - s), abs(C - D).max()])
    scores = []
    for mode in ["root", "procrustes"]:
        # Direct time correspondence isolates alignment from warping.
        for part in [1, 2]:
            a, b = wr[part], ref[part]
            dist = partial(api["l2_dist_align"], align_idx=0 if mode == "root" else None)
            scores.append(100 * np.mean([dist(u, v) for u, v in zip(a, b)]))
    contrast.append(scores)
print("Comparisons, max |DTW delta| and |cell delta| in m", len(out), np.max(out, 0))
assert np.max(out) < 1e-8
print("40 clips, FK wrist90 sync mean per clip cm, root L/R then PA L/R", np.mean(contrast, 0))
