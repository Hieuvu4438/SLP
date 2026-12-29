from audit_setup import fk
import numpy as np
import pickle
from clips import OUT, corpus, how2sign_signer


from collections import Counter, defaultdict
from slp.evaluation.smplx_fk import soke_stats, UPPER_BODY_IDX
from slp.evaluation.metrics import dtw_cost, pairwise_part_cost
from slp.data.sign_smplx import feats133
from scipy.spatial.transform import Rotation as R
from audit_soke_metrics import dtw_pa_jpe_soke

# Compare first 40 as in audit_soke_metrics.py with cached outputs. No resampling.
names = sorted((OUT / "val_slp_clean.txt").read_text().split()[:40])
for txt in ["train_nlf_clips", "val_slp_clean"]:
    print(txt, Counter(how2sign_signer(n) for n in (OUT / (txt + ".txt")).read_text().split()))
print("audit subset", Counter(how2sign_signer(n) for n in names))
mu, sd = soke_stats()
runs = ["nsa_flat_s0", "v3_flat_s0", "v3_hac_amb_s0"]
gen = {r: np.load(OUT / "hac_relflow" / r / "val_preds.npz") for r in runs}
paths = {c["name"]: c["fit"] for c in corpus("how2sign", "val")}


def xyz(x):
    return [t.numpy() for t in fk(x, normalised=False)]


def dist(a, b, part=0):
    # SOKE t2m.py, align joint 0 before selecting body joints, or wrist for hands.
    c = pairwise_part_cost(a[part], b[part], UPPER_BODY_IDX if part == 0 else None, align="root")
    s, n = dtw_cost(c)
    return [s, 100 * s / n]


result = defaultdict(list)
for nm in names:
    ref = feats133(pickle.loads((OUT / "poses/ours_v3/how2sign/val" / f"{nm}.pkl").read_bytes()))
    nsa = feats133(pickle.loads(paths[nm].read_bytes()))
    gt = {"ours_v3": xyz(ref), "NSA": xyz(nsa)}
    pred = {k: xyz(g[nm].astype("f") * sd + mu) for k, g in gen.items()}
    for target, g in gt.items():
        t = ref if target == "ours_v3" else nsa
        still = xyz(np.repeat(t.mean(0, keepdims=True), len(t), axis=0))
        for name, p in dict(pred, still=still).items():
            val = dist(p, g) + list(np.mean([dist(p, g, 1), dist(p, g, 2)], 0))
            if target == "ours_v3":
                old = [9, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22]
                val.append(dtw_pa_jpe_soke(p[0][::3, old], g[0][::3, old], False))
            result[target, name].append(val)
    # Rotate both local wrists 90 degrees then regenerate all joints.
    x = ref.copy()
    for j in [24, 27]:
        x[:, j : j + 3] = (
            R.from_rotvec(x[:, j : j + 3]) * R.from_euler("z", 90, degrees=True)
        ).as_rotvec()
    generated = xyz(x)
    result["ours_v3", "wrist90"].append(
        dist(generated, gt["ours_v3"])
        + list(np.mean([dist(generated, gt["ours_v3"], i) for i in (1, 2)], 0))
    )
print(
    "target, model: sum/body, cm per step/body, sum/hand average, cm per step/hand average, [legacy root sum stride=3]"
)
for key, arr in result.items():
    print(*key, np.round(np.mean(arr, 0), 4))
