from pathlib import Path

from audit_setup import fk
import numpy as np
import pickle
from clips import OUT, corpus


from clips import PACK
from scipy.spatial.transform import Rotation
from slp.data.sign_smplx import feats133
from eval_sgnify_official_mesh import tr_v2v, pa_v2v
from collections import Counter
from slp.evaluation.metrics import dtw_cost
from second_signer import score

rng = np.random.default_rng(209)
X = rng.normal(size=(3, 117, 3))
Y = 1.2 * (X @ Rotation.random(random_state=rng).as_matrix()) + 1
assert tr_v2v(X, X + 1).max() < 1e-9
assert pa_v2v(X, Y).max() < 1e-9
assert pa_v2v(X, X * [1, 1, -1]).mean() > 0.1
assert dtw_cost(np.ones((3, 5)))[0] == 5
print("TR translation / PA proper similarity, reflection / DTW sum tests OK")
print("negative control for rank ties")
score(np.ones((276, 276)), "all distances equal")
for mode, lab in [("train", "train"), ("val", "val")]:
    t = Path.home() / f"DexAvatar/data/phase2_how2sign_teacher_v1/{mode}/clips"
    files = list(t.glob("*.npz"))
    print(
        "teacher",
        mode,
        len(files),
        "name match",
        len({f.stem for f in files} & {c["name"] for c in corpus("how2sign", lab)}),
    )
    if files:
        print("teacher fields", np.load(files[0]).files)
for folder in ["img", "meta", "smplx"]:
    root = Path.home() / "DexAvatar/data/signbposer_data/raw/phoenix_sign/train" / folder
    print("phoenix_sign train", folder, Counter(p.suffix for p in root.iterdir()))
for tag in [
    "m3t_repro",
    "signspark_repro",
    "blanc_repro",
    "soke_repro",
    "m3t_repro_blur",
    "blanc_repro_blur",
    "soke_repro_blur",
    "signspark_repro_blur",
]:
    hist = Counter()
    for f in sorted((OUT / "poses" / tag / "sgnify/val").glob("*.pkl")):
        d = pickle.loads(f.read_bytes())
        pred = d["smplx_rhand_pose"] + fk.layer.right_hand_mean.numpy().reshape(1, 45)
        matched = []
        for K in (1, 3):
            p = (
                OUT
                / "observations/sgnify/val"
                / ("hands" + str(K) + ("_blur" if tag.endswith("blur") else ""))
                / (f.stem + ".npz")
            )
            h = np.load(p)["pose"][:, 1].reshape(-1, 45).astype(float)
            if h.shape == pred.shape and abs(h - pred).max() < 1e-5:
                matched.append(K)
        hist[tuple(matched)] += 1
    print(tag, "right hand crop count match", hist)
items = sorted((PACK / "Phoenix_2014T/poses_video_level/dev").glob("*.pkl"))
stats = []
for path in items:
    f = feats133(pickle.loads(path.read_bytes()))
    if len(f) < 15:
        continue
    J = fk(f, normalised=False)[0].numpy()
    accel = np.linalg.norm(np.diff(J[:, [20, 21]] * 100, n=2, axis=0), axis=-1).mean()
    w = f[:, 24:30].reshape(len(f), 2, 3)
    old = np.degrees(np.linalg.norm(np.diff(w, axis=0), axis=-1))
    r = Rotation.from_rotvec(w.reshape(-1, 3))
    geo = np.degrees((r[2:] * r[:-2].inv()).magnitude())
    zeros = (np.linalg.norm(f[:, 30:120].reshape(len(f), 2, 45), axis=-1) < 1e-3).mean()
    stats.append([accel, (old > 45).mean() * 100, (geo > 45).mean() * 100, zeros * 100])
for subset in [stats[:150], stats]:
    print(
        "PHX SOKE dev N, acceleration, jumps naive, jumps geodesic, zero hand %, pooled as clip means",
        len(subset),
        np.mean(subset, 0),
    )
logs = Path(__file__).parent
for a, b in [("sgnify", "1_sgnify_clean"), ("blur", "2_sgnify_blur"), ("h2s", "3_h2s")]:

    def lines(p):
        return [s for s in p.read_text().splitlines() if " | " in s]

    x = lines(logs / f"replay_{a}.log")
    y = lines(OUT / f"logs/v8_tableA_{b}.log")
    print("replay", a, "data lines", len(x), len(y), "identical", x == y)
    assert x and x == y
