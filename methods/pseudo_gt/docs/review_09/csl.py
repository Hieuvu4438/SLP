from audit_setup import fk
import numpy as np
import pickle
from clips import OUT, corpus


from collections import Counter
import io
from scipy.spatial.transform import Rotation
from second_signer import pairs, pack, table
from benchmark_pose_quality_slr import extract_unified_3d_geom
from fit_face import FastSMPLXFace
from build import place
from place_in_image import body
from signspark import Clips, released, matrix

ss = Clips("csl_dev")
fm = FastSMPLXFace(device="cpu")
P = pairs(500, seed=0, split="val")
available = set(ss.names())
print("raw pairs", len(P))
P = [
    pr
    for pr in P
    if all(
        r["name"] in available
        and (OUT / "poses/signgeofit_v5_csl/csl/val" / (r["name"] + ".pkl")).exists()
        for r in pr
    )
]
rows = [r for pair in P for r in pair]
C = {c["name"]: c for c in corpus("csl", "val")}
print("all pairs / clips / unique", len(P), len(rows), len(set(r["name"] for r in rows)))
print("signers", Counter(r["signer"] for r in rows))
signers = sorted({r["signer"] for r in rows})
covered = shared = 0
for i in range(5):
    fold = signers[2 * i : 2 * i + 2]
    tr = {r["text"] for r in rows if r["signer"] not in fold}
    va = [r["text"] for r in rows if r["signer"] in fold]
    n = sum(t in tr for t in va)
    print(f"fold {fold}: {n}/{len(va)} queries have same text in train")
    covered += len(va)
    shared += n
print("total", shared, covered)
assert len(P) == 276 and len(rows) == covered
print(
    "train-val text overlap (original official split)",
    len({x["text"] for x in corpus("csl", "train")} & {r["text"] for r in rows}),
)
tags = [
    "SOKE",
    "SS",
    "blanc_repro",
    "keepsign_repro",
    "m3t_repro",
    "ours_v4_csl",
    "signgeofit_v5_csl",
]
banks = {tag: [] for tag in tags}
steps = Counter()
window = []
states = []
focals = []
sizes = []


def read(path):
    with open(path, "rb") as f:
        return pickle.load(f)


for r in rows:
    nm = r["name"]
    o = OUT / "observations/csl/val"
    poses = {tag: read(OUT / "poses" / tag / "csl/val" / f"{nm}.pkl") for tag in tags[2:]}
    rel = read(C[nm]["fit"])
    poses["SOKE"] = rel
    ds = released(ss.get(nm))
    for side in ["left", "right"]:
        ds["smplx_" + side[0] + "hand_pose"] -= (
            getattr(fk.layer, side + "_hand_mean").numpy().reshape(1, 45)
        )
    ff = np.load(io.BytesIO(ss.t.get(nm.encode())))["face_features"].astype(float)
    ds["smplx_jaw_pose"][:] = Rotation.from_matrix(matrix(ff[:, :6], True)).as_rotvec()
    ds["smplx_expr"][:] = ff[:, 6:16]
    poses["SS"] = ds
    k = np.load(o / "points" / f"{nm}.npz")
    for nm2 in ["hands1", "smirk", "body"]:
        z = np.load(o / nm2 / f"{nm}.npz")
        steps[nm2, int(z.get("step", 1))] += 1
    v = poses[tags[-1]]
    states.append(v["hand_state"])
    focals.append(v["focal_px"] / max(k["size"]))
    m = len(v["smplx_body_pose"])
    lengths = [len(poses[t]["smplx_body_pose"]) for t in tags]
    sizes.append(lengths)
    assert lengths[0] == m == lengths[-2] and min(lengths[2:5]) >= m
    nf = min(len(k["points"]), *lengths[2:5])
    a, sc = 0, 1.0
    if m < nf:
        J = body(fk, rel)[0]
        y = np.sign(np.median(J[:, 16:18, 1].mean(1) - J[:, 55, 1])) * (
            J[:, [18, 19, 20, 21], 1] - J[:, 16:18, 1].mean(1, keepdims=True)
        )
        sc, a = place(y, k["points"][:nf].astype(float), k["conf"][:nf].astype(float))
    window.append((a, sc))
    for tag in tags:
        d = poses[tag]
        if tag in tags[2:5]:
            d = {
                key: arr[a : a + m]
                for key, arr in d.items()
                if isinstance(arr, np.ndarray) and arr.ndim > 0
            }
        g = extract_unified_3d_geom(fk, fm, d, stride=2)
        assert np.isfinite(g).all()
        banks[tag].append(g)
sizes = np.array(sizes)
print("counts T!=SOKE", tags, (sizes != sizes[:, :1]).sum(0), "steps", steps)
print(
    "offset>0",
    sum(a > 0 for a, _ in window),
    "corr min,median",
    np.percentile(np.array(window)[:, 1], [0, 50]),
)
print(
    "v5 missing L/R",
    (np.vstack(states) == 0).mean(0),
    "focal/maxsize",
    np.percentile(focals, [0, 50, 100]),
)
print(
    "T-only R@1 with first-argmin tie breaking",
    100
    * np.mean(
        np.argmin(abs(sizes[::2, 0, None] - sizes[None, 1::2, 0]), axis=1) == np.arange(len(P))
    ),
)


def measure(seq, sl, step):
    ctr = [x[::step, sl] - x[::step, sl].mean(0) for x in seq]
    a, aa = pack(ctr[::2])
    b, bb = pack(ctr[1::2])
    D = table(a, aa, b, bb, np.ones((len(a), 1), "f"), np.ones((len(b), 1), "f"), a.shape[1], True)
    assert np.isfinite(D).all()

    def rank(M):
        lt = (M < M.diagonal()[:, None]).sum(1)
        ties = (M == M.diagonal()[:, None]).sum(1)
        return np.where(lt == 0, 1 / ties, 0), (lt < 5), (ties > 1).sum()

    return rank(D), rank(D.T)


rng = np.random.default_rng(209)
idx = rng.integers(len(P), size=(10000, len(P)))
for field, sl, stepsizes in [
    ("depth", [2, 5, 8, 11], [2]),
    ("face68", slice(63, 68), [2]),
    ("mouth", slice(66, 69), [2]),
    ("full71", slice(0, 71), [2]),
    ("manual63", slice(0, 63), [2, 1]),
]:
    for step in stepsizes:
        print(field, "raw_stride", step * 2, "A>B R1/R5, B>A R1/R5, tiesAB/BA")
        scores = {}
        for t in tags:
            (a, b, z), (c, d, w) = measure(banks[t], sl, step)
            print(t, *[round(100 * v.mean(), 2) for v in (a, b, c, d)], z, w)
            scores[t] = (a + c) * 50
        for t in ["SOKE", "ours_v4_csl"]:
            diff = scores[tags[-1]] - scores[t]
            print(
                "paired bidirectional v5 -",
                t,
                round(diff.mean(), 2),
                np.round(np.percentile(diff[idx].mean(1), [2.5, 97.5]), 2),
            )
