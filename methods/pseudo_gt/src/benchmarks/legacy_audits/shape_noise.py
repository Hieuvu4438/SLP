"""Is the body shape of the released fits a property of the signer or per-frame noise? (CPU, validation clips)

Reports, per corpus, the spread of betas inside a clip, between clips of one signer and between signers, turned into bone lengths (mm),
plus how often a hand holds the default pose the fitter writes when no hand was found.
usage: shape_noise.py [clips per corpus]
"""

import sys as _sys; from pathlib import Path as _Path; _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if p.name == 'src' and (p / '_paths.py').exists()))); import _paths  # noqa: E402,F401
import csv
import gzip
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[5]
D = ROOT / "data/processed/madis"
MODEL = "/home/haipd/smplx/models/smplx/SMPLX_NEUTRAL.npz"
BONES = {"shoulder width": (16, 17), "upper arm": (16, 18), "forearm": (18, 20), "neck to head": (12, 15), "hand (wrist to index base)": (20, 25)}


def clips(corpus):
    if corpus == "how2sign":
        rows = list(csv.DictReader(open(D / "How2Sign/val/re_aligned/how2sign_realigned_val_preprocessed_fps.csv", newline="")))
        out = [(r["SENTENCE_NAME"], r["VIDEO_NAME"], D / "How2Sign/poses_video_level/val/poses" / f"{r['SENTENCE_NAME']}.pkl") for r in rows]
    elif corpus == "csl":
        rows = pickle.load(gzip.open(D / "CSL-Daily/csl_clean.val", "rb"))
        out = [(r["name"], r["signer"], D / "CSL-Daily/poses_video_level" / f"{r['name']}.pkl") for r in rows]
    else:
        rows = pickle.load(gzip.open(D / "Phoenix_2014T/phoenix14t.dev", "rb"))
        out = [(r["name"], r["signer"], D / "Phoenix_2014T/poses_video_level/dev" / Path(r["name"]).name) for r in rows]
        out = [(a, b, Path(f"{c}.pkl")) for a, b, c in out]
    return [o for o in out if o[2].exists()]


def default_hand(h):
    """frames whose hand pose equals, to 1e-4, the most frequent pose of the clip, when that pose repeats at least 3 times"""
    k, inv, n = np.unique(h.round(4), axis=0, return_inverse=True, return_counts=True)
    j = n.argmax()
    return k[j], (inv.ravel() == j) if n[j] >= 3 else np.zeros(len(h), bool)


def main(limit):
    z = np.load(MODEL, allow_pickle=True)
    J0 = z["J_regressor"] @ z["v_template"]
    JS = np.einsum("jv,vck->jck", z["J_regressor"], z["shapedirs"][:, :, :10])
    rng = np.random.default_rng(0)
    for c in ("phoenix", "csl", "how2sign"):
        rows = clips(c)
        rows = [rows[i] for i in sorted(rng.choice(len(rows), min(limit, len(rows)), False))]
        beta, who, miss, poses = [], [], [], []
        for name, signer, p in rows:
            d = pickle.load(open(p, "rb"))
            beta.append(np.asarray(d["smplx_shape"], np.float64))
            who.append(signer)
            r = [default_hand(np.asarray(d[f"smplx_{s}hand_pose"])) for s in "lr"]
            miss.append([m.mean() for _, m in r])
            poses.append([k for (k, m) in r if m.any()])
        who = np.array(who)
        print(f"\n== {c}: {len(rows)} clips, {len(set(who.tolist()))} signers or source videos")
        print("repeated identical hand pose, share of frames, left / right: %.1f / %.1f %%" % tuple(100 * np.mean(miss, 0)))
        for b, (i, j) in BONES.items():
            L = [1000 * np.linalg.norm((J0[i] - J0[j]) + x @ (JS[i] - JS[j]).T, axis=-1) for x in beta]
            m = np.array([x.mean() for x in L])
            s = np.array([m[who == w].mean() for w in set(who.tolist())])
            print(f"  {b:28s} mean {m.mean():6.1f} mm | sd inside a clip {np.mean([x.std() for x in L]):.2f} | between clips {m.std():.2f} | between signers {s.std():.2f} | largest signer gap {np.ptp(s):.2f}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 10**9)
