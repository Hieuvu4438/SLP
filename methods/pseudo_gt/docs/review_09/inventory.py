from pathlib import Path
import sys

import audit_setup  # noqa: F401
from audit_v6_full_benchmark import BAD
import numpy as np
import pickle
from clips import OUT, corpus, how2sign_signer


from collections import Counter
import zipfile
import ast
import cv2
from clips import PACK
import importlib.metadata as im

print(
    "Python",
    sys.version.split()[0],
    {k: im.version(k) for k in ["torch", "numpy", "scipy", "numba", "smplx", "lmdb"]},
)
for cname in ["csl", "how2sign", "how2sign_pair"]:
    for split in ["train", "val"]:
        rows = corpus(cname, split)
        print(
            cname,
            split,
            "rows, unique, video, pose",
            len(rows),
            len(set(r["name"] for r in rows)),
            sum(r["video"].is_file() for r in rows),
            sum(r["fit"].is_file() for r in rows),
        )
for s in ["train", "dev"]:
    print(
        "Phoenix labels", s, len(list((PACK / "Phoenix_2014T/poses_video_level" / s).glob("*.pkl")))
    )
for s in ["train", "val"]:
    o = OUT / "observations/how2sign" / s
    print(
        "How2Sign",
        s,
        {
            f: len(list((o / f).glob("*.npz")))
            for f in ("points", "body", "hands1", "gvhmr", "smirk", "two_camera")
        },
    )
    print(
        "two camera signer counts",
        Counter(how2sign_signer(p.stem) for p in (o / "two_camera").glob("*.npz")),
    )
print("mv3d val", len(list((OUT / "mv3d/val").rglob("*.npz"))))
dex = Path.home() / "DexAvatar/data"
print(
    "SGNify-MV",
    [
        (p.name, len(list(p.glob("*.mp4"))))
        for p in (dex / "MV-Sign/datasets/SGNify-MV/videos").iterdir()
    ],
)
with zipfile.ZipFile(dex / "STS-Mocap-v1/bvh.zip") as z:
    print("STS BVH", sum(f.lower().endswith(".bvh") for f in z.namelist()))
m = Path(__file__).resolve().parents[2]


def video(path):
    v = cv2.VideoCapture(str(path))
    assert v.isOpened(), path
    count, fps = int(v.get(cv2.CAP_PROP_FRAME_COUNT)), v.get(cv2.CAP_PROP_FPS)
    v.release()
    return count, round(fps, 3)


for folder in sorted((m / "output").glob("0*")):
    print(folder.name, len(list(folder.glob("*.jpg"))), "sheets")
    for p in sorted(folder.glob("*.mp4")):
        print(p.name, *video(p))
cs = ast.parse((m / "src/benchmarks/render_qualitative_showcase.py").read_text())
gallery = next(
    ast.literal_eval(a.value)
    for a in cs.body
    if isinstance(a, ast.Assign) and getattr(a.targets[0], "id", "") == "H2S_CLIPS"
)
films = pickle.loads((OUT / "observations/how2sign/val/two_camera/films.pkl").read_bytes())
fr = {c["name"]: c for c in corpus("how2sign", "val")}
side = {c["name"]: c for c in corpus("how2sign_side", "val")}
print(
    "slug, signer per corpus, front+side lengths/fps, estimated delay, valid frames, median/max absolute frame error"
)
for slug, n, _ in gallery:
    nf, f = video(fr[n]["video"])
    ns, g = video(side[n]["video"])
    lag = films[fr[n]["signer"]]["delay"][1]
    t = np.load(OUT / "observations/how2sign/val/two_camera" / f"{n}.npz")["frame"]
    rendered = video(next((m / "output/01_how2sign_2cam_0.5x").glob(slug + "*.mp4")))[0]
    err = abs(np.minimum(np.round(t * ns / rendered), ns - 1) - (t + lag))
    print(slug, how2sign_signer(n), nf, f, ns, g, lag, len(t), np.median(err), max(err))
print(
    "CSL gallery source",
    video(next(c["video"] for c in corpus("csl", "val") if c["name"] == "S002439_P0000_T00")),
)

# Side-view sanity checks on the cached two-camera clips.
for split in ("train", "val"):
    base = OUT / "observations"
    ds = []
    for f in sorted((base / "how2sign" / split / "two_camera").glob("*.npz")):
        front = base / "how2sign" / split / "points" / f.name
        sidefile = base / "how2sign_side" / split / "points" / f.name
        if not front.is_file() or not sidefile.is_file():
            continue
        k, q = np.load(front)["points"], np.load(sidefile)["points"]
        n = min(len(k), len(q))
        delta = np.median(
            np.linalg.norm(k[:n, [0, 5, 6, 9, 10]] - q[:n, [0, 5, 6, 9, 10]], axis=-1)
        )
        if delta < 15:
            print(
                "potential duplicate",
                f.stem,
                "median pixel delta",
                delta,
                "equal points",
                np.array_equal(k, q),
            )
        if f.stem == BAD:
            print("excluded", f.stem, "median pixel delta", delta)
        ds.append(delta)
    print(
        split,
        "number compared",
        len(ds),
        "median difference < 15px",
        int(np.sum(np.array(ds) < 15)),
    )
