"""Run the outside 2D detector on validation videos and store the keypoints. (CPU)

usage: watch_videos.py <csl|how2sign> <clips per signer or per source video group> <step>
"""

import sys as _sys; from pathlib import Path as _Path; _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if p.name == 'src' and (p / '_paths.py').exists()))); import _paths  # noqa: E402,F401
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from detect2d import Detector, read  # noqa: E402
from shape_noise import ROOT, clips  # noqa: E402

VIDEO = {"csl": Path("/home/shared_data/sign_language/CSLDaily/videos/videos"), "how2sign": Path("/home/shared_data/sign_language/How2Sign/eval/raw_videos")}
OUT = ROOT / "outputs/pseudo_gt/keypoints"


def choose(corpus, per):
    """the same number of clips for every signer (CSL) or source video (How2Sign), seed 0"""
    rng, by = np.random.default_rng(0), {}
    for c in clips(corpus):
        if (VIDEO[corpus] / f"{c[0]}.mp4").exists():
            by.setdefault(c[1], []).append(c)
    return [v[i] for _, v in sorted(by.items(), key=lambda k: str(k[0])) for i in sorted(rng.choice(len(v), min(per, len(v)), False))]


if __name__ == "__main__":
    corpus, per, step = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    (OUT / corpus).mkdir(parents=True, exist_ok=True)
    d, todo = Detector(10), choose(corpus, per)
    print(len(todo), "clips", flush=True)
    for n, (name, who, _) in enumerate(todo):
        f = OUT / corpus / f"{name}.npz"
        if f.exists():
            continue
        frames = read(VIDEO[corpus] / f"{name}.mp4", step)
        if not frames:
            print("unreadable", name)
            continue
        b = d.box(frames[len(frames) // 2])
        p, c = d.points(frames, b)
        np.savez(f, points=p, conf=c, box=b, step=step, signer=str(who), size=frames[0].shape[:2])
        if n % 20 == 0:
            print(n, name, len(frames), flush=True)
    print("done", flush=True)
