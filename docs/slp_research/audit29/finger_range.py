"""How much do the fingers move within a clip? Standard deviation over time of the 90 finger values, against the person. One loss may buy PA-Hands by keeping the hand near one mean shape. (CPU, validation)
usage: finger_range.py <corpus> <name=run dir> [...]     the first run is the control"""
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # processor only, also for the workers

import kit
import numpy as np

c, runs = sys.argv[1], dict(x.split("=", 1) for x in sys.argv[2:])
va = kit.split(c)
names = [x["name"].replace("/", "__") for x in va.inputs]
real = [np.asarray(t)[:, 30:120] for t in va.targets]


def measure(X):
    inside = np.array([np.sqrt((x.std(0) ** 2).sum()) for x in X])
    pace = np.array([np.linalg.norm(np.diff(x, axis=0), axis=1).mean() for x in X])
    return np.stack([inside, pace], 1), np.array([x.mean(0) for x in X])


p, _ = measure(real)
print(f"{c} {len(names)} clips   range within a clip, change per frame, spread between clips")
print(f"  {'person':12s} {p[:, 0].mean():.3f}  {p[:, 1].mean():.4f}  {np.sqrt((_.std(0) ** 2).sum()):.3f}")
base = None
for n, d in runs.items():
    z = np.load(f"{d}/predictions.npz")
    m, mean = measure([np.asarray(z[k])[:, 30:120] for k in names])
    base = m if base is None else base
    e = m[:, 0] / base[:, 0].clip(1e-6)
    print(f"  {n:12s} {m[:, 0].mean():.3f}  {m[:, 1].mean():.4f}  {np.sqrt((mean.std(0) ** 2).sum()):.3f}   of the person {100 * m[:, 0].mean() / p[:, 0].mean():.1f} %  {100 * m[:, 1].mean() / p[:, 1].mean():.1f} %   of the control {100 * m[:, 0].mean() / base[:, 0].mean():.1f} %  (median clip {100 * np.median(e):.1f} %)", flush=True)
