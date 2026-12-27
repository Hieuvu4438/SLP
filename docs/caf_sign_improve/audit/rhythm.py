"""Do the hands of a system swing at a fixed beat that people do not have? (CPU, validation)

Power of the movement by period, mean over the clips, every clip and part first divided by its own total. A person's signing falls
smoothly from slow to fast; a peak at one period, the same in all clips, is made by the network. Also: how much of the movement is
told by the place of the frame on the grid of the network (frame number modulo 16) alone, 0 for people. Drawn: two clips per system.
usage: rhythm.py <corpus> <clips> <picture.png> <system>[::label] ...
"""

import sys

import numpy as np
from common import split
from parts import outputs, state

N, BANDS = 128, (64, 32, 21.3, 16, 12.8, 10.7, 9.1, 8, 6.4, 5.3, 4)


def power(x):
    """share of the movement at every period, right hand: wrist, palm and fingers"""
    s = state(x)
    out = []
    for p in (s["wrist"][:, 1], s["palm"][:, 1].reshape(len(x), -1), s["tip"][:, 1]):
        p = p - p.mean(0)
        w = np.hanning(len(p))[:, None]
        f = np.abs(np.fft.rfft(p * w, n=N, axis=0)) ** 2 if len(p) <= N else np.mean([np.abs(np.fft.rfft((p[i : i + N] - p[i : i + N].mean(0)) * np.hanning(N)[:, None], axis=0)) ** 2 for i in range(0, len(p) - N + 1, N // 2)], 0)
        q = f.sum(1)
        out.append(q / q[1:].sum())
    return np.array(out)


def locked(clips, k=16):
    """share (%) of the movement around the clip mean that the mean pose at each of k places of the grid explains: wrist, palm, fingers"""
    out = []
    for f in (lambda s: s["wrist"][:, 1], lambda s: s["palm"][:, 1].reshape(len(s["palm"]), -1), lambda s: s["tip"][:, 1]):
        x = [f(s)[8:-8] for s in clips]  # not the raising and lowering of the arms
        at = np.concatenate([np.arange(8, 8 + len(p)) % k for p in x])
        x = np.concatenate([p - p.mean(0) for p in x])
        means = np.array([x[at == j].mean(0) for j in range(k)])
        out.append(100 * np.square(means[at]).sum() / np.square(x).sum())
    return out


if __name__ == "__main__":
    c, many, picture, *names = sys.argv[1:]
    names = dict((n.split("::") + [n])[:2] for n in names)
    sp = split(c)
    outs = {label: outputs(c, n, sp) for n, label in names.items()}
    there = lambda o, i: i in o if isinstance(o, dict) else i < len(o)  # noqa: E731
    ids = [i for i in range(len(sp.inputs)) if len(sp.targets[i]) >= 64 and all(there(o, i) and len(o[i]) >= 48 for o in outs.values())]
    ids = sorted(np.random.default_rng(0).choice(ids, min(int(many), len(ids)), replace=False).tolist())
    outs = {"real": {i: sp.targets[i] for i in ids}, **outs}
    P = {n: np.mean([power(np.asarray(o[i])) for i in ids], 0) for n, o in outs.items()}
    k = [round(N / b) for b in BANDS]
    print(f"{c}, {len(ids)} clips: share of the movement (%) at a period of so many frames, right hand")
    for j, part in enumerate(("wrist", "palm", "fingers")):
        print(f"  {part:20s}" + " ".join(f"{b:>6g}" for b in BANDS))
        for n, p in P.items():
            print(f"    {n:18s}" + " ".join(f"{100 * p[j, q]:6.2f}" for q in k), flush=True)
    print("  told by frame number modulo 16 alone (%): wrist, palm, fingers")
    for n, o in outs.items():
        print(f"    {n:18s}" + " ".join(f"{v:6.2f}" for v in locked([state(np.asarray(o[i])) for i in ids])), flush=True)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    show = [ids[len(ids) // 4], ids[len(ids) // 2]]
    fig, ax = plt.subplots(len(outs), 2, figsize=(11, 1.55 * len(outs)), sharey="col", squeeze=False)
    for r, (n, o) in enumerate(outs.items()):
        for q, i in enumerate(show):
            s = state(np.asarray(o[i]))
            y = 100 * (s["tip"][:, 1].reshape(len(s["tip"]), -1, 3) - s["tip"][:, 1].reshape(len(s["tip"]), -1, 3).mean(0))[:, 5]
            ax[r, q].plot(np.arange(len(y)), y[:, np.argmax(y.var(0))], color="#8a8a85" if n == "real" else "#257de0", lw=1.8)
            ax[r, q].set_title(f"{n}, clip {i}", fontsize=9, loc="left")
            ax[r, q].spines[["top", "right"]].set_visible(False)
            ax[r, q].grid(axis="x", color="#e8e8e4")
            ax[r, q].set_xticks(range(0, 161, 16))
            ax[r, q].set_xlim(0, 160)
    for q in ax[-1]:
        q.set_xlabel("frame (grid = 16 frames)", fontsize=9)
    fig.supylabel("finger tip in the palm frame, cm", fontsize=9)
    fig.tight_layout()
    fig.savefig(picture, dpi=110)
