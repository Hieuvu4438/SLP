"""Places the words of a sentence in its clip: evidence of both networks, order as a preference, no two words at one moment. (CPU)

The best path over the words in the order of the sentence: sum of the evidence, minus `back` when a word comes before the one
that it follows in the sentence, minus `clash` when both want the same moment. back = 0: no order; back = 99: the order is forced.
usage: link.py <curves file> <out name> [back=] [clash=] [ctc=weight of the CTC reader] [half=frames on each side] [tile=0]
tile = 1: a word lasts from half way to the word before until half way to the next one, at most `half` frames on each side.
Writes <corpus>_<out name>.json in the form of ground.py.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch


def place(E, back, clash, near=3):
    """E [words, moments] -> a moment for every word"""
    W, T = E.shape
    t = np.arange(T)
    cost = back * (t[:, None] > t[None]) + clash * np.clip(1 - np.abs(t[:, None] - t[None]) / near, 0, 1)  # before, now
    S, P = E[0].copy(), []
    for w in range(1, W):
        M = S[:, None] - cost
        P.append(M.argmax(0))
        S = M.max(0) + E[w]
    out = [int(S.argmax())]
    for p in reversed(P):
        out.append(int(p[out[-1]]))
    return out[::-1]


def main(file, name, back=0.0, clash=0.0, ctc=1.0, half=8, tile=0):
    d, half = torch.load(file, weights_only=False), int(half)
    rows = [q for k in ("train",) for q in d[k]]
    # both kinds of evidence in units of their own spread over the moments of a clip
    sa = np.mean([a.astype(np.float32).std(1).mean() for g, _, a, _ in rows[:4000] if len(g)])
    sb = np.nanmean([b.astype(np.float32).std(1).mean() for g, _, _, b in rows[:4000] if len(g)]) if "how2sign" in file else 1.0

    def windows(q):
        g, n, a, b = q
        if not len(g):
            return []
        E = a.astype(np.float32) / sa
        E = E - E.mean(1, keepdims=True)
        B = b.astype(np.float32) / sb
        E = E + ctc * np.nan_to_num(B - B.mean(1, keepdims=True))
        E = np.stack([np.convolve(np.pad(e, 1, "edge"), np.ones(3) / 3, "valid") for e in E])
        out = []
        at = [min(n, round((t + 0.5) * 4)) for t in place(E, back, clash)]
        for j, (w, t) in enumerate(zip(g, at)):
            if tile:  # needs the order of the sentence
                a = max(t - half, (at[j - 1] + t) // 2 if j else 0, 0)
                e = min(t + half, (at[j + 1] + t + 1) // 2 if j + 1 < len(at) else n, n)
                out.append([w, a, max(e, a + 1)])
                continue
            s = min(max(0, t - half), max(0, n - 2 * half))
            out.append([w, s, min(n, s + 2 * half)])
        return out

    r = dict(train=dict(zip(d["names"], map(windows, d["train"]))), own=[windows(q) for q in d["own"]], other=[windows(q) for q in d["other"]])
    f = Path(file)
    f.with_name(f"{f.name.split('_')[0]}_{name}.json").write_text(json.dumps(r))
    p = [(v[1] > u[1]) for q in r["own"] for u, v in zip(q, q[1:]) if u[1] != v[1]]
    print(name, "neighbours in the order of the sentence, unseen clips:", round(100 * float(np.mean(p)), 1), "%")


if __name__ == "__main__":
    k = dict(a.split("=") for a in sys.argv[3:])
    main(sys.argv[1], sys.argv[2], **{q: float(v) for q, v in k.items()})
