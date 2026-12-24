"""Are the word windows found without gloss in the right place? Compared with the windows of the gloss aligner, for words
that are written like a sign of the gloss (checking only). (CPU)

usage: window_check.py <corpus> <windows> [...]
"""

import collections
import re
import sys

import numpy as np
import torch
from content import content
from kit import ROOT, pack


def main(c, *names):
    d = pack(c)

    def norm(g):
        return (content(c, g.lower().replace("-", " ")) or ["?"])[0] if c == "phoenix" else re.sub(r"[{}\d]", "", g)

    for name in names:
        W = torch.load(ROOT / "cache" / f"{c}_{name}.pt", weights_only=False)
        iou, off, far, words = [], [], [], collections.defaultdict(list)
        for i, q in enumerate(W):
            G = collections.defaultdict(list)
            for g, a, e in d["windows"][i]:
                G[norm(g)].append((a, e))
            for w, a, e in q or []:
                if w in G:
                    b = max(((min(e, v) - max(a, u)) / (max(e, v) - min(a, u)), abs((a + e) - (u + v)) / 2, u, v) for u, v in G[w])
                    iou.append(max(0, b[0]))
                    off.append(b[1])
                    far.append(b[0] <= 0)
                    words[w].append(b[0] <= 0)
        size = np.array([len(words[w]) for w in words])
        bad = np.array([np.mean(words[w]) for w in words])
        print(c, name, f"words checked {len(iou)} | overlap (IoU) mean {np.mean(iou):.2f} | centre off by {np.percentile(off, [25, 50, 75, 90])} frames | no overlap at all {100 * np.mean(far):.1f}%", "| by number of clips of the word:", " ".join(f"{a}-{b}: {100 * bad[(size >= a) & (size <= b)].mean():.0f}%" for a, b in ((1, 4), (5, 9), (10, 19), (20, 99), (100, 10**6))))


if __name__ == "__main__":
    main(*sys.argv[1:])
