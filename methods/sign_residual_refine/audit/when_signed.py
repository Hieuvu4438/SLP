"""Where signing clearly costs hand error: in clips whose signer really signed the words, or in clips whose signer left them out? (CPU, validation)

Every validation clip gets the mean clearness z of the words of its sentence in the REAL clip, from four networks that link words and
movements and never saw it (docs/caf_sign_improve/audit/ground.py), minus the same for the words of another sentence on the same clip:
a long clip offers every word a better best moment. The clips are cut into equal parts by that difference, within quarters of length, and the paired
difference in DTW-JPE is told for each part. A diagnosis: z needs the real clip and is not known when signs are made.
usage: when_signed.py <corpus> <system> <reference system> [...] [translator]     systems as in parts.outputs of docs/slp_redesign/audit;
translator = cut by what the tuned Uni-Sign translator reads in the real clip instead of z
"""

import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
from kit import Scorer, fk_model, split
from parts import outputs

PARTS = 4


def clearness(c, clips, words):
    """[clips] mean z of the words of the own or another sentence at their best moment, over the four networks; nan without a known word"""
    z = []
    for part in range(4):
        d = torch.load(f"outputs/caf_improve/ground/{c}_part{part}_curves.pt", weights_only=False)[words]
        assert len(d) == clips, (len(d), clips)
        q = np.load(f"outputs/caf_improve/ground/{c}_part{part}_null.npz")
        null = {str(w): (float(m), max(float(s), 1e-3)) for w, m, s in zip(q["words"], q["mean"], q["sd"])}
        smooth = lambda r: np.convolve(np.pad(r.astype(np.float32), 1, "edge"), np.ones(3) / 3, "valid")  # noqa: E731
        z.append([np.mean([(smooth(r).max() - null[w][0]) / null[w][1] for w, r in zip(g, a)]) if len(g) else np.nan for g, _, a, _ in d])
    return np.mean(z, 0)


def told(c, sp):
    """[clips] share of the longer words of a sentence that the tuned Uni-Sign translator finds in the REAL clip, minus the same for a
    translation of another clip: a second opinion that shares nothing with z"""
    d = json.loads(Path(f"outputs/slp_redesign/bt/{c}_tuned.json").read_text())
    assert d["names"] == [x["name"] for x in sp.inputs]
    words = lambda t: {w for w in re.findall(r"[^\W\d_]+", t.lower()) if len(w) > 3}  # noqa: E731
    said, read = [words(t) for t in d["refs"]], [words(t) for t in d["gt"]]
    other = np.random.default_rng(0).permutation(len(read))
    share = lambda a, b: len(a & b) / len(a) if a else np.nan  # noqa: E731
    return np.array([share(a, read[i]) - share(a, read[j]) for i, (a, j) in enumerate(zip(said, other))])


def main(c, new, *refs):
    by_translator, refs = "translator" in refs, [r for r in refs if r != "translator"]
    sp = split(c)
    n, S = len(sp.inputs), Scorer(c, fk_model("cpu"))
    z = told(c, sp) if by_translator else clearness(c, n, "own") - clearness(c, n, "other")
    frames = np.array([len(x) for x in sp.targets])
    got = {}
    for a in (new, *refs):
        x = outputs(c, a, sp)
        S(a, [np.asarray(x[i], np.float32) for i in range(n)])
        got[a] = {k: np.array(S.last[k]) for k in ("body", "hand")}
    ok = np.isfinite(z)
    part, order = np.full(n, -1), np.flatnonzero(ok)[np.argsort(frames[ok], kind="stable")]
    for same in np.array_split(order, 4):  # clips of about one length
        for p, i in enumerate(np.array_split(same[np.argsort(z[same], kind="stable")], PARTS)):
            part[i] = p
    rng = np.random.default_rng(0)
    print(f"{c}: {ok.sum()} clips with known words, {n - ok.sum()} without")
    for r in refs:
        for k in ("body", "hand"):
            line = f"{new} - {r}, {k}:"
            for p in range(PARTS):
                i = np.flatnonzero(ok & (part == p))
                d = (got[new][k] - got[r][k])[i]
                b = d[rng.integers(0, len(d), (4000, len(d)))].mean(1)
                line += f"\n    z {z[i].mean():+.2f}, {frames[i].mean():.0f} frames, reference {got[r][k][i].mean():.3f}: {d.mean():+.3f} [{np.quantile(b, .025):+.3f}, {np.quantile(b, .975):+.3f}] = {100 * d.mean() / got[r][k][i].mean():+.1f} %"
            d = (got[new][k] - got[r][k])[ok]
            print(line + f"\n    correlation with z {np.corrcoef(z[ok], d)[0, 1]:+.2f}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
