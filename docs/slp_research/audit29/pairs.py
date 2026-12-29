"""Model against another person, on one group of clips with one weight per clip and with clip lengths under control. (CPU, validation)

Group: validation clips whose sentence has at least one more clip BY ANOTHER SIGNER (signers from `signer_text.val_signers`, only to form the group).
Rows, all averaged first inside a clip, then over the clips of the group; Body / Hands of DTW-JPE:
  person           the other person's clip as it is        person, true length   evenly resampled to the length of the reference
  system           its own output, own length              system, true length   the same (length = ORACLE, diagnosis only)
  wrong sentence   real clips of other sentences, at the true length
usage: pairs.py <corpus> <system> ...
"""
import collections
import sys

import kit
import numpy as np
from joblib import Parallel, delayed
from kin import load
from signer_text import val_signers
from worth import fit, score

if __name__ == "__main__":
    c, names = sys.argv[1], sys.argv[2:]
    va = kit.split(c)
    who = list(val_signers(c, [x["name"] for x in va.inputs]))
    by = collections.defaultdict(list)
    for i, x in enumerate(va.inputs):
        by[x["text"]].append(i)
    mate = {i: [j for j in v if j != i and who[j] != who[i]] for v in by.values() for i in v}
    same = sum(any(j != i and who[j] == who[i] for j in by[x["text"]]) for i, x in enumerate(va.inputs))
    G = sorted(i for i, v in mate.items() if v)
    o, b, h, ids = load(c, "GT")
    real = {int(i): (b[o[u]:o[u + 1]], h[o[u]:o[u + 1]]) for u, i in enumerate(ids)}
    print(f"{c}: {len(set(who))} signers in validation; {len(G)} of {len(who)} clips have the same sentence by ANOTHER signer ({same} by the same signer, not used here); {np.mean([len(real[i][0]) for i in G]):.0f} frames against {np.mean([len(v[0]) for v in real.values()]):.0f} for all")
    rng = np.random.default_rng(0)
    order = sorted(real, key=lambda i: len(real[i][0]))
    at = {i: k for k, i in enumerate(order)}

    def row(lab, pairs, stretch):
        """pairs {clip: [(body, hand), ...]}"""
        job = [(i, q) for i in G for q in pairs[i]]
        S = np.array(Parallel(12)(delayed(score)(*((fit(q[0], len(real[i][0])), fit(q[1], len(real[i][0]))) if stretch else q), *real[i]) for i, q in job))
        k = np.array([i for i, _ in job])
        m = np.array([S[k == i].mean(0) for i in G])
        n = np.array([np.mean([len(q[0]) for q in pairs[i]]) / len(real[i][0]) for i in G]).mean() if not stretch else 1
        m = np.c_[m[:, 0], m[:, 1:].mean(1)]
        print(f"   {lab:34s} {m[:, 0].mean():.3f} / {m[:, 1].mean():.3f}   length {n:.3f}", flush=True)
        return m

    per = {i: [real[j] for j in mate[i]] for i in G}
    P = [row("person", per, False), row("person, true length", per, True)]
    row("wrong sentence, true length", {i: [real[j] for j in rng.permutation([j for j in order[max(0, at[i] - 25):at[i] + 26] if va.inputs[j]["text"] != va.inputs[i]["text"]])[:3]] for i in G}, True)
    for n in names:
        p, x, y, own = load(c, n)
        Q = {int(i): (x[p[u]:p[u + 1]], y[p[u]:p[u + 1]]) for u, i in enumerate(own)}
        for s in (False, True):
            m = row(n + (", true length" if s else ""), {i: [Q[i]] for i in G}, s) if set(G) <= set(Q) else None
            if m is not None:
                d = m - P[s]
                e = 1.96 * d.std(0) / np.sqrt(len(d))
                print(f"      minus the person at the same kind of length: {d[:, 0].mean():+.3f}+-{e[0]:.3f} / {d[:, 1].mean():+.3f}+-{e[1]:.3f}")
