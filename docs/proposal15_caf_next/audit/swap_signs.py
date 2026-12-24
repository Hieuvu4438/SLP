"""Which articulator carries the lost sign identity? (CPU)

V23 is put on the GT timeline with the body DTW path, then place, palm rotation or handshape is
replaced by GT in the reader's input. Unlike a swap measured in centimetres, the score is the share
of glosses the frozen reader recovers. It is an oracle analysis; the hybrids are not real motion.
Also reports how well clip-level geometric errors track clip-level recall.
"""

import sys

import numpy as np
import torch
from common import OUT, load, split
from joblib import Parallel, delayed
from probes import KinemaSMPLX, _fast_dtw_path, cost, measure, state
from recog import SLICES, Reader, align, batched, decode, rates
from scipy.stats import spearmanr

FK = None


def path(p, g):
    global FK
    torch.set_num_threads(1)
    FK = FK or KinemaSMPLX().eval()
    with torch.no_grad():
        a, b = state(FK, p), state(FK, g)
    i, j = _fast_dtw_path(cost(a[0], b[0]))
    m = measure(a, b)
    return np.array([i[j == t][(j == t).sum() // 2] for t in range(len(g))]), {k: m[k] for k in ("body", "hand", "body_step", "hand_step", "wrist", "so3", "tip", "amp", "speed")}


def main(c):
    torch.set_num_threads(8)
    va, free = split(c), load(f"{c}_free")
    ids = np.linspace(0, len(va.inputs) - 1, min(519, len(va.inputs)), dtype=int)
    d = torch.load(OUT / f"{c}_reader.pt", weights_only=False)
    ix = {g: k for k, g in enumerate(d["vocab"])}
    net = Reader(81, len(ix))
    net.load_state_dict(d["state"])
    r = Parallel(n_jobs=8)(delayed(path)(free[i], va.targets[i]) for i in ids)
    fk = KinemaSMPLX().eval()
    g = batched(fk, [np.asarray(va.targets[i], np.float32) for i in ids])
    p = batched(fk, [free[i] for i in ids])
    w = [x[torch.as_tensor(k)] for x, (k, _) in zip(p, r)]
    ref = [[ix.get(q, -1) for q in va.inputs[i]["gloss"].split()] for i in ids]
    full = {"ground truth": g, "V23 own timing": p, "V23 on GT timeline": w}
    for name, parts in {"+ GT place": ["place"], "+ GT palm": ["rot"], "+ GT handshape": ["shape"], "+ GT place, palm": ["place", "rot"],
                        "+ GT place, handshape": ["place", "shape"], "+ GT palm, handshape": ["rot", "shape"]}.items():
        q = [x.clone() for x in w]
        for x, y in zip(q, g):
            for s in parts:
                x[:, SLICES[s]] = y[:, SLICES[s]]
        full[name] = q
    rng = np.random.default_rng(0)
    n = np.array([len(x) for x in ref])
    keep = {}
    for name, f in full.items():
        h = decode(net, f)
        keep[name] = np.array([len(align(a, b)[1]) for a, b in zip(h, ref)])
        o = rates(h, ref)
        bs = [100 * keep[name][k].sum() / n[k].sum() for k in rng.integers(0, len(n), (1000, len(n)))]
        print(f"{c:8s} {name:26s} recall {o['recall']:5.1f} [{np.quantile(bs, .025):.1f}, {np.quantile(bs, .975):.1f}]  WER {o['wer']:5.1f}  length {o['len_ratio']:.2f}", flush=True)
    rec = keep["V23 own timing"] / n
    print(c, "Spearman clip recall vs", {k: round(float(spearmanr(rec, [m[k] for _, m in r])[0]), 2) for k in r[0][1]})
    b = np.array([m["body_step"] for _, m in r])
    best = b <= np.quantile(b, 0.25)
    print(c, "best quarter by Body cm/step: clips with no recognised sign", round(100 * float((rec[best] == 0).mean()), 1), "% ; all clips", round(100 * float((rec == 0).mean()), 1), "%")


if __name__ == "__main__":
    for c in sys.argv[1:]:
        main(c)
