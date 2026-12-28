"""Does a clip show ITS sentence? Rank of the own sentence among 256 validation sentences, judged by CTC readers. (CPU)

S[i, j] = log p(signs of sentence j | motion i), centred over motions and over sentences, so that neither long sentences
nor blank-heavy clips win by themselves. How2Sign: content words and the two word readers; PHOENIX, CSL: gloss and the two
gloss readers. Clip length alone gives a little above chance (row "still": mean pose with the lengths of V23).
usage: retrieve.py <corpus> <system> [...]     systems as in parts.outputs, and "still"
"""

import sys
from pathlib import Path

import numpy as np
import torch
from kit import DEV, ROOT, fk_model, pack, split
from numba import njit, prange
from parts import outputs

SIZE = 256


@njit(parallel=True, cache=True)
def likelihood(lp, n, y, m):
    """lp [A,T,V] log-probabilities (0 = blank) of n frames, y [B,L] sequences of length m -> [A,B] log p(y | x)"""
    out = np.full((len(lp), len(y)), -1e9)
    for a in prange(len(lp)):
        for b in range(len(y)):
            L = 2 * m[b] + 1
            s = np.full(L, -np.inf)
            s[0], s[1] = lp[a, 0, 0], lp[a, 0, y[b, 0]]
            for t in range(1, n[a]):
                for i in range(L - 1, -1, -1):
                    v = s[i]
                    if i > 0:
                        v = np.logaddexp(v, s[i - 1])
                        if i > 1 and i % 2 and y[b, i // 2] != y[b, i // 2 - 1]:
                            v = np.logaddexp(v, s[i - 2])
                    s[i] = v + (lp[a, t, y[b, i // 2]] if i % 2 else lp[a, t, 0])
            out[a, b] = np.logaddexp(s[L - 1], s[L - 2])
    return out


def readers(c):
    """{name: (network, {word: column})}"""
    if c == "how2sign":
        from recog import Reader

        out = {}
        for tag in ("reader", "judge"):
            d = torch.load(Path("outputs/caf_diag15") / f"how2sign_word{tag}.pt", weights_only=False, map_location=DEV)
            net = Reader(81, len(d["vocab"]), d["width"]).to(DEV).eval()
            net.load_state_dict(d["state"])
            out[tag] = net, {w: k for k, w in enumerate(d["vocab"])}
        return out
    from common import OUT
    from score_arm import reader

    return {t: reader(OUT / f"{c}_{t}.pt") for t in ("reader", "judge")}


@torch.no_grad()
def ranks(net, ft, seqs, parts):
    from recog import collate

    out = []
    for q in parts:
        x, v = collate([ft[i] for i in q])
        lp, n = net(x, v)
        y = np.zeros((len(q), max(len(seqs[i]) for i in q)), np.int64)
        for b, i in enumerate(q):
            y[b, : len(seqs[i])] = seqs[i]
        s = likelihood(lp.cpu().numpy().astype(np.float64), n.cpu().numpy(), y, np.array([len(seqs[i]) for i in q]))
        s = np.maximum(s, -1e4)
        s = s - s.mean(0) - s.mean(1, keepdims=True)
        out.append(1 + (s > np.diag(s)[:, None]).sum(1))
    return np.concatenate(out)


def main(c, *names):
    from recog import batched

    torch.set_num_threads(6)
    va, sp, fk = pack(c, "val"), split(c), fk_model()
    if c == "how2sign":
        from h2s_words import words

        items = [words(t) for t in va["texts"]]
    else:
        items = va["gloss"]
    for tag, (net, ix) in readers(c).items():
        seqs = [[ix[w] for w in s if w in ix] for s in items]
        ok, seen = [], set()  # one clip per sentence, so that no other clip has the same answer
        for i in np.random.default_rng(0).permutation(len(seqs)):
            if len(seqs[i]) >= 2 and va["texts"][i] not in seen:
                seen.add(va["texts"][i])
                ok.append(int(i))
        parts = [ok[a : a + SIZE] for a in range(0, len(ok) - SIZE + 1, SIZE)]
        print(f"{c} {tag}: {len(parts)} groups of {SIZE} sentences; chance R@1 {100 / SIZE:.1f} R@10 {1000 / SIZE:.1f}", flush=True)
        for name in names:
            if name == "still":
                mean = pack(c)["X"].mean(0).numpy()
                z = {i: np.repeat(mean[None], len(x), 0) for i, x in outputs(c, "V23", sp).items()}
            else:
                z = outputs(c, name, sp)
            use = [[i for i in q if i in z] for q in parts]
            need = sorted({i for q in use for i in q})
            ft = dict(zip(need, batched(fk, [np.asarray(z[i], np.float32) for i in need])))
            r = ranks(net, ft, seqs, use)
            print(f"   {name:26s} R@1 {100 * (r == 1).mean():5.1f}  R@10 {100 * (r <= 10).mean():5.1f}  MRR {(1 / r).mean():.3f}  median rank {np.median(r):.0f}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
