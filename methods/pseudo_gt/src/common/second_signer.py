"""Does a pose source keep what was signed? The same sentence signed by another person must be closer than other sentences. (CPU, CSL-Daily train)

CSL-Daily has every train sentence signed by two or three people. For <n> sentences, rendition A is the query and rendition B (another signer) of
every sentence forms the gallery. No text, gloss or network enters the score, so it can rank pose sources and distance functions alike.
Reports R@1, R@5, the chance that the true pair beats a random one (AUC), and the ratio of the true-pair distance to the random-pair distance.
usage: second_signer.py <n sentences> [frames per second kept]
"""

import sys as _sys; from pathlib import Path as _Path; _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if p.name == 'src' and (p / '_paths.py').exists()))); import _paths  # noqa: E402,F401
import gzip
import pickle
import sys
from pathlib import Path

import numba as nb
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shape_noise import D, ROOT, default_hand  # noqa: E402

from slp.data.sign_smplx import feats133  # noqa: E402
from slp.evaluation.smplx_fk import UPPER_BODY_IDX, SMPLXJoints  # noqa: E402


@nb.njit(fastmath=True, cache=True)
def dtw(a, b, wa, wb, k, mean):
    """a [n,J*3], b [m,J*3] flattened points, wa/wb [n,J] weights; per-frame cost = weighted mean point distance"""
    n, m, J = len(a), len(b), wa.shape[1]
    D, L = np.full((n + 1, m + 1), np.inf), np.zeros((n + 1, m + 1))
    D[0, 0] = 0
    for i in range(n):
        for j in range(m):
            s = w = 0.0
            for q in range(J):
                v = wa[i, q] * wb[j, q]
                if v > 0:
                    d = 0.0
                    for c in range(k):
                        z = a[i, k * q + c] - b[j, k * q + c]
                        d += z * z
                    s += v * np.sqrt(d)
                    w += v
            s = s / w if w > 0 else 0.0
            u, l, g = D[i, j + 1], D[i + 1, j], D[i, j]
            if g <= u and g <= l:
                D[i + 1, j + 1], L[i + 1, j + 1] = g + s, L[i, j] + 1
            elif u <= l:
                D[i + 1, j + 1], L[i + 1, j + 1] = u + s, L[i, j + 1] + 1
            else:
                D[i + 1, j + 1], L[i + 1, j + 1] = l + s, L[i + 1, j] + 1
    return D[n, m] / L[n, m] if mean else D[n, m]


@nb.njit(parallel=True, fastmath=True, cache=True)
def table(A, a0, B, b0, WA, WB, k, mean):
    n, m = len(a0) - 1, len(b0) - 1
    R = np.zeros((n, m), np.float32)
    for i in nb.prange(n):
        for j in range(m):
            R[i, j] = dtw(A[a0[i] : a0[i + 1]], B[b0[j] : b0[j + 1]], WA[a0[i] : a0[i + 1]], WB[b0[j] : b0[j + 1]], k, mean)
    return R


def pack(seqs):
    return np.concatenate(seqs).astype(np.float32), np.r_[0, np.cumsum([len(s) for s in seqs])].astype(np.int64)


def pairs(n, seed=0, split="train"):
    rows, by = pickle.load(gzip.open(D / f"CSL-Daily/csl_clean.{split}", "rb")), {}
    for r in rows:
        by.setdefault(r["text"], []).append(r)
    rng, out = np.random.default_rng(seed), []
    for t in rng.permutation(sorted(by)):
        v = by[t]
        if len({r["signer"] for r in v}) >= 2:
            i = rng.integers(len(v))
            other = [r for r in v if r["signer"] != v[i]["signer"]]
            out.append((v[i], other[rng.integers(len(other))]))
        if len(out) == n:
            return out
    return out


def score(R, name, quiet=False):
    """Tie-safe, NaN-safe retrieval scoring with exact expected fractional credit on ties (P0.5).
    An all-constant distance matrix returns exact chance: R@1 = 100/n, R@5 = 500/n, AUC = 50.0%!
    """
    R = np.asarray(R, np.float64)
    if not np.isfinite(R).all():
        raise ValueError(f"Non-finite entries in distance matrix for {name}")
    n = len(R)
    t = np.diag(R)
    # Count strictly closer negatives (`n_less`) and tied negatives (`n_tie`, excluding self diagonal!)
    n_less = (R < t[:, None]).sum(1)
    n_tie_all = (R == t[:, None]).sum(1)  # includes self (>= 1)
    n_tie_neg = np.maximum(n_tie_all - 1, 0)
    # Expected fractional credit for top-k when `k_rem = k - n_less` slots are shared uniformly across `n_tie_all` items
    r1 = np.where(n_less == 0, 1.0 / n_tie_all, 0.0)
    r5 = np.clip((5.0 - n_less) / n_tie_all, 0.0, 1.0)
    # Exact tie-aware pairwise win rate (AUC): strictly better gets 1, tied negative gets 0.5
    rank_mid = n_less + 0.5 * n_tie_neg
    auc = 1.0 - rank_mid / max(n - 1, 1)
    off = (R.sum(1) - t) / max(n - 1, 1)
    r = dict(
        r1=float(100.0 * r1.mean()),
        r5=float(100.0 * r5.mean()),
        auc=float(100.0 * auc.mean()),
        ratio=float(np.mean(t / np.maximum(off, 1e-12))),
    )
    if not quiet:
        print(f"  {name:58s} R@1 {r['r1']:5.1f}  R@5 {r['r5']:5.1f}  AUC {r['auc']:5.1f}  same/other distance {r['ratio']:.3f}", flush=True)
    return r


def score_bidirectional(R, name):
    """Evaluate BOTH A->B (`R`) and B->A (`R.T`) plus their average (eliminates one-sided query bias)."""
    ab = score(R, f"{name} [A->B]", quiet=True)
    ba = score(R.T, f"{name} [B->A]", quiet=True)
    avg = {k: 0.5 * (ab[k] + ba[k]) for k in ab}
    print(
        f"  {name:50s} R@1 {avg['r1']:5.1f} ({ab['r1']:4.1f}/{ba['r1']:4.1f})  "
        f"R@5 {avg['r5']:5.1f}  AUC {avg['auc']:5.1f}  s/o {avg['ratio']:.3f}",
        flush=True,
    )
    return dict(avg=avg, ab=ab, ba=ba)


def views(fk, rows, stride):
    """per clip: body joints relative to the neck [T,12,3], hands relative to the wrist [T,21,3] x 2, hand-was-seen flags [T,2]"""
    out = []
    for r in rows:
        d = pickle.load(open(D / "CSL-Daily/poses_video_level" / f"{r['name']}.pkl", "rb"))
        q = slice(0, None, stride)
        j, l, h = (x.numpy() for x in fk(feats133(d)[q], normalised=False))
        seen = np.stack([~default_hand(np.asarray(d[f"smplx_{z}hand_pose"]))[1][q] for z in "lr"], 1)
        out.append((j[:, UPPER_BODY_IDX] - j[:, UPPER_BODY_IDX[:1]], l - l[:, :1], h - h[:, :1], seen))
    return out


def main(n, stride=3):
    torch.set_num_threads(8)
    P = pairs(n)
    fk = SMPLXJoints("cpu", load_stats=False)
    A, B = (views(fk, [p[k] for p in P], stride) for k in (0, 1))
    who = [[p[k]["signer"] for p in P] for k in (0, 1)]
    print(f"{len(P)} sentences, pairs of different signers, one frame in {stride}; chance R@1 {100 / len(P):.2f} %")
    # one signer = mean and spread of every coordinate over that signer's clips in this sample
    def signer(V, W, part):
        s = {}
        for w in set(who[0]) | set(who[1]):
            x = np.concatenate([v[part] for U, H in ((V, who[0]), (W, who[1])) for v, h in zip(U, H) if h == w])
            s[w] = x.mean(0)
        return s

    def run(name, make, joints, mean=False, k=3):
        X, Y = [make(v, w) for v, w in zip(A, who[0])], [make(v, w) for v, w in zip(B, who[1])]
        a, a0 = pack([x[0].reshape(len(x[0]), -1) for x in X])
        b, b0 = pack([x[0].reshape(len(x[0]), -1) for x in Y])
        wa, wb = pack([x[1] for x in X])[0], pack([x[1] for x in Y])[0]
        return score(table(a, a0, b, b0, wa, wb, k, mean), name)

    full = lambda v, J: np.ones((len(v[0]), J), np.float32)  # noqa: E731
    M = [signer(A, B, p) for p in range(3)]
    G = [np.mean(list(m.values()), 0) for m in M]
    hand = lambda v: np.concatenate([v[1], v[2]], 1)  # noqa: E731
    hw = lambda v: np.repeat(v[3], 21, 1).astype(np.float32)  # noqa: E731
    run("SOKE Body, sum over the path (the published metric)", lambda v, w: (v[0], full(v, 12)), 12)
    run("SOKE Hand, sum over the path (the published metric)", lambda v, w: (hand(v), full(v, 42)), 42)
    run("Body, mean over the path", lambda v, w: (v[0], full(v, 12)), 12, True)
    run("Hand, mean over the path", lambda v, w: (hand(v), full(v, 42)), 42, True)
    run("Hand, mean, frames without a hand left out", lambda v, w: (hand(v), hw(v)), 42, True)
    run("Body, mean, signer's mean posture removed", lambda v, w: (v[0] - M[0][w] + G[0], full(v, 12)), 12, True)
    run("Hand, mean, seen only, signer's mean posture removed", lambda v, w: (hand((None, v[1] - M[1][w], v[2] - M[2][w])), hw(v)), 42, True)
    run("Body, mean, the clip's own mean posture removed", lambda v, w: (v[0] - v[0].mean(0), full(v, 12)), 12, True)
    whole = lambda v, b, l, r: np.concatenate([v[0][:, 5:7] - b[5:7], l * 1.0, r * 1.0], 1)  # noqa: E731
    run("wrists + hands, mean, seen only", lambda v, w: (whole(v, 0 * G[0], v[1], v[2]), np.concatenate([full(v, 2) * 10, hw(v)], 1)), 44, True)
    run("wrists + hands, mean, seen only, signer removed", lambda v, w: (whole(v, M[0][w], v[1] - M[1][w], v[2] - M[2][w]), np.concatenate([full(v, 2) * 10, hw(v)], 1)), 44, True)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 3)
