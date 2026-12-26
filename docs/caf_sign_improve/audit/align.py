"""Windows and prototypes of the signs, estimated together (CPU, training clips only)

Every sign of a training clip has a window that a grounding network gave it once. Here, in turns:
  E  each clip is cut anew into its own signs, in order, so that it is nearest to their prototypes (dynamic programming over tokens);
     the prototypes never contain the clip itself
  M  the prototypes are the means of the new windows, brought to 6 phases (weighted by the evidence of the uses if a file is given)
Two things hold the cut: the usual length of the sign, and the window it had before.
usage: align.py <corpus> <name> [evidence file] [rounds=6]     -> outputs/caf_improve/plans/<corpus>_<name>.json
"""

import json
import sys

import numpy as np
import torch
from joblib import Parallel, delayed

from methods.articulator_flow.language import DEFAULT_QWEN_PATH, Qwen3TokenizerAdapter
from methods.articulator_flow.plans import END, START, SignBook
from methods.articulator_flow.train import ROOT

PHASES, LONGEST, DIMS = 6, 24, 20  # a token of 128 correlated numbers counts like 20 independent ones
SIZE, STAY = 0.5, 2.0  # spread of the log-length of a sign; of a border around the old one, in tokens


def at_tokens(n):
    """[n,PHASES] weights that lay a prototype out on n tokens, as lay_out does"""
    x = ((np.arange(n) + 0.5) / n * PHASES - 0.5).clip(0, PHASES - 1)
    lo = np.floor(x).astype(int)
    hi, w = np.minimum(lo + 1, PHASES - 1), x - lo
    A = np.zeros((n, PHASES), np.float32)
    A[np.arange(n), lo] += 1 - w
    A[np.arange(n), hi] += w
    return A


def at_phases(y, a, e):
    """windows [K] in tokens of a clip y [T,D] -> [K,PHASES,D], as read_phases does"""
    t = (a[:, None] + (e - a)[:, None] * (np.arange(PHASES) + 0.5) / PHASES - 0.5).clip(0, len(y) - 1)
    lo = np.floor(t).astype(int)
    hi, w = np.minimum(lo + 1, len(y) - 1), (t - lo)[..., None]
    return (y[lo] * (1 - w) + y[hi] * w).astype(np.float32)


LAY = {n: at_tokens(n) for n in range(1, LONGEST + 1)}


def cut(y, proto, sign, mean, old):
    """y [T,D] and proto [K,PHASES,D], both divided by the spread of what the signs leave open -> borders [K+1] in tokens, cost"""
    n, k = len(y), len(sign)
    if n < k - 2 or n < 2:
        return old, np.nan
    long = min(LONGEST, n)
    C = np.full((k, n + 1, long + 1), np.inf)  # item, first token, length
    C[(sign == START) | (sign == END), :, 0] = 0
    sq = np.concatenate([[0], (y**2).sum(1).cumsum()])
    for m in range(1, long + 1):
        T = np.einsum("mp,kpd->kmd", LAY[m], proto).reshape(k, -1)
        Y = np.lib.stride_tricks.sliding_window_view(y, m, axis=0).transpose(0, 2, 1).reshape(n - m + 1, -1)
        C[:, : n - m + 1, m] = 0.5 * DIMS / y.shape[1] * (sq[m:] - sq[:-m] + (T**2).sum(1)[:, None] - 2 * T @ Y.T) + 0.5 * ((np.log(m) - mean[:, None]) / SIZE) ** 2
    stay = 0.5 * ((np.arange(n + 1) - old[1:-1, None]) / STAY) ** 2  # [K-1, n+1] for the border after item k
    best, back = np.full(n + 1, np.inf), np.zeros((k, n + 1), int)
    best[0] = 0
    for i in range(k):
        new = np.full(n + 1, np.inf)
        for m in range(long + 1):
            v = best[: n + 1 - m] + C[i, : n + 1 - m, m]
            better = v < new[m:]
            new[m:][better], back[i, m:][better] = v[better], m
        best = new + (stay[i] if i < k - 1 else 0)
    if not np.isfinite(best[n]):
        return old, np.nan
    b = [n]
    for i in range(k - 1, -1, -1):
        b.append(b[-1] - back[i, b[-1]])
    return np.array(b[::-1], float), best[n]


def main(c, name, *rest):
    rounds = int(next((r[7:] for r in rest if r.startswith("rounds=")), 6))
    weigh = next((r for r in rest if r.endswith(".json")), None)
    train = torch.load(ROOT / f"v20/cache_caget/{c}/train.pt", map_location="cpu", weights_only=True)
    f = json.load(open(f"outputs/caf_improve/plans/{c}.json"))
    own, ys = [f["train"][n] for n in train["names"]], [y.float().numpy() for y in train["y"]]
    book = SignBook.of([[g for g, *_ in q] for q in own], Qwen3TokenizerAdapter(DEFAULT_QWEN_PATH, max_length=128), 5)
    z = json.load(open(weigh)) if weigh else {}
    S, B, W = [], [], []
    for n, y, q in zip(train["names"], ys, own):
        p = book.batch([[g for g, *_ in q]], [np.array([v[1:] for v in q]).reshape(-1, 2)])
        S.append(p["sign"][0].numpy())
        B.append(np.append(p["cut"][0][:, 0].numpy(), 1.0) * len(y))
        e = np.array([1.0, *(z.get(n) or [1.0] * len(q)), 1.0])
        W.append(np.maximum(e, 0) ** 2 + 1e-3 if weigh else np.ones(len(e)))
    first, D = [b.copy() for b in B], ys[0].shape[1]
    flat = np.concatenate(S)

    def means(B):
        keep = [(s != 0) & (np.diff(b) >= 0.25) for s, b in zip(S, B)]
        U = [at_phases(y, b[:-1], b[1:]) for y, b in zip(ys, B)]
        w = np.concatenate([v * k for v, k in zip(W, keep)])
        n = np.bincount(flat, np.concatenate(keep).astype(float), len(book))
        w = w * (n / np.maximum(np.bincount(flat, w, len(book)), 1e-9))[flat]  # weights of a sign have mean 1
        total = np.zeros((len(book), PHASES, D), np.float32)
        np.add.at(total, flat, np.concatenate(U) * w[:, None, None].astype(np.float32))
        at = np.cumsum([0, *map(len, S)])
        lens = np.log(np.maximum(np.concatenate([np.diff(b) for b in B]), 0.5))
        ok = np.concatenate(keep)
        size = (np.bincount(flat[ok], lens[ok], len(book)) + 5 * lens[ok].mean()) / (np.bincount(flat[ok], minlength=len(book)) + 5)
        return total, n, size, U, [w[a:e] for a, e in zip(at, at[1:])], keep

    def without(i, M):
        """prototypes of the items of clip i that clip i did not help to make"""
        total, n, _, U, w, keep = M
        same = (S[i][:, None] == S[i][None]) * w[i][None]
        s = total[S[i]] - np.einsum("kj,jpd->kpd", same.astype(np.float32), U[i])
        return s / (n[S[i]] - (S[i][:, None] == S[i][None])[:, keep[i]].sum(1) + 1).clip(1)[:, None, None].astype(np.float32)

    def left(B, M):
        """what the signs leave of every number, and the share of the variance that is"""
        E, N = np.zeros(D), 0
        for i in range(0, len(ys), 5):
            P = without(i, M)
            for k, (a, e) in enumerate(zip(B[i][:-1].round().astype(int), B[i][1:].round().astype(int))):
                if e > a:
                    E += ((ys[i][a:e] - at_tokens(e - a) @ P[k]) ** 2).sum(0)
                    N += e - a
        return E / N

    M = means(B)
    v = left(B, M)
    print(f"{c} {name}: {len(ys)} clips; the signs leave {v.mean():.3f} of the variance", flush=True)
    for r in range(rounds):
        sd = np.sqrt(v).astype(np.float32)
        out = Parallel(n_jobs=12, batch_size=32)(delayed(cut)(ys[i] / sd, without(i, M) / sd, S[i], M[2][S[i]], first[i]) for i in range(len(ys)))
        new = [o[0] for o in out]
        moved = np.concatenate([np.abs(a - b)[1:-1] for a, b in zip(new, B)])
        far = np.concatenate([np.abs(a - b)[1:-1] for a, b in zip(new, first)])
        B, M = new, means(new)
        v = left(B, M)
        print(f"  round {r + 1}: cost {np.nanmean([o[1] for o in out]):.2f}, borders moved {moved.mean():.2f} tokens, {far.mean():.2f} from the first; the signs leave {v.mean():.3f}", flush=True)
    for n, y, q, b in zip(train["names"], ys, own, B):
        f["train"][n] = [[g, float(b[k + 1] / len(y)), float(b[k + 2] / len(y))] for k, (g, *_) in enumerate(q)]
    json.dump(f, open(f"outputs/caf_improve/plans/{c}_{name}.json", "w"), ensure_ascii=False)


if __name__ == "__main__":
    main(*sys.argv[1:])
