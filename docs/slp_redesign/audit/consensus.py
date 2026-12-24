"""Several draws of the flow, and the one that agrees best with the others (minimum Bayes risk decoding).

One draw is lively but contains random choices that the text does not imply (a posture, a detour, a handshape); the
average of many draws contains none, but stands still. The draw with the smallest summed distance to the other draws is
a real draw and has the fewest of them. Distance = body + hand along one optimal warping path each, as in the
published numbers. No reference is read.
usage: consensus.py <corpus> <refiner checkpoint> [--text] [--draws 8] [--grid gain:tau[/tau of the fingers]:steps:who ...]
"""

import argparse

import numpy as np
import torch
from joblib import Parallel, delayed
from kit import DEV, Scorer, frames, joints, pack, save
from refine import load_base
from refine_scan import load_refiner, refined
from t2m import stored_data, stored_encoder, stored_plan

from slp.evaluation.metrics import dtw_cost


@torch.no_grad()
def between(fk, draws, chunk=16):
    """draws [N][clip] of equal length -> distances [clip, N, N]"""
    N = len(draws)
    a, b = torch.triu_indices(N, N, 1, device=DEV)
    D, out = np.zeros((len(draws[0]), N, N)), []

    def flush(pool, last):
        d = pool(delayed(lambda c: [[dtw_cost(z)[0] for z in q] for q in c])(c) for c in out)
        for i, q in enumerate(d):
            q, k = np.array(q), last - len(out) + 1 + i
            D[k, a.cpu(), b.cpu()] = D[k, b.cpu(), a.cpu()] = q[:, 0] + (q[:, 1] + q[:, 2]) / 2
        out.clear()

    pool = Parallel(8, "threading")
    for i in range(len(draws[0])):
        body, hands = joints(fk, torch.as_tensor(np.stack([d[i] for d in draws])).float().to(DEV))  # [N,T,12,3], [N,T,2,21,3]

        def cost(x):  # [N,T,J,3] -> [pairs,T,T]
            r = 0
            for k in range(x.shape[2]):
                r = r + torch.cat([torch.cdist(x[a[s : s + chunk], :, k], x[b[s : s + chunk], :, k]) for s in range(0, len(a), chunk)])
            return r / x.shape[2]

        out.append(torch.stack((cost(body), cost(hands[:, :, 0]), cost(hands[:, :, 1])), 1).cpu().numpy())
        if len(out) == 64 or i == len(draws[0]) - 1:  # one matrix per pair and part: How2Sign does not fit in memory at once
            flush(pool, i)
    return D


@torch.no_grad()
def readable(c, fk, draws, plan, tag="reader"):
    """log-likelihood per planned gloss of every draw under one gloss reader -> [clip, N]"""
    from recog import batched, collate
    from retrieve import readers

    net, ix = readers(c)[tag]
    y = [[ix[g] for g in (q[0] if isinstance(q[0], (list, tuple)) else q) if g in ix] for q in plan]
    out = np.zeros((len(plan), len(draws)))
    for k, d in enumerate(draws):
        ft = batched(fk, d)
        for s in range(0, len(ft), 64):
            x, v = collate(ft[s : s + 64])
            lp, n = net(x, v)
            m = torch.tensor([len(q) for q in y[s : s + 64]])
            t = torch.tensor([g for q in y[s : s + 64] for g in q])
            out[s : s + 64, k] = -torch.nn.functional.ctc_loss(lp.float().cpu().transpose(0, 1), t, n.cpu(), m, reduction="none", zero_infinity=True).numpy() / m.clamp_min(1).numpy()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("corpus")
    p.add_argument("name")
    p.add_argument("--text", action="store_true")
    p.add_argument("--draws", type=int, default=8)
    p.add_argument("--grid", nargs="+", default=("1:1:6:z0.5",))
    p.add_argument("--free", action="store_true", help="the flow may change the mean posture of the clip")
    p.add_argument("--reader", action="store_true", help="gloss plans: also keep the draw whose planned signs `reader` reads best (judge it by `judge`)")
    p.add_argument("--first", type=int, default=0, help="only the first clips (a quick look)")
    A = p.parse_args()
    net, st = load_refiner(A.corpus, A.name, A.text)
    base, sb = load_base(A.corpus, st["base"], A.text)
    net.mode, net.noplan = base.mode, base.noplan
    S = Scorer(A.corpus, sub=range(A.first) if A.first else None)
    total, vt = frames(A.corpus), pack(A.corpus, "val")["texts"]
    data = stored_data(A.corpus, S.fk, sb)
    plan = stored_plan(A.corpus, sb, data, vt)
    if A.first:
        total, vt, plan = total[: A.first], vt[: A.first], plan[: A.first]
    enc = stored_encoder(A.corpus, sb, data) if A.text else None
    for z in A.grid:
        gain, tau, steps, who = z.split(":")
        tau, _, hand = tau.partition("/")
        tag = f"{A.name}_g{gain}_t{z.split(':')[1].replace('/', '-')}_n{steps}_{who}{'' if A.free else '_c'}"
        draws = [refined(net, base, st["sigma"], data, plan, total, enc, vt, float(gain), float(tau), int(steps), float(who[1:]) if who[0] == "z" else who, seed=k, centre=not A.free, tau_hand=float(hand) if hand else None) for k in range(A.draws)]
        D = between(S.fk, draws)
        k = 1
        while k <= A.draws:
            best = D[:, :k, :k].sum(-1).argmin(1)
            y = [draws[b][i] for i, b in enumerate(best)]
            S(f"{tag}_of{k}", y, dict(apart=float(D.sum() / len(D) / (A.draws * (A.draws - 1)))))
            if not A.first and k in (1, A.draws):
                save(f"{A.corpus}_{tag}_of{k}", y)
            k *= 2
        if A.reader:
            L = readable(A.corpus, S.fk, draws, plan)
            near = D.sum(-1).argsort(1)[:, : A.draws // 2]  # the half that agrees best
            for tag2, best in (("read", L.argmax(1)), ("both", near[np.arange(len(L)), np.take_along_axis(L, near, 1).argmax(1)])):
                y = [draws[b][i] for i, b in enumerate(best)]
                S(f"{tag}_{tag2}{A.draws}", y)
                if not A.first:
                    save(f"{A.corpus}_{tag}_{tag2}{A.draws}", y)


if __name__ == "__main__":
    main()
