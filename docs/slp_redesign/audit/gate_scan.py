"""Threshold of the missing-hand output, commitment to the plan and amplitude restoration, for one checkpoint.

Everything here is chosen on the validation split. usage: gate_scan.py <corpus> <checkpoint>[+<checkpoint>...] [--text] [--plan plan]     (":t" after a name: text model)
sure     confidence given to the network: own = the planner's probability, 1 = always certain
gain     g2m2-style amplitude restoration: poses are stretched around the clip mean to the single signers' amplitude
"""

import argparse

import numpy as np
import torch
from g2m4 import export, fill, layout, settle
from kit import DEV, Scorer, frames, pack, save
from refine import load_base
from t2m import stored_data, stored_encoder, stored_plan


@torch.no_grad()
def render_batch(nets, data, P, N, tx=None, sure=False, gain=0.0, who="share", cut=0.2, raw=False, fingers=None):
    """one batch -> (motion [B,T,135 or 159], time line, plan tensors); see render()"""
    V = len(data.signers)
    r = np.array([data.d["signer"].count(k) for k in data.signers], float)
    if who == "share" or isinstance(who, float):  # a float: exponent of the signers' shares, 0 = every signer counts the same
        r = r ** (1.0 if who == "share" else who)
        W = (r / r.sum()).tolist()
    else:
        W = np.eye(V + 1)[V if who is None else who].tolist()
    S = [k for k in range(len(W)) if W[k] > 0]
    g, w, gm = fill(P, data)
    if sure:
        w = torch.cat((gm[..., None].float(), w[..., 1:] * 0), -1)
    n, T = torch.tensor(N, device=DEV), (max(N) + 3) // 4 * 4
    who_ = {k: torch.full((len(P),), k, device=DEV) for k in S}
    with torch.autocast("cuda", torch.bfloat16):
        E = []
        for net in nets:
            if hasattr(net, "text"):
                net.text(*tx, n)
            E.append({k: net.encode(g, gm, who_[k], w) for k in S})
        if nets[0].noplan:
            ld = torch.log(torch.stack((torch.ones_like(n), n - 2, torch.ones_like(n)), 1).float())
        else:
            ld = sum(W[k] * e[k][1].float() for e in E for k in S) / len(nets)
        L = layout(ld, gm, n, T)
        X = [[net(e[k][0], *L, who_[k]).float() for k in S] for net, e in zip(nets, E)]
    fm, total = L[3][..., None].float(), 0

    def stat(y):
        m = (y * fm).sum(1, keepdim=True) / fm.sum(1, keepdim=True)
        return m, ((y - m) ** 2 * fm).sum(1, keepdim=True) / fm.sum(1, keepdim=True)

    def mean(fs):
        return sum(W[k] * f for k, f in zip(S, fs))

    power = torch.full((X[0][0].shape[-1],), float(gain), device=DEV)
    if fingers is not None:
        power[30:120] = fingers
    for x in X:
        y = mean(x)
        if gain:
            m, v = stat(y)
            z = m + (y - m) * (mean([stat(u)[1] for u in x]).sqrt() / v.sqrt().clamp_min(1e-3)).clamp(1, 2) ** power
            y = torch.cat((z[..., :133], y[..., 133:135], z[..., 135:]), -1)
        total = total + (settle(y, L[3], cut) if y.shape[-1] == 159 and not raw else y) / len(nets)
    return total, L, (g, gm, w, n)


def render(nets, data, plans, totals, enc=None, texts=None, sure=False, gain=0.0, bs=64, who="share", cut=0.2, raw=False, fingers=None):
    """list of [n,135] on the common time line: signer average, amplitude restored by `gain` (0 none, 1 full)

    nets: one network or several; several are averaged on the time line of their mean durations. Outputs with arm
    states are settled with `cut` first (see g2m4.settle) unless raw.
    """
    nets = nets if isinstance(nets, (list, tuple)) else [nets]
    out, order = [None] * len(plans), np.argsort(totals)
    for q in range(0, len(plans), bs):
        ids = order[q : q + bs]
        N = [totals[i] for i in ids]
        x, *_ = render_batch(nets, data, [plans[i] for i in ids], N, enc([texts[i] for i in ids], [plans[i] for i in ids]) if enc else None, sure, gain, who, cut, raw, fingers)
        for i, y, k in zip(ids, x, N):
            out[i] = y[:k].cpu()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("corpus")
    p.add_argument("name")
    p.add_argument("--text", action="store_true")
    p.add_argument("--plan", default="plan")
    p.add_argument("--truelength", action="store_true", help="clip lengths of the reference (oracle)")
    p.add_argument("--scale", type=float, default=1.0, help="shorter or longer clips: how much of DTW is length (analysis only)")
    A = p.parse_args()
    nets, st = [], None
    for k in A.name.split("+"):
        net, st = load_base(A.corpus, k.removesuffix(":t"), A.text or k.endswith(":t"))
        nets.append(net)
    S, total, vt = Scorer(A.corpus), frames(A.corpus), pack(A.corpus, "val")["texts"]
    if A.truelength:
        total = [len(x) for x in S.gt]
    total = [max(16, round(n * A.scale)) for n in total]
    data = stored_data(A.corpus, S.fk, st)
    plan = stored_plan(A.corpus, st, data, vt, A.plan)
    enc = stored_encoder(A.corpus, st, data) if any(hasattr(k, "text") for k in nets) else None
    name = A.name.replace(":t", "") + ("" if A.plan == "plan" else f"_{A.plan}") + "_truelength" * A.truelength + (f"_length{A.scale:g}" if A.scale != 1 else "")
    for sure in (False, True):
        for gain in (0.0, 1.0):
            if (net.noplan and sure) or (not net.noplan and not sure and gain):
                continue
            for cut in (0.2,):
                X = render(nets, data, plan, total, enc, vt, sure, gain, cut=cut)
                y = [export(x[None].to(DEV), [len(x)], cut)[0] for x in X]
                tag = f"{name}_sure{int(sure)}_gain{gain:g}_cut{cut}"
                S(tag, y, dict(missing=float(np.mean([(x[:, 133].sigmoid() > 0.5).float().mean() for x in X]))))
                save(f"{A.corpus}_{tag}", y)


if __name__ == "__main__":
    main()
