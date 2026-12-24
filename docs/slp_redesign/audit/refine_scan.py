"""Operating points of the refiner: amplitude restoration of the base, starting noise, number of steps, signer.

usage: refine_scan.py <corpus> <refiner checkpoint> [--text] [--grid "gain:tau:steps:who" ...]
who: share | hidden | true (the true signer is not known to a text-only system: oracle, or the text + signer protocol)
"""

import argparse

import numpy as np
import torch
from g2m4 import ARM, early, export, oracle_signer
from gate_scan import render_batch
from kit import DEV, ROOT, Scorer, frames, pack, save
from refine import load_base, refiner
from t2m import Net, TextNet, stored_data, stored_encoder, stored_plan

GRID = ("1:0.7:6:z0.5", "1:1:6:z0.5", "1:0.5:6:z0.5", "1:0.7:6:true")  # gain : spread of the noise : steps : signer (z0.5 = count ** 0.5)


def load_refiner(c, name, text):
    st = torch.load(ROOT / "ckpt" / f"{c}_{name}.pt", weights_only=False, map_location=DEV)
    Net.extra, TextNet.state, TextNet.link = 2, st["args"].get("state", False), st["args"].get("link", False)
    net = refiner(TextNet if text else Net)(len(st["vocab"]), len(st["signers"]), st["args"]["d"], st["args"]["layers"], 0.0).to(DEV)
    net.load_state_dict(st["state"])
    return net.eval(), st


@torch.no_grad()
def refined(net, base, sigma, data, plans, totals, enc=None, texts=None, gain=1.0, tau=1.0, steps=6, who="share", seed=0, bs=64, cut=0.2, natural=False, still=True, centre=False, tau_hand=None):
    """natural: leave out the constant pose of lost hands (for pictures); still: a resting arm keeps the base's rest pose

    centre: the flow adds movement only, the mean posture of the clip stays that of the base
    tau_hand: another spread of the noise for the fingers
    """
    spread = torch.full((133,), float(tau), device=DEV)
    if tau_hand is not None:
        spread[30:120] = tau_hand
    V, out, order, gen = len(data.signers), [None] * len(plans), np.argsort(totals), torch.Generator(DEV).manual_seed(seed)
    for q in range(0, len(plans), bs):
        ids = order[q : q + bs]
        N, tx = [totals[i] for i in ids], enc([texts[i] for i in ids], [plans[i] for i in ids]) if enc else None
        mu, L, (g, gm, w, n) = render_batch([base], data, [plans[i] for i in ids], N, tx, True, gain, who, cut)
        s = torch.full((len(ids),), who if isinstance(who, int) else V, device=DEV)
        with torch.autocast("cuda", torch.bfloat16):
            if enc:
                net.text(*tx, n)
            h, _ = net.encode(g, gm, s, w)
            x = mu[..., :133] + spread * sigma * torch.randn((*mu.shape[:2], 133), device=DEV, generator=gen)
            ts = torch.linspace(0, 1, steps + 1, device=DEV)
            for i in range(steps):
                x1 = net(h, *L, s, x, mu, ts[i].expand(len(ids))).float()
                x = x + (ts[i + 1] - ts[i]) * (x1 - x) / (1 - ts[i]) if i < steps - 1 else x1
        if centre:
            m = L[3][..., None].float()
            x = x + ((mu[..., :133] - x) * m).sum(1, keepdim=True) / m.sum(1, keepdim=True)
        if still:
            down = early((mu[..., 133:135] > 0).float(), L[3])
            for a in (0, 1):
                x[..., ARM[a]] = torch.lerp(x[..., ARM[a]], mu[..., ARM[a]], down[..., a, None])
        if natural:
            y = [z[:k].cpu().numpy() for z, k in zip(x, N)]
        else:
            y = export(torch.cat((x, mu[..., 133:]), -1), N, cut)
        for i, z in zip(ids, y):
            out[i] = z
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("corpus")
    p.add_argument("name")
    p.add_argument("--text", action="store_true")
    p.add_argument("--plan", default="plan")
    p.add_argument("--grid", nargs="+", default=GRID)
    p.add_argument("--tag", default="", help="suffix of the output names")
    A = p.parse_args()
    net, st = load_refiner(A.corpus, A.name, A.text)
    base, sb = load_base(A.corpus, st["base"], A.text)
    net.mode, net.noplan = base.mode, base.noplan
    S, total, vt = Scorer(A.corpus), frames(A.corpus), pack(A.corpus, "val")["texts"]
    data = stored_data(A.corpus, S.fk, sb)
    plan = stored_plan(A.corpus, sb, data, vt, A.plan)
    enc = stored_encoder(A.corpus, sb, data) if A.text else None
    for z in A.grid:
        gain, tau, steps, who = z.split(":")

        def run(ids, k):
            return refined(net, base, st["sigma"], data, [plan[i] for i in ids], [total[i] for i in ids], enc, [vt[i] for i in ids], float(gain), float(tau), int(steps), k)

        y = oracle_signer(run, A.corpus, data) if who == "true" else run(list(range(len(plan))), None if who == "hidden" else float(who[1:]) if who[0] == "z" else who)
        tag = f"{A.name}{'' if A.plan == 'plan' else '_' + A.plan}_g{gain}_t{tau}_n{steps}_{who}{A.tag}"
        S(tag, y)
        save(f"{A.corpus}_{tag}", y)


if __name__ == "__main__":
    main()
