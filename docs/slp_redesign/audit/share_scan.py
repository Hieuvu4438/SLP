"""Weights of the training signers in the text-only average: count ** z, z = 1 (share of clips) ... 0 (all equal).

In How2Sign two signers hold 86% of the training clips and half of the validation clips. (validation split)
usage: share_scan.py <corpus> <checkpoint> [--text] [--gain 1] [--z 0.5] [--plan <name>]
"""

import argparse

from g2m4 import export
from gate_scan import render
from kit import DEV, Scorer, frames, pack, save
from refine import load_base
from t2m import stored_data, stored_encoder, stored_plan

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("corpus")
    p.add_argument("name")
    p.add_argument("--text", action="store_true")
    p.add_argument("--gain", type=float, default=1.0)
    p.add_argument("--z", default="1,0.75,0.5,0.25,0")
    p.add_argument("--plan", default="plan", help="another plan file than the one the checkpoint was trained with")
    A = p.parse_args()
    net, st = load_base(A.corpus, A.name, A.text)
    S, total, vt = Scorer(A.corpus), frames(A.corpus), pack(A.corpus, "val")["texts"]
    data = stored_data(A.corpus, S.fk, st)
    plan = stored_plan(A.corpus, st, data, vt, A.plan)
    enc = stored_encoder(A.corpus, st, data) if hasattr(net, "text") else None
    for z in map(float, A.z.split(",")):
        X = render(net, data, plan, total, enc, vt, not net.noplan, A.gain, who=z)
        y = [export(x[None].to(DEV), [len(x)], 0.2)[0] for x in X]
        tag = f"{A.name}_g{A.gain:g}_z{z:g}" + (f"_{A.plan}" if A.plan != "plan" else "")
        S(tag, y)
        save(f"{A.corpus}_{tag}", y)
