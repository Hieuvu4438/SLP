"""Generate validation motion for one trained arm and score content and geometry.

usage: score_arm.py <corpus> <arm> [checkpoint]   (arm `free` is stored V23, `gt` the reference)
Clip lengths are those predicted by V23 for every arm, so no arm can gain from length.
"""

import json
import sys

import numpy as np
import torch
from common import OUT, bundle, forced_frames, load, save, split
from probes import measure
from recog import DEV, Reader, align, batched, decode, rates

from methods.chereme_anchor_flow.diagnostics import SOKE_METRICS
from methods.chereme_anchor_flow.geometry import KinemaSMPLX, extract_chereme_state
from slp.evaluation import evaluate


def states(fk, seqs, size=48):
    """Same output as probes.state, with FK on the GPU over concatenated clips."""
    out = []
    for s in range(0, len(seqs), size):
        part = [np.asarray(x, np.float32) for x in seqs[s : s + size]]
        x = np.concatenate(part)
        t = torch.as_tensor(x).to(DEV)[None]
        st = extract_chereme_state(*fk.forward_soke(t))
        body, lh, rh, lc, rc, rot = [st[k][0].cpu().numpy() for k in ("body", "lhand", "rhand", "lhand_c", "rhand_c", "palm_rot")]
        ok = (fk.unnormalize(t)[0, :, 30:120].reshape(-1, 2, 45).abs().amax(-1) >= 1e-5).cpu().numpy()
        full = (body, np.stack((lh, rh), 1), np.stack((lc, rc), 1), rot, ok, x[:, 120:])
        e = np.cumsum([0] + [len(q) for q in part])
        out += [tuple(f[a:b] for f in full) for a, b in zip(e[:-1], e[1:])]
    return out


def reader(path):
    d = torch.load(path, weights_only=False)
    net = Reader(81, len(d["vocab"]), d.get("width", 384)).to(DEV)
    net.load_state_dict(d["state"])
    return net.eval(), {g: k for k, g in enumerate(d["vocab"])}


@torch.no_grad()
def main(c, arm, ckpt=None):
    va = split(c)
    n = len(va.inputs)
    free = load(f"{c}_free")
    if ckpt:
        b = bundle(ckpt)
        with forced_frames(b, [len(free[i]) for i in range(n)]):
            save(f"{c}_{arm}", range(n), b.generate(va.inputs))
        t300, tr = load(f"{c}_train300"), split(c, "train")
        ids = list(t300)
        with forced_frames(b, [len(t300[i]) for i in ids]):
            save(f"{c}_{arm}_t300", ids, b.generate([tr.inputs[i] for i in ids]))
        del b
        torch.cuda.empty_cache()
    gt = [np.asarray(va.targets[i], np.float32) for i in range(n)]
    z = None if arm == "gt" else load(f"{c}_{arm}")
    p = gt if z is None else [z[i] for i in range(n)]
    res = dict(corpus=c, arm=arm, n=n, len_ratio=sum(map(len, p)) / sum(map(len, gt)))
    if arm != "gt":
        res.update({k: float(v) for k, v in evaluate(p, gt, [k for k in SOKE_METRICS if "_pa_" not in k and "accel" not in k]).items()})
    fk = KinemaSMPLX().cuda().eval()
    ft = batched(fk, p)
    freq = {}
    for x in split(c, "train").inputs:
        for g in x["gloss"].split():
            freq[g] = freq.get(g, 0) + 1
    hits = {}
    for tag in ("reader", "judge"):
        f = OUT / f"{c}_{tag}.pt"
        if not f.exists():
            continue
        net, ix = reader(f)
        ref = [[ix.get(g, -1) for g in x["gloss"].split()] for x in va.inputs]
        hyp = decode(net, ft)
        r = rates(hyp, ref, {ix[g]: k for g, k in freq.items() if g in ix})
        res.update({f"{tag}_{k}": float(v) for k, v in r.items()})
        hits[tag] = np.array([len(align(h, q)[1]) for h, q in zip(hyp, ref)])
    f = {"gt": None, "free": f"{c}_train300"}.get(arm, f"{c}_{arm}_t300")
    if f and (OUT / "pred" / f"{f}.npz").exists():  # sentences the reader never saw; the judge did, so reader only
        tr, q = split(c, "train"), load(f)
        net, ix = reader(OUT / f"{c}_reader.pt")
        r = rates(decode(net, batched(fk, list(q.values()))), [[ix.get(g, -1) for g in tr.inputs[i]["gloss"].split()] for i in q])
        res.update(train_recall=float(r["recall"]), train_wer=float(r["wer"]))
    hits["len"] = np.array([len(x["gloss"].split()) for x in va.inputs])
    if arm != "gt":
        o = [measure(x, y) for x, y in zip(states(fk, p), states(fk, gt))]
        for k in ("body", "hand", "body_step", "hand_step", "wrist", "so3", "tip", "elbow", "amp", "speed", "still"):
            v = [q[k] for q in o if k in q]
            if v:
                res["m_" + k] = float(np.mean(v))
                hits["m_" + k] = np.array(v)
    np.savez(OUT / f"score_{c}_{arm}.npz", **hits)
    with open(OUT / "arms.jsonl", "a") as f:
        f.write(json.dumps(res) + "\n")
    print({k: round(v, 3) if isinstance(v, float) else v for k, v in res.items()}, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
