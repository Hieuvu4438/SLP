"""PHOENIX: same signs, seen sentence versus new sentence. (CPU)

The segment classifier is refitted without any clip whose text occurs in the 300 generated train
sentences. Rows are matched on gloss training frequency, so a gap between `train` and `val` is a
gap between recalling a sentence and composing known signs into a new one.
"""

import collections

import numpy as np
import pandas as pd
import torch
from common import OUT, load, split
from critical import build
from signs import ARCHIVE, _fast_dtw_path, cost, cut, fit, spans, tracks
from configs.experiments.morae_slp.audit_rwth_gloss_alignment import alignments


def main():
    seg = build()
    tr = split("phoenix", "train")
    v, s2 = load("phoenix_train300"), load("phoenix_s2train300")
    ban = {tr.inputs[i]["text"] for i in v}
    fitset = [r for r in seg["train"] if tr.inputs[r[2]]["text"] not in ban]
    n = collections.Counter(g for g, *_ in fitset)
    gl = sorted(g for g, k in n.items() if k >= 12)
    ix = {g: k for k, g in enumerate(gl)}
    x = np.stack([r[3] for r in fitset if r[0] in ix])
    y = np.array([ix[r[0]] for r in fitset if r[0] in ix])
    nets = [fit(x, y, len(gl), seed) for seed in range(3)]
    lab, fr = alignments(ARCHIVE, "train")
    sp = {i: r for i, r in spans(tr, "train", lab, fr).items() if i in v}
    gt = dict(zip(sp, tracks([tr.targets[i] for i in sp])))
    arms = {"val gt": seg["val"], "val v23": seg["v23"], "val stage2": seg["stage2"],
            "train gt": [r for r in seg["train"] if r[2] in v]}
    for tag, p in (("train v23", v), ("train stage2", s2)):
        q = dict(zip(sp, tracks([p[i] for i in sp])))
        rows = []
        for i in sp:
            a, r = _fast_dtw_path(cost(q[i][0], gt[i][0]))
            for g, lo, hi in sp[i]:
                m = (r >= lo) & (r < hi)
                rows.append((g, "", i, cut(q[i][1], int(a[m].min()), int(a[m].max()) + 1)))
        arms[tag] = rows
    out = []
    for tag, rows in arms.items():
        rows = [r for r in rows if r[0] in ix]
        z = torch.as_tensor(np.stack([r[3] for r in rows]))
        with torch.no_grad():
            p = sum(m(z).softmax(-1) for m in nets).numpy()
        t = np.array([ix[r[0]] for r in rows])
        rank = (p > p[np.arange(len(t)), t][:, None]).sum(1)
        out.append(pd.DataFrame(dict(arm=tag, clip=[r[2] for r in rows], gloss=[r[0] for r in rows], freq=[n[r[0]] for r in rows], top1=100 * (rank == 0), top5=100 * (rank < 5))))
    d = pd.concat(out)
    d.to_csv(OUT / "phoenix_compose.csv", index=False)
    d["bin"] = pd.cut(d.freq, [0, 50, 200, 10**6], labels=["<=50", "51-200", ">200"])
    print(d.groupby("arm").agg(n=("top1", "size"), top1=("top1", "mean"), top5=("top5", "mean")).round(1).to_string())
    print(d.pivot_table(index="arm", columns="bin", values="top1", observed=True).round(1).to_string())
    rng = np.random.default_rng(0)
    for a, b in (("train v23", "val v23"), ("train stage2", "val stage2")):
        # weight train tokens to the validation gloss distribution
        w = d[d.arm == b].gloss.value_counts()
        def score(q, w):
            m = q.groupby("gloss").top1.mean()
            k = m.index.intersection(w.index)
            return (m[k] * w[k]).sum() / w[k].sum(), k
        qa, qb = d[d.arm == a], d[d.arm == b]
        k = qa.gloss.unique()
        ws = w[w.index.isin(k)]
        ga, gb = {c: x for c, x in qa.groupby("clip")}, {c: x for c, x in qb.groupby("clip")}
        ds = []
        for _ in range(300):
            ra = pd.concat([ga[c] for c in rng.choice(list(ga), len(ga))]); rb = pd.concat([gb[c] for c in rng.choice(list(gb), len(gb))])
            ds.append(score(ra, ws)[0] - score(rb[rb.gloss.isin(k)], ws)[0])
        print(a, "-", b, "gloss-matched top1:", round(score(qa, ws)[0], 1), round(score(qb[qb.gloss.isin(k)], ws)[0], 1), "diff 95% CI", np.quantile(ds, [0.025, 0.975]).round(1))


if __name__ == "__main__":
    main()
