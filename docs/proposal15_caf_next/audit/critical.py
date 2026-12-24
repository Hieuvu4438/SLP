"""PHOENIX: which articulators does each sign constrain, and does V23 respect them? (CPU)

Criticality of articulator a for sign g is 1 - within-sign variance / overall variance, from
ground-truth TRAIN segments. Lexical gain is the regression slope of the produced sign mean on the
true sign mean, both measured from the global mean: 1 = full sign-specific displacement,
0 = every sign rendered as the average pose.
"""

import collections
import gzip
import pickle
import sys

import numpy as np
import pandas as pd
import torch
from common import OUT, load, split
from scipy.stats import spearmanr
from signs import ARCHIVE, _fast_dtw_path, cost, cut, spans, tracks
from configs.experiments.morae_slp.audit_rwth_gloss_alignment import alignments

ART = {
    "place_L": slice(0, 3), "place_R": slice(3, 6), "rot_L": slice(6, 12), "rot_R": slice(12, 18),
    "shape_L": slice(18, 33), "shape_R": slice(33, 48),
}


def signer_of(part):
    rows = pickle.load(gzip.open(f"data/processed/madis/Phoenix_2014T/phoenix14t.{part}", "rb"))
    return {r["name"]: r["signer"] for r in rows}


def build():
    f = OUT / "phoenix_segments.pt"
    if f.exists():
        return torch.load(f, weights_only=False)
    out = {}
    tr, va = split("phoenix", "train"), split("phoenix")
    lab, fr = alignments(ARCHIVE, "train")
    s = spans(tr, "train", lab, fr)
    who = signer_of("train")
    t = dict(zip(s, tracks([tr.targets[i] for i in s])))
    out["train"] = [(g, who[tr.inputs[i]["name"]], i, cut(t[i][1], lo, hi)) for i in s for g, lo, hi in s[i]]
    lab, fr = alignments(ARCHIVE, "dev")
    s = spans(va, "dev", lab, fr)
    who = signer_of("dev")
    gt = dict(zip(s, tracks([va.targets[i] for i in s])))
    out["val"] = [(g, who[va.inputs[i]["name"]], i, cut(gt[i][1], lo, hi)) for i in s for g, lo, hi in s[i]]
    for tag, src in (("v23", "phoenix_free"), ("codec", "phoenix_codec"), ("stage2", "phoenix_s2draw0"), ("one_step", "phoenix_ode1")):
        p = load(src)
        have = [i for i in s if i in p]
        q = dict(zip(have, tracks([p[i] for i in have])))
        rows = []
        for i in have:
            a, r = _fast_dtw_path(cost(q[i][0], gt[i][0])) if tag != "codec" else (np.arange(len(gt[i][0])),) * 2
            for g, lo, hi in s[i]:
                m = (r >= lo) & (r < hi)
                rows.append((g, who[va.inputs[i]["name"]], i, cut(q[i][1], int(a[m].min()), int(a[m].max()) + 1)))
        out[tag] = rows
    torch.save(out, f)
    return out


def stats(rows, keep):
    d = collections.defaultdict(list)
    for g, _, _, x in rows:
        if g in keep:
            d[g].append(x)
    return {g: np.stack(v) for g, v in d.items()}


def main():
    seg = build()
    tr = seg["train"]
    n = collections.Counter(g for g, *_ in tr)
    keep = {g for g, k in n.items() if k >= 12}
    d = stats(tr, keep)
    allx = np.concatenate(list(d.values()))
    mu, total = allx.mean(0), {a: allx[..., s].var(0).sum(-1).mean() for a, s in ART.items()}
    # Pool within-sign variance with the corpus average (weight 10) so that rare signs stay stable
    pooled = {a: np.average([v[..., s].var(0, ddof=1).sum(-1).mean() for v in d.values()], weights=[len(v) for v in d.values()]) for a, s in ART.items()}

    def crit(rows):
        e = stats(rows, keep)
        return {g: {a: 1 - v[..., s].var(0, ddof=1).sum(-1).mean() / total[a] for a, s in ART.items()} for g, v in e.items() if len(v) >= 10}

    full = pd.DataFrame(crit(tr)).T
    print("classes", len(keep), "criticality per articulator (mean, sd, p10, p90 over signs)")
    print(pd.DataFrame(dict(mean=full.mean(), sd=full.std(), p10=full.quantile(0.1), p90=full.quantile(0.9))).round(3).to_string())
    print("argmax articulator share", full.idxmax(1).value_counts(normalize=True).round(3).to_dict())
    # Reliability across disjoint signer groups
    signers = sorted({s for _, s, _, _ in tr})
    size = collections.Counter(s for _, s, _, _ in tr)
    rel = []
    rng = np.random.default_rng(0)
    for _ in range(50):
        p = list(rng.permutation(signers))
        a, b = set(), set()
        for s in sorted(p, key=lambda s: -size[s] * rng.uniform(0.5, 1.5)):
            (a if sum(size[k] for k in a) <= sum(size[k] for k in b) else b).add(s)
        x, y = (pd.DataFrame(crit([r for r in tr if r[1] in q])).T for q in (a, b))
        j = x.index.intersection(y.index)
        x, y = x.loc[j], y.loc[j]
        # Relative profile inside each sign, removes overall "well aligned" versus "badly aligned" signs
        xr, yr = x.sub(x.mean(1), axis=0), y.sub(y.mean(1), axis=0)
        rel.append({**{k: spearmanr(x[k], y[k])[0] for k in ART}, "profile": spearmanr(xr.values.ravel() - np.tile(xr.mean().values, len(xr)), yr.values.ravel() - np.tile(yr.mean().values, len(yr)))[0], "n": len(j)})
    print("\ncross-signer split reliability of criticality (Spearman over signs)")
    print(pd.DataFrame(rel).agg(["mean", "std"]).round(3).to_string())
    print("\nexamples, profile relative to the articulator average")
    pr = full - full.mean()
    for a in ("place_R", "rot_R", "shape_R", "shape_L"):
        o = (pr[a] - pr.drop(columns=a).mean(1)).sort_values(ascending=False)
        print(a, [f"{g} ({n[g]})" for g in o.index[:8]])

    # Does a metric that follows within-sign agreement identify signs better than centimetres?
    glosses = sorted(keep)
    mean = np.stack([d[g].mean(0) for g in glosses])
    ix = {g: k for k, g in enumerate(glosses)}
    weight = {
        # metres-like: undo the feature scaling so each point counts in cm, as in DTW-JPE
        "euclid_cm": np.tile(np.concatenate([[12.0] * 6, [0.0] * 12, [3.0] * 30]) ** 2, (len(glosses), 1)),
        "euclid_scaled": np.ones((len(glosses), 48)),
    }
    fisher, own = np.zeros((len(glosses), 48)), np.zeros((len(glosses), 48))
    for a, s in ART.items():
        fisher[:, s] = 1 / pooled[a]
        for g in glosses:
            v = d[g]
            w = (len(v) * v[..., s].var(0, ddof=1).sum(-1).mean() + 10 * pooled[a]) / (len(v) + 10)
            own[ix[g], s] = 1 / w
    weight["agreement_global"], weight["agreement_per_sign"] = fisher, own
    dims = np.concatenate([[s.stop - s.start] * (s.stop - s.start) for s in ART.values()])

    def ranks(rows, w, log=False):
        r = []
        for g, _, _, x in rows:
            if g in ix:
                e = ((x[None] - mean) ** 2).mean(1)
                z = (e * w).sum(1)
                if log:  # Gaussian normaliser, needed when the metric differs between signs
                    z = z - np.log(w).sum(1) / dims.mean()
                r.append((z < z[ix[g]]).sum())
        return np.array(r)

    print("\nnearest sign mean on validation segments (top-1 / top-5 %)")
    for name, w in weight.items():
        line = {}
        for tag in ("val", "v23", "stage2", "one_step"):
            r = ranks(seg[tag], w, name == "agreement_per_sign")
            line[tag] = f"{100 * (r == 0).mean():.1f}/{100 * (r < 5).mean():.1f}"
        print(name, line)

    print("\nlexical gain by articulator, all signs with >=2 validation tokens")
    rows = []
    sub = {i for _, _, i, _ in seg["codec"]}
    for tag in ("val", "v23", "val_sub", "codec", "v23_sub", "one_step", "stage2"):
        src = seg[tag.replace("_sub", "")]
        src = [r for r in src if r[2] in sub] if tag not in ("val", "v23") else src
        for lo, hi in ((0, 10**9), (0, 60), (60, 250), (250, 10**9)):
            e = stats([r for r in src if lo <= n[r[0]] < hi], keep)
            o = {}
            for a, s in ART.items():
                num = sum(len(v) * ((v.mean(0) - mu)[:, s] * (mean[ix[g]] - mu)[:, s]).sum() for g, v in e.items())
                den = sum(len(v) * ((mean[ix[g]] - mu)[:, s] ** 2).sum() for g, v in e.items())
                o[a] = num / den
            rows.append(dict(arm=tag, train_count=f"{lo}-{hi if hi < 10**9 else 'inf'}", tokens=sum(map(len, e.values())), **o))
    print(pd.DataFrame(rows).round(2).to_string())

    print("\nsquared error to the train sign mean over within-sign variance, by criticality tercile")
    rows = []
    for a, s in ART.items():
        q = pd.qcut(full[a], 3, labels=["free", "mid", "critical"])
        for lv in ("free", "mid", "critical"):
            o = dict(articulator=a, level=lv)
            for tag in ("val", "v23"):
                z = [((x - mean[ix[g]])[:, s] ** 2).sum(-1).mean() / d[g][..., s].var(0, ddof=1).sum(-1).mean() for g, _, _, x in seg[tag] if g in q.index and q[g] == lv]
                o[tag], o["n"] = np.mean(z), len(z)
            o["excess"] = o["v23"] / o["val"]
            rows.append(o)
    print(pd.DataFrame(rows).round(2).to_string())
    full.to_csv(OUT / "phoenix_criticality.csv")


if __name__ == "__main__":
    main()
