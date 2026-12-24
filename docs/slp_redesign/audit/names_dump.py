"""Held-out reader outputs for tuning the self-made gloss without gloss: one reader is trained on two thirds of the
sentences with the names of selfgloss.py; its log-probabilities on clips of the last third are stored. (GPU)

usage: names_dump.py <corpus> <out name of selfgloss.py> [sentences=1500] [epochs=16]
writes /dev/shm/names_<corpus>_<name>.pt: lp (list of [T,K+1] half), sentence, clip ids, names, labels
"""

import collections
import json
import sys

import numpy as np
import torch
from kit import ROOT, pack
from word_align import features

from methods.plan_render_refine.signs import collate, train_reader


def main(c, name, sentences=1500, epochs=16):
    d = pack(c)
    pairs = json.loads((ROOT / "plan" / f"{c}_{name}_pairs.json").read_text())
    said = {t: g.split() for t, g in pairs}
    names = sorted({v for g in said.values() for v in g})
    row = {v: k + 1 for k, v in enumerate(names)}
    texts = sorted(said)
    fold = dict(zip(texts, np.random.default_rng(0).permutation(len(texts)) % 3))
    ft = features(c, "train", d)
    net = train_reader(ft, [[row[v] for v in said[t]] if t in said and fold[t] else [] for t in d["texts"]], len(names), epochs=epochs)
    groups = collections.defaultdict(list)
    for i, t in enumerate(d["texts"]):
        if t in said and not fold[t]:
            groups[t].append(i)
    use = [t for t in np.random.default_rng(1).permutation(sorted(groups))[:sentences]]
    ids, out = [i for t in use for i in groups[t]], []
    with torch.no_grad():
        for s in range(0, len(ids), 64):
            lp, n = net(*collate([ft[i] for i in ids[s : s + 64]]))
            out += [p[:k].half().cpu() for p, k in zip(lp, n.tolist())]
    torch.save(dict(lp=out, clips=ids, names=names, said=said, held=sorted(groups)), f"/dev/shm/names_{c}_{name}.pt")
    print("stored", len(out), "clips of", len(use), "sentences,", len(names), "names")


if __name__ == "__main__":
    k = dict(a.split("=") for a in sys.argv[3:])
    main(sys.argv[1], sys.argv[2], **{q: int(v) for q, v in k.items()})
