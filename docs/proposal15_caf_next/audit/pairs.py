"""Inventory of same-sentence groups and natural one-word minimal pairs (texts only)."""

import collections
import json
import re
import sys
from pathlib import Path

import yaml

from methods.chereme_anchor_flow.train import CORPORA
from slp.data.sign_smplx import load_sign_smplx_split


def units(item):
    t = item["text"].strip()
    if item["src"] == "csl":
        # CSL-Daily text is unsegmented Chinese, characters are the unit
        return [c for c in t if not re.match(r"[\s。，？！,.?!、]", c)]
    return re.findall(r"[\w']+", t.lower())


def one_slot(a, b, max_span):
    """Common prefix + suffix, remaining middle spans both 1..max_span units."""
    i = 0
    while i < min(len(a), len(b)) and a[i] == b[i]:
        i += 1
    j = 0
    while j < min(len(a), len(b)) - i and a[-1 - j] == b[-1 - j]:
        j += 1
    ma, mb = a[i : len(a) - j], b[i : len(b) - j]
    ok = 1 <= len(ma) <= max_span and 1 <= len(mb) <= max_span and i + j >= 4
    return ok, i, j


def find(corpus, split, max_span):
    cfg = yaml.safe_load(Path(CORPORA[corpus][0]).read_text())
    sp = load_sign_smplx_split(cfg, split)
    groups = collections.defaultdict(list)
    for k, x in enumerate(sp.inputs):
        groups[tuple(units(x))].append(k)
    size = collections.Counter(len(v) for v in groups.values())
    # Bucket by masked prefix or suffix so the search stays linear
    pairs = []
    keys = list(groups)
    bucket = collections.defaultdict(list)
    for n, u in enumerate(keys):
        if len(u) >= 5:
            for i in range(len(u)):
                for s in range(1, max_span + 1):
                    if i + s <= len(u):
                        bucket[(u[:i], u[i + s :])].append(n)
    seen = set()
    for ids in bucket.values():
        for p in range(len(ids)):
            for q in range(p + 1, len(ids)):
                a, b = sorted((ids[p], ids[q]))
                if a != b and (a, b) not in seen:
                    seen.add((a, b))
                    ok, i, j = one_slot(keys[a], keys[b], max_span)
                    if ok:
                        pairs.append((groups[keys[a]], groups[keys[b]], i, j, len(keys[a]), len(keys[b])))
    return sp, size, pairs


if __name__ == "__main__":
    out = {}
    for corpus in ("phoenix", "csl", "how2sign"):
        for split in ("val", "train"):
            sp, size, pairs = find(corpus, split, 2)
            print(corpus, split, len(sp.inputs), "group sizes", sorted(size.items())[:12], "minimal pairs", len(pairs))
            for p in pairs[:4]:
                print("   ", sp.inputs[p[0][0]]["text"], "|", sp.inputs[p[1][0]]["text"])
            out[f"{corpus}_{split}"] = pairs
    Path(sys.argv[1]).write_text(json.dumps(out))
