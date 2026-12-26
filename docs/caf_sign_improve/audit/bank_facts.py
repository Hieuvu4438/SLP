"""What is in the table of sign prototypes? From how many training clips and signers is an entry averaged, and how often does a
validation sentence use an entry of its own?   usage: bank_facts.py <corpus> ...   (CPU, plan files and training names only)"""

import json
import re
import sys
from collections import Counter, defaultdict

import numpy as np
import torch
import yaml

from methods.articulator_flow.plans import signers
from methods.articulator_flow.train import CORPORA, ROOT

LEAST = 5
for c in sys.argv[1:]:
    f = json.load(open(f"outputs/caf_improve/plans/{c}.json"))
    tr = torch.load(ROOT / f"v20/cache_caget/{c}/train.pt", map_location="cpu", weights_only=True)
    who = dict(zip(tr["names"], signers(c, tr["names"], yaml.safe_load(open(CORPORA[c][0]))["data"]["root"])))
    uses, clips, people = Counter(), defaultdict(set), defaultdict(set)
    for n, q in f["train"].items():
        for g, *_ in q:
            uses[g] += 1
            clips[g].add(n)
            people[g].add(who.get(n, "?"))
    own = {g for g in clips if len(clips[g]) >= LEAST}
    item = [g for q in f["val"] for g in q]
    seen = [g for g in item if g in own]
    k = np.array([len(clips[g]) for g in own])
    v = np.array([len(clips[g]) for g in seen])
    p = np.array([len(people[g]) for g in seen])
    text = set(tr["texts"])
    from common import split

    same = np.mean([q["text"] in text for q in split(c).inputs])
    print(f"{c}: {len(own)} entries (names in >= {LEAST} training clips) of {len(clips)} names; numbers in the table {len(own) * 6 * 128 / 1e6:.2f} M")
    print(f"   training clips behind an entry: least {k.min()}, median {np.median(k):.0f}; weighted by use in validation: 5 % {np.percentile(v, 5):.0f}, median {np.median(v):.0f}; signers median {np.median(p):.0f}")
    print(f"   validation: {len(item)} signs in the plans, {100 * len(seen) / len(item):.1f} % have an entry, the others start from the mean of all motion; sentences also in train {100 * same:.1f} %", flush=True)
