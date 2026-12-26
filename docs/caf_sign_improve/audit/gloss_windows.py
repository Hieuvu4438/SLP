"""Diagnosis only: where would the signs lie if the names were the annotated glosses? Nothing here enters a model. (GPU, minutes)

A reader of motion learns the glosses of the training clips, then their known order is aligned to every clip, by the same code that
finds the signs of the gloss-free plans (slp.planning.reader).            usage: gloss_windows.py <corpus> [epochs=40]
Writes outputs/caf_improve/diagnosis/<corpus>_gloss_windows.json {clip: [[gloss, start, end], ...]}, borders as fractions of the clip.
"""

import json
import sys
import time
from collections import Counter
from pathlib import Path

import yaml

from slp.data.sign_smplx import load_sign_smplx_split
from slp.planning import features
from slp.planning.reader import align, train_reader

c, epochs = sys.argv[1], int(dict(a.split("=") for a in sys.argv[2:]).get("epochs", 40))
t0 = time.time()
tr = load_sign_smplx_split(yaml.safe_load(Path(f"configs/data/{c}_smplx.yaml").read_text()), "train")
gloss = [x["gloss"].split() for x in tr.inputs]
clips = features(tr.targets)
print(f"{c}: {len(clips)} clips, {sum(map(len, gloss))} glosses, features {time.time() - t0:.0f} s", flush=True)
count = Counter(g for q in gloss for g in q)
signs = sorted(g for g, k in count.items() if k >= 5)
index = {g: k + 1 for k, g in enumerate(signs)}
labels = [[index.get(g, len(signs) + 1) for g in q] for q in gloss]
net = train_reader(clips, labels, len(signs) + 1, epochs=epochs)
out = {}
for x, m, q, r in zip(tr.inputs, tr.targets, gloss, align(net, clips, labels), strict=True):
    w = [(g, a, b) for g, (_, a, b) in zip(q, r) if b - a >= 4]
    t = max(len(m) // 4 * 4, w[-1][2] if w else 0)
    out[x["name"]] = [[g, round(a / t, 4), round(b / t, 4)] for g, a, b in w]
Path("outputs/caf_improve/diagnosis").mkdir(exist_ok=True)
Path(f"outputs/caf_improve/diagnosis/{c}_gloss_windows.json").write_text(json.dumps(out, ensure_ascii=False))
print(f"found {sum(map(len, out.values()))} of {sum(map(len, gloss))}, {time.time() - t0:.0f} s", flush=True)
