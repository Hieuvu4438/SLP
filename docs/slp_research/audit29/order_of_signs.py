"""Two facts for a clock learnt from the words alone: does the number of signs in a plan tell more than the sentence length, and do signs come in the order of the words? (CPU; training and validation sentences of How2Sign)
usage: order_of_signs.py"""
import json
import os
import re

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import kit
import numpy as np
from scipy.stats import kendalltau

s = json.load(open("outputs/caf_improve/plans/how2sign.json"))
va = kit.split("how2sign")


def r(a, b):
    return round(float(np.corrcoef(a, b)[0, 1]), 3)


n, w = np.array([len(v) for v in s["val"]], float), np.array([len(x["text"].split()) for x in va.inputs], float)
T = np.array([len(t) for t in va.targets], float)
A = np.stack([w, np.ones_like(w)], 1)
f = lambda y: y - A @ np.linalg.lstsq(A, y, rcond=None)[0]  # noqa: E731
print("validation: signs~words", r(n, w), " signs~true length", r(n, T), " words~true length", r(w, T), " signs~true length beyond the word count", r(f(n), f(T)), flush=True)

tr = kit.split("how2sign", "train")
text = {x["name"]: re.findall(r"[a-z']+", x["text"].lower()) for x in tr.inputs}
rng = np.random.default_rng(0)
tau, chance, share, same = [], [], [], 0
for k, q in s["train"].items():
    words = text.get(k)
    if not words:
        continue
    at = {g: i for i, g in enumerate(words) if words.count(g) == 1}
    names = [x[0].lower() for x in q]
    hit = [at[g] for g in names if g in at and names.count(g) == 1]
    share.append(len(hit) / max(len(names), 1))
    if len(hit) >= 4:
        tau.append(kendalltau(range(len(hit)), hit)[0])
        chance.append(kendalltau(range(len(hit)), rng.permutation(hit))[0])
print(f"training: {len(tau)} clips with at least 4 signs whose name is a word used once; share of signs matched {np.mean(share):.2f}")
print(f"order of signs against order of words, tau mean {np.mean(tau):.3f}, median {np.median(tau):.3f}, clips in the very same order {np.mean(np.array(tau) > 0.999):.2f}; shuffled {np.mean(chance):.3f}", flush=True)
