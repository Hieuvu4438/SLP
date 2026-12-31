"""How much of a validation plan is already written in its sentence, in the same order? A name counts as written if it is a word of the sentence or the beginning of one. (CPU, validation)
usage: plan_is_sentence.py"""
import json
import os
import re
import unicodedata

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import kit
import numpy as np
from scipy.stats import kendalltau


def plain(t):
    return "".join(ch for ch in unicodedata.normalize("NFKD", t.lower().replace("ß", "ss")) if not unicodedata.combining(ch))


for c in ("phoenix", "csl", "how2sign"):
    va, plans = kit.split(c), json.load(open(f"outputs/caf_improve/plans/{c}.json"))["val"]
    inside, tau, whole, other = [], [], [], []
    texts = [plain(x["text"]) for x in va.inputs]
    for i, q in enumerate(plans):
        def places(text):
            if c == "csl":
                return [text.find(plain(g)) for g in q]
            words = re.findall(r"[^\W_]+", text)
            return [next((k for k, w in enumerate(words) if w.startswith(plain(g)[: max(3, len(g) - 1)])), -1) for g in q]
        if not q:
            continue
        p = places(texts[i])
        inside.append(np.mean([x >= 0 for x in p]))
        other.append(np.mean([x >= 0 for x in places(texts[(i + 7) % len(texts)])]))
        hit = [x for x in p if x >= 0]
        if len(set(hit)) >= 3:
            tau.append(kendalltau(range(len(hit)), hit)[0])
            whole.append(all(a <= b for a, b in zip(hit, hit[1:])))
    print(f"{c:9s} {len(inside)} plans; names written in the sentence {100 * np.mean(inside):.1f} % (in another sentence {100 * np.mean(other):.1f} %); order against the words tau {np.mean(tau):.3f}, plans entirely in word order {100 * np.mean(whole):.1f} % of {len(tau)}", flush=True)
