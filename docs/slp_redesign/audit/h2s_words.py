"""How2Sign has no gloss: content words of the sentence, stemmed, in English order, stand in for it.

A public LLM-written pseudo-gloss for the same corpus copies 87% of its items from the sentence and keeps the English
order for 95.7% of word pairs, so a fixed rule loses little and needs no outside model.
"""

import re

from nltk.stem import SnowballStemmer

STOP = set("""a an the is am are was were be been being 's 're 'm 've 'll 'd to of in on at for by as it its itself that this these those and or
so but if then than just really very actually basically kind sort there here some any such also well okay ok um uh oh now do does did done
doing have has had having will would can could shall should may might must get gets got gotten going gonna let lets us with from into onto
over up down out off about again because cause while where which who whom whose what when how why not no's s t re ve ll d m like little bit
way right thing things lot lots much more most each every all both own same too only even still them they their theirs he him his she her
hers we our ours your yours yourself my mine myself me""".split())
KEEP = {"not", "no", "never", "what", "when", "where", "why", "how", "who", "can", "right", "down", "up", "over", "out", "off", "more", "all", "little"}
S = SnowballStemmer("english")


def words(text):
    t = re.sub(r"n't\b", " not", text.lower().replace("\u2019", "'"))
    t = re.findall(r"[a-z]+|\d+", re.sub(r"'(s|re|m|ve|ll|d)\b", " ", t))
    out = []
    for w in t:
        if w in STOP and w not in KEEP:
            continue
        w = S.stem(w)
        if not out or out[-1] != w:
            out.append(w)
    return out


if __name__ == "__main__":
    import collections
    import sys

    import torch

    d = torch.load("outputs/slp_redesign/cache/how2sign_train.pt", weights_only=False, mmap=True)
    v = torch.load("outputs/slp_redesign/cache/how2sign_val.pt", weights_only=False, mmap=True)
    c = collections.Counter(w for s in d["texts"] for w in words(s))
    n = [len(words(s)) for s in d["texts"]]
    print("types", len(c), "tokens", sum(c.values()), "per clip", sum(n) / len(n), "empty", sum(k == 0 for k in n))
    for k in (5, 10, 20, 50):
        z = {w for w, q in c.items() if q >= k}
        print(k, len(z), "train cover %.3f" % (sum(q for w, q in c.items() if w in z) / sum(c.values())), "val cover %.3f" % (sum(w in z for s in v["texts"] for w in words(s)) / sum(len(words(s)) for s in v["texts"])))
    print(c.most_common(80))
    for s in d["texts"][: int(sys.argv[1]) if len(sys.argv) > 1 else 6]:
        print(s, "->", words(s))
