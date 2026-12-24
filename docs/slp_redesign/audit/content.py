"""Content words of a sentence, in spoken order: a sign plan that needs no gloss annotation.

Function words are removed by general lists (articles, auxiliaries, pronouns that carry case, particles), written without
looking at the glosses. English and German words are stemmed; Chinese is segmented by jieba.
usage: content.py <corpus> [n]     vocabulary statistics and examples
"""

import functools
import re
import sys

from h2s_words import KEEP, STOP
from h2s_words import S as STEM_EN
from kit import ROOT
from nltk.stem import SnowballStemmer

GERMAN = set("""der die das den dem des ein eine einen einem einer eines und oder es ist sind war waren sei wird werden wurde wurden
worden geworden hat haben hatte hatten habe im in an am ans auf aus bei beim mit von vom zu zum zur für nach vor durch um sich wir sie
er ich uns ihnen ihr ihre ihren ihrem ihrer unser unsere dieser diese dieses diesen diesem jener welche welcher als wie wenn dass weil
da dabei dazu daher damit davon darauf daran darin denn so also ja man zwar jedoch sowie sowohl etwa etwas einige einigen paar selbst
schon mal eben halt sogar allerdings hin her heran herein hinein heraus los ab""".split())
CHINESE = set("的 了 着 吗 呢 吧 啊 呀 嘛 地 得 把 被 就 而 与 之 所 以 于 等 及 个 些 位 件 本 张 只 条 次 这个 那个 一个 一下 而且 并 并且 但 但是 因为 所以 如果 虽然 然后 还 也 都 又 再 才 却".split())
STEM = SnowballStemmer("german")


def german(text):
    return [(STEM.stem(m[0]), *m.span()) for m in re.finditer(r"[a-zäöüß]+|\d+", text.lower()) if m[0] not in GERMAN]


def chinese(text):
    if str(ROOT / "pylib") not in sys.path:
        sys.path.append(str(ROOT / "pylib"))
    import jieba

    jieba.setLogLevel(60)
    out, at = [], 0
    for w in jieba.lcut(text):
        if re.fullmatch(r"[\u4e00-\u9fff]+|[a-zA-Z0-9]+", w) and w not in CHINESE:
            out.append((w, at, at + len(w)))
        at += len(w)
    return out


def english(text):
    s = text.lower().replace("\u2019", "'")
    at = list(range(len(s)))
    for pattern, new in ((r"n't\b", " not"), (r"'(s|re|m|ve|ll|d)\b", " ")):  # rewritten text and the place of every character
        t, k, last = "", [], 0
        for m in re.finditer(pattern, s):
            t, k = t + s[last : m.start()] + new, k + at[last : m.start()] + [at[m.start()]] * len(new)
            last = m.end()
        s, at = t + s[last:], k + at[last:]
    return [(STEM_EN.stem(m[0]), at[m.start()], at[m.end() - 1] + 1) for m in re.finditer(r"[a-z]+|\d+", s) if m[0] not in STOP or m[0] in KEEP]


@functools.cache
def spans(c, text):
    """content words with their first and end character; immediate repetitions are merged"""
    w = {"phoenix": german, "csl": chinese, "how2sign": english}[c](text)
    return [q for k, q in enumerate(w) if k == 0 or q[0] != w[k - 1][0]]


def content(c, text):
    return [w for w, *_ in spans(c, text)]


if __name__ == "__main__":
    import collections
    import random

    from kit import pack

    c = sys.argv[1]
    d, v = pack(c), pack(c, "val")
    W, V = [content(c, t) for t in d["texts"]], [content(c, t) for t in v["texts"]]
    n = collections.Counter(w for s in W for w in s)
    print(c, "types", len(n), "words per clip %.1f" % (sum(n.values()) / len(W)), "frames per word %.1f" % (len(d["X"]) / sum(n.values())))
    for k in (3, 5, 10):
        z = {w for w, q in n.items() if q >= k}
        print(k, "types", len(z), "train cover %.3f" % (sum(n[w] for w in z) / sum(n.values())), "val cover %.3f" % (sum(w in z for s in V for w in s) / sum(map(len, V))))
    print(n.most_common(60))
    for i in random.Random(0).sample(range(len(W)), int(sys.argv[2]) if len(sys.argv) > 2 else 8):
        print(" ", d["texts"][i], "->", " ".join(W[i]), "| gloss", " ".join(d["gloss"][i]) if d["gloss"] else "")
