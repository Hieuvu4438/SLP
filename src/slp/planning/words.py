"""Content words of a sentence, in spoken order: a plan that needs no gloss, neither in training nor at test time.

Function words are removed by general lists, written without looking at any gloss. English and German words are stemmed
(nltk), Chinese is cut by jieba. The frames of the words come from the motion, as for signs (reader.py).
"""

from __future__ import annotations

import re
from functools import lru_cache

ENGLISH = set("""a an the is am are was were be been being 's 're 'm 've 'll 'd to of in on at for by as it its itself that this these those and or
so but if then than just really very actually basically kind sort there here some any such also well okay ok um uh oh now do does did done
doing have has had having will would can could shall should may might must get gets got gotten going gonna let lets us with from into onto
over up down out off about again because cause while where which who whom whose what when how why not no's s t re ve ll d m like little bit
way right thing things lot lots much more most each every all both own same too only even still them they their theirs he him his she her
hers we our ours your yours yourself my mine myself me""".split())
KEEP = {"not", "no", "never", "what", "when", "where", "why", "how", "who", "can", "right", "down", "up", "over", "out", "off", "more", "all", "little"}
GERMAN = set("""der die das den dem des ein eine einen einem einer eines und oder es ist sind war waren sei wird werden wurde wurden
worden geworden hat haben hatte hatten habe im in an am ans auf aus bei beim mit von vom zu zum zur für nach vor durch um sich wir sie
er ich uns ihnen ihr ihre ihren ihrem ihrer unser unsere dieser diese dieses diesen diesem jener welche welcher als wie wenn dass weil
da dabei dazu daher damit davon darauf daran darin denn so also ja man zwar jedoch sowie sowohl etwa etwas einige einigen paar selbst
schon mal eben halt sogar allerdings hin her heran herein hinein heraus los ab""".split())
CHINESE = set("的 了 着 吗 呢 吧 啊 呀 嘛 地 得 把 被 就 而 与 之 所 以 于 等 及 个 些 位 件 本 张 只 条 次 这个 那个 一个 一下 而且 并 并且 但 但是 因为 所以 如果 虽然 然后 还 也 都 又 再 才 却".split())


@lru_cache(None)
def stemmer(name: str):
    from nltk.stem import SnowballStemmer

    return SnowballStemmer(name)


@lru_cache(None)
def segmenter():
    try:
        import jieba
    except ImportError as e:
        raise ImportError("plan: words needs jieba for Chinese (pip install jieba)") from e
    jieba.setLogLevel(60)
    return jieba


def _english(text: str) -> list[tuple[str, int, int]]:
    s = text.lower().replace("\u2019", "'")
    at = list(range(len(s)))
    for pattern, new in ((r"n't\b", " not"), (r"'(s|re|m|ve|ll|d)\b", " ")):  # the rewritten text and where every character comes from
        t, k, last = "", [], 0
        for m in re.finditer(pattern, s):
            t, k = t + s[last : m.start()] + new, k + at[last : m.start()] + [at[m.start()]] * len(new)
            last = m.end()
        s, at = t + s[last:], k + at[last:]
    tokens = [m for m in re.finditer(r"[a-z]+|\d+", s) if m[0] not in ENGLISH or m[0] in KEEP]
    return [(stemmer("english").stem(m[0]), at[m.start()], at[m.end() - 1] + 1) for m in tokens]


def _german(text: str) -> list[tuple[str, int, int]]:
    return [(stemmer("german").stem(m[0]), *m.span()) for m in re.finditer(r"[a-zäöüß]+|\d+", text.lower()) if m[0] not in GERMAN]


def _chinese(text: str) -> list[tuple[str, int, int]]:
    out, at = [], 0
    for w in segmenter().lcut(text):
        if re.fullmatch(r"[\u4e00-\u9fff]+|[a-zA-Z0-9]+", w) and w not in CHINESE:
            out.append((w, at, at + len(w)))
        at += len(w)
    return out


RULES = dict(en_XX=_english, de_DE=_german, zh_CN=_chinese)


def content_spans(text: str, lang: str) -> list[tuple[str, int, int]]:
    """(word, first character, end) in spoken order; lang = language code of mBART; immediate repetitions are merged"""
    if lang not in RULES:
        raise ValueError(f"no content-word rule for {lang}")
    w = RULES[lang](text)
    return [q for k, q in enumerate(w) if k == 0 or q[0] != w[k - 1][0]]


def content_words(text: str, lang: str) -> list[str]:
    return [w for w, *_ in content_spans(text, lang)]

