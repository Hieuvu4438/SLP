"""Sign plans without glosses: words, names found in the motion, the reader that finds the signs, the planner around them."""

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from slp.planning import SignPlanner, content_words, plan_kind
from slp.planning.evidence import evidence, more_often, place, signed_share
from slp.planning.names import RARE, nameless, resolve, write_names
from slp.planning.reader import SignReader, align, collate, sign_windows, stretch
from slp.planning.words import content_spans


def test_sign_windows_find_the_signs():
    lp = np.full((20, 4), np.log(0.02))
    lp[:, 0] = np.log(0.94)
    for k, t in ((2, 4), (1, 10), (3, 15)):
        lp[t - 1 : t + 2] = np.log(0.02)
        lp[t - 1 : t + 2, k] = np.log(0.94)
    w = sign_windows(lp, [2, 1, 3], 80)
    assert [a <= 4 * t + 2 < b for (a, b), t in zip(w, (4, 10, 15))] == [True] * 3
    assert all(q[1] == r[0] for q, r in zip(w, w[1:]))
    assert sign_windows(lp[:2], [2, 1, 3], 8) is None
    clips = [torch.randn(n, 81) for n in (40, 64)]
    for z, y in zip(align(SignReader(5), clips, [[1, 2], []]), ([1, 2], [])):
        assert [g for g, *_ in z] == y


def test_reader_batches():
    clips = [torch.randn(n, 3) for n in (20, 31, 7)]
    x, mask = collate(clips)
    assert x.shape == (3, 31, 3) and mask.sum(1).tolist() == [20, 31, 7] and all(torch.equal(a[: len(c)], c) for a, c in zip(x, clips))
    y = stretch(x, torch.tensor([20, 31, 7]), torch.tensor([25, 26, 16]))
    for a, c, m in zip(y, clips, (25, 26, 16)):
        assert torch.allclose(a[:m], F.interpolate(c.T[None], size=m, mode="linear", align_corners=True)[0].T, atol=1e-5)
        assert torch.equal(a[m:], c[-1:].expand(len(a) - m, 3))
    x, mask = collate(clips, np.random.default_rng(0))
    assert x.shape[:2] == mask.shape and mask.any(1).all() and mask[2].sum() == 16 and not x[~mask].any()


def test_content_words_are_a_plan_without_gloss():
    pytest.importorskip("nltk")
    assert content_words("und nun die wettervorhersage für morgen donnerstag den vierten april .", "de_DE") == ["nun", "wettervorhersag", "morg", "donnerstag", "viert", "april"]
    assert content_words("We don't want the ball to go down, down.", "en_XX") == ["not", "want", "ball", "go", "down"]
    assert content_words("der die das", "de_DE") == []
    with pytest.raises(ValueError):
        content_words("un texte", "fr_XX")
    for text, lang in (("Wir haben's: viel Regen im Süden.", "de_DE"), ("I don\u2019t think John's ball isn't there", "en_XX")):
        for w, a, b in content_spans(text, lang):
            assert w[0] == text.lower()[a] and b > a  # every word knows where it stands in the sentence


def test_chinese_content_words():
    pytest.importorskip("jieba")
    assert content_words("今天没吃早饭，我想去超市买点面包。", "zh_CN")[0] == "今天"
    assert not set("，。的了") & set(content_words("我把我的包落在宾馆房间里了。", "zh_CN"))


def artificial_corpus():
    """a sign is a bump on its own channel; "c" is always signed last, "the" is never signed, "large" is signed like "a" """
    rng, letters = np.random.default_rng(0), ["a", "b", "c", "d", "e", "f"]
    clips, texts, words, signed = [], [], [], []
    for k in range(240):
        p = [letters[j] for j in rng.choice(6, 3, replace=False)]
        q = sorted(p, key=lambda w: w == "c")
        x = 0.05 * torch.randn(72, 81)
        for i, w in enumerate(q):
            x[24 * i + 4 : 24 * i + 20, letters.index(w)] += 3.0
        said = ["large" if w == "a" and k % 4 == 0 else w for w in p] + ["the"] * (k % 2) + ["once"] * (k == 1)
        clips, texts, words, signed = [*clips, x], [*texts, f"{k} " + " ".join(said)], [*words, said], [*signed, q]
    return clips, texts, words, signed


def counting_reader(clips, labels, signs, **kw):
    """stands in for the trained network: every name listens to the channel that its clips share"""
    act, has = torch.stack([x[:, :8].amax(0) for x in clips]), torch.zeros(len(clips), signs)
    for i, q in enumerate(labels):
        has[i, [k - 1 for k in q]] = 1
    use = has.sum(1) > 0
    act, has = act[use], has[use]
    d = has.T @ act / has.sum(0).clamp_min(1)[:, None] - (1 - has).T @ act / (1 - has).sum(0).clamp_min(1)[:, None]
    gap, channel = d.max(1)

    def net(x, mask):
        z = torch.zeros(len(x), x.shape[1] // 4, signs + 1)
        z[..., 0] = 1
        z[..., 1:] = torch.where(gap > 1, 2 * x[:, 2::4][..., channel], torch.tensor(-3.0))
        return z.log_softmax(-1), mask.sum(1) // 4

    return net


def test_the_data_name_their_own_signs(monkeypatch):
    clips, texts, words, signed = artificial_corpus()
    monkeypatch.setattr("slp.planning.names.train_reader", counting_reader)
    vocab = sorted({w for s in words for w in s})
    states = {w: np.eye(len(vocab))[i] for i, w in enumerate(vocab)}
    says = []
    names, asks, rounds = write_names(clips, texts, words, states, folds=2, log=says.append)
    spoken = [[w for w in s if w not in ("the", "once")] for s in words]
    assert np.mean([a == b for a, b in zip(spoken, signed)]) < 0.7
    assert np.mean([a == b for a, b in zip(names, signed)]) > 0.95  # the order, the synonym and the silent word are found
    assert max(asks["large"], key=asks["large"].get) == "a" and "the" not in asks
    assert rounds == 1 and "after 2 rounds" in says[-1]  # the second round does not help and is not kept


def test_the_kind_of_plan_follows_from_the_data():
    assert plan_kind("auto", ["a", "a", "a", "b"]) == "self" and plan_kind("auto", ["a", "a", "b", "c"]) == "words"
    assert plan_kind("gloss", ["a", "b"]) == "gloss"


def test_nameless_signs_get_the_words_behind_them():
    asks = {"big": {"large": 0.8, RARE: 0.1}, "zebra": {RARE: 0.6, "horse": 0.2}, "dog": {"dog": 0.9}}
    assert nameless(["big", "zebra", "dog", "quagga"], asks) == ["zebra", "quagga"]  # one word has never been seen
    assert resolve(["large", RARE, RARE, RARE], ["big", "zebra", "dog", "quagga"], asks) == ["large", "zebra", "quagga"]


def test_a_sign_planner_of_words_finds_them_in_the_clips(monkeypatch, tmp_path):
    pytest.importorskip("nltk")
    clips, texts, _, signed = artificial_corpus()
    monkeypatch.setattr("slp.planning.sign_planner.train_reader", counting_reader)
    monkeypatch.setattr("slp.planning.sign_planner.content_words", lambda t, lang: [w for w in t.split()[1:] if w not in ("the", "once", "large")])
    p = SignPlanner("en_XX", "cpu", log=lambda _: None).fit(texts, clips)
    assert p.kind == "words" and not p.unseen and p([texts[1]]) == [[w for w in texts[1].split()[1:] if w not in ("the", "once", "large")]]
    q = p.training_plans([str(i) for i in range(len(clips))], [len(x) for x in clips])["train"]
    k = next(i for i, (t, s) in enumerate(zip(texts, signed)) if [w for w in t.split()[1:] if w in s] == s and len(q[str(i)]) == 3)  # spoken as signed
    assert [g for g, *_ in q[str(k)]] == signed[k] and all(abs((a + e) / 2 - (24 * i + 12) / 72) < 0.1 for i, (_, a, e) in enumerate(q[str(k)]))
    p.save(tmp_path)
    assert SignPlanner.load(tmp_path, "cpu")([texts[1]]) == p([texts[1]])


def test_a_sign_planner_learns_names_and_plans_every_sentence_unseen(monkeypatch):
    clips, texts, words, signed = artificial_corpus()
    half = len(clips) // 2
    clips, texts, words, signed = (2 * v[:half] for v in (clips, texts, words, signed))  # every sentence was signed twice
    said = dict(zip(texts, words))
    vocab = sorted({w for s in words for w in s})

    class States:
        def __init__(self, *_):
            pass

        def vectors(self, _):
            return {w: np.eye(len(vocab))[i] for i, w in enumerate(vocab)}

    def fake_cross_fit(name, lang, signs, pairs, folds, device, log, **kw):
        assert len(pairs) == half  # one plan per sentence
        return ["network"], {t: (list(g), [1.0] * len(g)) for t, g in pairs}

    for name, new in (("train_reader", counting_reader), ("content_words", lambda t, lang: said[t]), ("Sentences", States), ("cross_fit", fake_cross_fit), ("plan", lambda nets, texts: [([RARE, "a"], [1.0, 1.0]) for _ in texts])):
        monkeypatch.setattr(f"slp.planning.sign_planner.{name}", new)
    monkeypatch.setattr("slp.planning.names.train_reader", counting_reader)
    p = SignPlanner("en_XX", "cpu", discover=dict(folds=2), log=lambda _: None).fit(texts, clips)
    assert p.kind == "self" and len(p.unseen) == half
    assert np.mean([p.unseen[t] == s for t, s in zip(texts[:half], signed)]) > 0.95  # the signs, in the order of the motion
    assert p([texts[1]]) == [["the", "a"]]  # a sign without a name = the first word of the sentence that has none


def test_moments_of_words_are_kept_apart_and_in_order():
    fit = np.zeros((3, 12))
    fit[0, 2], fit[1, [2, 6]], fit[2, 10] = 5, (5, 3), 5  # the first two words want the same moment, the second also likes another
    assert place(fit) == [2, 6, 10]
    assert place(fit[:1]) == [2]
    assert place(fit[[2, 0]])[1] >= place(fit[[2, 0]])[0]  # never against the order of the sentence


def test_share_of_signed_words():
    rng = np.random.default_rng(0)
    other = rng.normal(size=20000)
    own = np.r_[rng.normal(size=6000), rng.normal(5, 1, size=14000)]  # 30 % have no sign
    assert abs(signed_share(own, other) - 0.7) < 0.02 and signed_share(other, other) == 0
    assert more_often(own, other) > 0.8 and abs(more_often(other, other) - 0.5) < 1e-9 and more_often(np.array([2.0]), np.array([1.0, 2.0, 3.0])) == 0.5


def test_words_that_are_never_signed_have_no_evidence():
    clips, _, words, signed = artificial_corpus()
    vocab = sorted({w for s in words for w in s})
    vectors = {w: np.eye(len(vocab), dtype=np.float32)[i] for i, w in enumerate(vocab) if w != "f"}  # one word without a vector
    groups = [str(i // 2) for i in range(len(clips))]
    says = []
    z, share = evidence(clips, words, groups, vectors, folds=2, steps=100, batch=48, log=says.append)
    assert [len(q) for q in z] == [len(q) for q in words] and sum("part" in s for s in says) == 2
    of = lambda w: np.mean([v for q, s in zip(z, words) for v, g in zip(q, s) if g == w])  # noqa: E731
    assert of("the") < 0.5 and all(of(w) > 2 for w in "abdef"), {w: round(of(w), 2) for w in vocab}
    assert 0.7 < share < 1  # 'the' is a seventh of all words
