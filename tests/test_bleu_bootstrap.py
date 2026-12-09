"""Unit tests for the shared back-translation BLEU helpers in slp.evaluation.metrics."""

import math
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from slp.evaluation import metrics


class WhitespaceBLEU:
    """Minimal sacrebleu-compatible BLEU (whitespace tokens, no smoothing beyond add-epsilon)."""

    smooth_method, smooth_value = "floor", .1

    def __init__(self, tokenize=None, effective_order=False):
        self.effective_order = effective_order

    @staticmethod
    def _ngrams(tokens, n):
        return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))

    def sentence_score(self, hypothesis, references):
        hyp, ref = hypothesis.split(), references[0].split()
        counts = [sum((self._ngrams(hyp, n) & self._ngrams(ref, n)).values()) for n in range(1, 5)]
        totals = [max(0, len(hyp) - n + 1) for n in range(1, 5)]
        return SimpleNamespace(sys_len=len(hyp), ref_len=len(ref), counts=counts, totals=totals)

    def compute_bleu(self, correct, total, sys_len, ref_len, **_):
        logs = [math.log(max(c, self.smooth_value) / max(t, 1)) for c, t in zip(correct, total)]
        bp = 1. if sys_len > ref_len else math.exp(1 - ref_len / max(sys_len, 1))
        return SimpleNamespace(score=100 * bp * math.exp(sum(logs) / 4))


REFS = ["the cat sat on the mat today", "a dog ran in the park quickly", "we sign every word",
        "rain falls on the green hill", "my hands move fast and slow", "they meet at noon again"]


def _rows(hyps):
    return [{"hypothesis": h, "reference": r} for h, r in zip(hyps, REFS, strict=True)]


def test_corpus_bleu_sums_sentence_statistics_not_sentence_scores():
    bleu = WhitespaceBLEU()
    hyps = ["the cat sat on a mat", "a dog ran", "we sign every word", "rain", "my hands", "x"]
    stats = np.asarray([metrics.bleu_stats(bleu, h, r) for h, r in zip(hyps, REFS)])
    corpus = metrics.corpus_bleu_from_stats(bleu, stats.sum(0))
    sums = stats.sum(0)
    expect = bleu.compute_bleu(sums[2:6], sums[6:], sums[0], sums[1]).score
    assert stats.shape == (6, 10) and corpus == pytest.approx(expect)
    sentence_mean = np.mean([metrics.corpus_bleu_from_stats(bleu, s) for s in stats])
    assert corpus != pytest.approx(sentence_mean)


def test_paired_corpus_bleu_bootstrap_signs_and_identity():
    weak = _rows(["the cat", "a dog", "we sign", "rain falls", "my hands", "they meet"])
    perfect = _rows(REFS)
    labels = ["a", "a", "b", "b", "c", "c"]
    same = metrics.paired_corpus_bleu([(weak, weak)], labels, None, 200, 0, bleu_cls=WhitespaceBLEU)
    assert same["delta_bleu4"] == 0 and same["ci_95_delta_bleu4_fixed_seeds"] == [0., 0.]
    up = metrics.paired_corpus_bleu([(weak, perfect), (weak, perfect)], labels, None, 200, 0,
                                    bleu_cls=WhitespaceBLEU)
    assert up["delta_bleu4"] > 50 and up["ci_95_delta_bleu4_fixed_seeds"][0] > 0
    assert len(up["per_seed_bleu4_baseline_then_candidate"]) == 2
    again = metrics.paired_corpus_bleu([(weak, perfect)], labels, None, 200, 0,
                                       bleu_cls=WhitespaceBLEU)
    assert again == metrics.paired_corpus_bleu([(weak, perfect)], labels, None, 200, 0,
                                               bleu_cls=WhitespaceBLEU)
    with pytest.raises(ValueError):
        metrics.paired_corpus_bleu([(weak[:3], perfect[:3])], labels, None, 5, 0,
                                   bleu_cls=WhitespaceBLEU)
