from itertools import combinations_with_replacement

import numpy as np
import torch

from configs.experiments.morae_slp.probe_segmental_cue_loss import match_bandwidth
from methods.morae_slp.segmental_grounding import frame_occurrence, gloss_loss, segmental_decode


def test_segmental_decode_matches_exhaustive_paths_with_deletion():
    evidence = np.array([[4., -.1, -3.], [4., -.3, -2.], [-3., -.2, 5.], [-3., -.3, 4.]])
    ratio = np.array([1., .7, 1.3])
    weight, skip = .5, .8
    ideal = ratio * len(evidence) / ratio.sum()

    def value(bounds):
        total = 0.
        for j, (a, b) in enumerate(zip(bounds[:-1], bounds[1:], strict=True)):
            total += (-skip if a == b else
                      weight * evidence[a:b, j].sum() / (len(evidence) / len(ratio))
                      - .75 * np.log((b - a) / ideal[j]) ** 2)
        return total

    got = segmental_decode(evidence, ratio, motion_weight=weight, drop_cost=skip)
    expected = max(((0, *mid, len(evidence)) for mid in combinations_with_replacement(range(5), 2)),
                   key=value)
    assert tuple(got) == expected == (0, 2, 2, 4)
    np.testing.assert_array_equal(frame_occurrence(got / 4, 4), [0, 0, 2, 2])


def test_uniform_witness_preserves_candidate_order():
    path = segmental_decode(np.zeros((12, 3)), np.ones(3), motion_weight=0.)
    np.testing.assert_array_equal(path, [0, 4, 8, 12])


def test_repeated_gloss_occurrences_share_positive_mass():
    scores = torch.tensor([[[2., -1., 1., 5.], [2., -1., 1., 5.]]], requires_grad=True)
    words = torch.tensor([[2, 8, 2, 0]])
    first = torch.tensor([[0., .6, .7, 1., 1.]])
    last = torch.tensor([[0., .3, .4, 1., 1.]])
    a, b = [gloss_loss(scores, words, boundaries) for boundaries in (first, last)]
    torch.testing.assert_close(a, b)
    torch.testing.assert_close(a, torch.log1p(torch.exp(scores[0, 0, 1] - scores[0, 0, [0, 2]].logsumexp(0))))
    a.backward()
    assert torch.isfinite(scores.grad).all()
    assert torch.count_nonzero(scores.grad[..., -1]) == 0


def test_bandwidth_matching_preserves_static_shape_and_quiets_motion():
    signal = np.array([[[-1.], [2.], [-2.], [1.]], [[2.], [-1.], [1.], [-2.]]])
    real = signal + np.array([[[3.]], [[5.]]])
    receiver = .25 * signal + 7.
    np.testing.assert_allclose(match_bandwidth(real, receiver), real - .75 * signal, atol=1e-10)
