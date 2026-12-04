import numpy as np
import torch
from torch import nn

from methods.morae_slp.assignment import (
    Clips,
    WindowMatcher,
    assignment_logit,
    broadcast_partitions,
    matched_pairs,
    nuisance_features,
    oriented_bce,
    pair_logits,
    posterior_kl,
)
from methods.morae_slp.redesign_codec import KIN_SIZES, mask_encoder_input
from methods.morae_slp.redesign_instrument import signed_gradient


def test_matching_has_fixed_length_and_balanced_caption_orientation():
    clips = Clips(np.asarray([f"clip{i}" for i in range(12)]), np.full(12, 7), [0] * 12, [],
                  np.asarray([f"broadcast{i // 2}" for i in range(12)]),
                  np.asarray([f"sentence {i}" for i in range(12)]), np.repeat([40, 48], 6),
                  np.ones(12, dtype=bool), [])
    pairs = matched_pairs(clips, np.arange(12), 0, exact=True)
    assert len(pairs) == 6
    assert len(np.unique(pairs)) == 12
    np.testing.assert_array_equal(clips.lengths[pairs[:, 0]], clips.lengths[pairs[:, 1]])
    assert np.all(nuisance_features(clips, pairs) == 0)
    folds = broadcast_partitions(clips, 0)
    held_groups = [set(clips.groups[fold]) for fold in folds]
    assert sum(map(len, held_groups)) == len(set.union(*held_groups))

    score = torch.tensor([[[2., 1.], [3., 4.]], [[0., 2.], [1., 5.]]])
    tested = assignment_logit(score)
    assert torch.equal(assignment_logit(score.flip(2)), -tested)
    targets = torch.tensor([.4, .8])
    torch.testing.assert_close(oriented_bce(tested, targets, torch.tensor([False, False])),
                               oriented_bce(tested, targets, torch.tensor([True, True])))


def test_bernoulli_kl_is_finite_at_boundary_and_matches_entropy():
    p = torch.tensor([0., .2, .75, 1.])
    z = p.clamp(.0001, .9999).logit().requires_grad_(True)
    loss = posterior_kl(z, p)
    assert 0 <= loss < .0001
    loss.backward()
    assert torch.isfinite(z.grad).all()


def test_signed_gradient_matches_gaussian_conditional_velocity_and_masks_padding():
    class GaussianLogLikelihood(nn.Module):
        def forward(self, x, valid, tokens, _text_valid, time):
            t = time[:, None, None]
            mean = t * tokens[:, :1, :]
            variance = t.square() * .4 + (1 - t).square()
            return (-.5 * (x - mean).square() / variance * valid[..., None]).sum((1, 2))

    q = torch.tensor([[[1.], [2.], [99.]], [[.3], [.4], [-99.]]])
    valid = torch.tensor([[True, True, False], [True, True, False]])
    time = torch.full((2,), .65)
    means = torch.tensor([[[1.5]], [[-.5]]])
    mask = torch.ones(2, 1, dtype=torch.bool)
    output = signed_gradient(GaussianLogLikelihood(), q, valid, means, mask, time, 1.)
    t = time.view(-1, 1, 1)

    def velocity(mean):
        posterior = mean + .4 * t * (q - t * mean) / (.4 * t.square() + (1 - t).square())
        return (posterior - q) / (1 - t)

    expected = (velocity(means) - velocity(means.flip(0))) * valid[..., None]
    torch.testing.assert_close(output, expected)
    assert not output.requires_grad
    torch.testing.assert_close(pair_logits(GaussianLogLikelihood(), q, valid.sum(1),
                                           means.flip(0), mask, time),
                               -pair_logits(GaussianLogLikelihood(), q, valid.sum(1),
                                            means, mask, time))


def test_window_scoring_ignores_padded_frames_and_tokens():
    torch.manual_seed(3)
    model = WindowMatcher(2, 3, width=16, depth=1).eval()
    x, text = torch.randn(2, 8, 2), torch.randn(2, 5, 3)
    lengths, t = torch.tensor([5, 7]), torch.ones(2)
    mask = torch.arange(5)[None] < torch.tensor([[3], [4]])
    expected = pair_logits(model, x, lengths, text, mask, t)
    x[0, 5:] = 80
    x[1, 7:] = -45
    text[~mask] = 50
    actual = pair_logits(model, x, lengths, text, mask, t)
    torch.testing.assert_close(actual, expected)


def test_mask_blocks_right_boundary_velocity():
    features = [torch.ones(1, 5, size) for size in KIN_SIZES]
    hidden = torch.zeros((1, 5, 4), dtype=torch.bool)
    hidden[0, 1:3, 1] = True
    out = mask_encoder_input(features, hidden)
    assert not out[1][0, 1:4, 45:90].any()
    assert out[1][0, 4, 45:90].all()
    torch.testing.assert_close(out[0], features[0])


def test_matcher_train_logs_updates_with_hard_and_soft_labels():
    from methods.morae_slp.redesign_instrument import fit_matcher

    rng = torch.Generator().manual_seed(2)
    n = 12
    clips = Clips(np.asarray([f"clip{i}" for i in range(n)]), np.full(n, 4), [0] * n,
                  [torch.randn(4, 3, generator=rng) for _ in range(n)],
                  np.asarray([f"group{i}" for i in range(n)]),
                  np.asarray([f"sentence {i}" for i in range(n)]), np.full(n, 8),
                  np.ones(n, dtype=bool),
                  [torch.randn(8, 2, generator=rng) for _ in range(n)])
    pairs = matched_pairs(clips, np.arange(n), 0, exact=True)
    target = torch.linspace(.1, .9, len(pairs))
    for mode in ("hard_clean", "hard_noisy", "soft_noisy", "shuffled_noisy"):
        seen = []
        model = WindowMatcher(2, 3, width=16, depth=1)
        fit_matcher(model, clips, lambda _seed: pairs, 2, 3e-4, torch.device("cpu"), "fp32", 0,
                    regime=mode, targets=target, log=lambda *row: seen.append(row))
        assert [row[0] for row in seen] == [1, 2]
        assert all(np.isfinite(row[2]) for row in seen)
        assert not model.training
