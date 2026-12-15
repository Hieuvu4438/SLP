"""J / C_h / W masking for Sign-JEPA (methods/signrae); the default unit masks stay untouched."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "methods" / "signrae" / "src"))

from signrae.data import (  # noqa: E402
    BODY_ARMS, JAW_GROUP, EXPR_GROUP, LHAND_GROUPS, RHAND_GROUPS, sample_group_mask,
    sample_jcw_mask)
from signrae.jepa import SignJEPA  # noqa: E402


def draws(n=400, length=120, size=128, seed=0):
    generator = torch.Generator().manual_seed(seed)
    lengths = torch.full((n,), length)
    return sample_jcw_mask(lengths, size, generator), lengths


def test_shape_and_never_masks_face():
    mask, _ = draws()
    assert mask.shape == (400, 128, 42) and mask.dtype == torch.bool
    assert not mask[..., JAW_GROUP].any() and not mask[..., EXPR_GROUP].any()
    assert (mask.flatten(1).any(1)).all()


def classify(m, length):
    rows = m[:length]
    groups = rows.any(0).nonzero().flatten().tolist()
    return groups, rows[:, groups].any(1)


def test_families_follow_the_definitions():
    mask, lengths = draws()
    seen = {"J": 0, "C_h": 0, "W": 0}
    for m, length in zip(mask, lengths.tolist(), strict=True):
        groups, hidden_rows = classify(m, length)
        if set(groups) <= set(LHAND_GROUPS) and len(groups) == 15 or \
                set(groups) <= set(RHAND_GROUPS) and len(groups) == 15:
            seen["C_h"] += 1
            span = int(hidden_rows.sum())
            assert 0.2 * length - 1 <= span <= 0.5 * length + 1
            first = int(hidden_rows.nonzero()[0])
            assert first >= 1 and first + span <= length - 1  # context before and after
        elif any(set(groups) == set(arm[-k:]) for arm in BODY_ARMS for k in (1, 2, 3)):
            seen["W"] += 1
            span = int(hidden_rows.sum())
            assert 0.2 * length - 1 <= span <= 0.5 * length + 1
        else:
            seen["J"] += 1
            assert 8 <= len(groups) <= 12 and bool(hidden_rows.all())
            body = [g for g in groups if g < 10]
            assert 2 <= len(body) <= 3
    assert all(count > 80 for count in seen.values()), seen  # about a third each


def test_padding_and_short_clips_are_safe():
    generator = torch.Generator().manual_seed(1)
    lengths = torch.tensor([2, 5, 32, 400])
    mask = sample_jcw_mask(lengths, 400, generator)
    assert mask.shape == (4, 400, 42)
    assert not mask[3, 400:].any()
    for b, length in enumerate(lengths.tolist()):
        assert not mask[b, length:].any()
        assert mask[b, :length].any()
        assert not mask[b, :length].all()


def test_reproducible():
    a, _ = draws(seed=3)
    b, _ = draws(seed=3)
    assert torch.equal(a, b)


def small_model():
    return SignJEPA(width=32, depth=2, heads=2, pred_width=16, pred_depth=1, pred_heads=2,
                    feature_layers=2)


def test_time_varying_mask_matches_static_when_constant():
    torch.manual_seed(0)
    model = small_model()
    u = torch.randn(3, 10, 266)
    static = sample_group_mask(3, 0.3, {"joint": 0.4, "chain": 0.4, "hand": 0.2},
                               torch.Generator().manual_seed(0))
    per_frame = static[:, None, :].expand(3, 10, 42)
    assert torch.equal(model.masked_inputs(u, static), model.masked_inputs(u, per_frame))


def test_loss_runs_with_jcw_masks():
    torch.manual_seed(0)
    model = small_model()
    lengths = torch.tensor([40, 33, 50])
    poses = torch.randn(3, 50, 133)
    mask = sample_jcw_mask(lengths, 50, torch.Generator().manual_seed(0))
    out = model.loss(poses, lengths, mask)
    assert torch.isfinite(out["loss"]) and float(out["masked_groups"]) > 0
    out["loss"].backward()


@pytest.mark.parametrize("batch", [1, 4])
def test_default_unit_mask_unchanged(batch):
    mask = sample_group_mask(batch, 0.3, {"joint": 0.4, "chain": 0.4, "hand": 0.2},
                             torch.Generator().manual_seed(7))
    assert mask.shape == (batch, 42) and int(mask.sum(1).min()) >= 13
