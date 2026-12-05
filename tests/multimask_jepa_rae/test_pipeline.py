"""Regression checks for mask leakage, codec staging and text-only pose generation."""

import numpy as np
import pytest
import torch

from methods.multimask_jepa_rae.codec import Codec
from methods.multimask_jepa_rae.data import collate
from methods.multimask_jepa_rae.encoder import Encoder
from methods.multimask_jepa_rae.flow import guided_velocity, heun, linear_path
from methods.multimask_jepa_rae.jepa import JEPA
from methods.multimask_jepa_rae.masks import FAMILIES, sample_masks
from methods.multimask_jepa_rae.pose import Standardizer, export_soke, resample_features

OPTIONS = dict(width=16, heads=4, dropout=0.0, local_blocks=1, global_blocks=1)


@pytest.fixture
def batch():
    samples = []
    for t in (17, 21):
        available = torch.ones(t, 40, dtype=torch.bool)
        available[1, 10:25] = False
        samples.append((torch.randn(t, 40, 6), available, {}))
    return collate(samples, 2)


@pytest.mark.parametrize("family", FAMILIES)
def test_mask_whole_patches_and_matched_control(batch, family):
    events = [([8, 16], np.ones((t, 2))) for t in batch.lengths.tolist()]
    counts = []
    for control in ("structured", "random_matched"):
        random = np.random.default_rng(17)
        mask = sample_masks(batch.available, batch.lengths, events, 2,
                            {"probs": {family: 1}, "control": control}, random)
        hidden = batch.available & ~mask.visible
        t = hidden.unflatten(1, (-1, 2)).any(2)
        v = mask.visible.unflatten(1, (-1, 2)).any(2)
        assert not (t & v).any()
        assert not (hidden & ~batch.valid[..., None]).any()
        assert (t.sum((1, 2)) >= 2).all()
        assert all(x <= 0.8 for x in mask.ratios)
        occupied = [torch.where(row.any(-1))[0] for row in t]
        counts.append((mask.target_slots, [int(p[-1] - p[0]) for p in occupied]))
    # Controls use identical structure RNG draws, independent of randomization of the rows.
    assert counts[0] == counts[1]


def test_no_hidden_rotation_or_padding_leakage(batch):
    torch.manual_seed(5)
    distances = torch.ones(40, 40, dtype=torch.long)
    encoder = Encoder(distances, 2, **OPTIONS)
    module = JEPA(encoder, width=16, heads=4, blocks=1, dropout=0.0).eval()
    visible = batch.available.clone()
    visible[:, 2:6, 10:15] = False
    masked = batch.available & ~visible
    alternative = batch.x.masked_fill(~visible[..., None], float("nan"))

    online = encoder(batch.x, batch.available, visible, batch.valid)
    torch.testing.assert_close(online, encoder(alternative, batch.available, visible, batch.valid),
                               rtol=0, atol=0)
    alt_target = torch.where(masked[..., None], batch.x + 2, batch.x)
    teacher = module.teacher
    reference = teacher(batch.x, batch.available, batch.available, batch.valid)
    changed = teacher(alt_target, batch.available, batch.available, batch.valid)
    assert not torch.allclose(reference, changed)

    # Extra fully padded time patches can contain arbitrary garbage.
    extra = (0, 0, 0, 0, 0, 4)
    longer = torch.nn.functional.pad(alternative, extra, value=float("nan"))
    availability = torch.nn.functional.pad(batch.available, (0, 0, 0, 4))
    observation = torch.nn.functional.pad(visible, (0, 0, 0, 4))
    padding = torch.nn.functional.pad(batch.valid, (0, 4))
    augmented = encoder(longer, availability, observation, padding)
    torch.testing.assert_close(online, augmented[:, :online.shape[1]])
    assert not augmented[:, online.shape[1]:].any()

    loss, per_clip = module(batch.x, batch, visible)
    loss.backward()
    assert torch.isfinite(per_clip).all()
    assert all(p.grad is None for p in teacher.parameters())
    weights = next(teacher.parameters()).clone()
    with torch.no_grad():
        next(encoder.parameters()).add_(1)
    assert module.update_teacher(1, 10, 0.996) == pytest.approx(0.996)
    torch.testing.assert_close(next(teacher.parameters()), weights + 0.004)


def test_frozen_codec_and_empty_part(batch):
    distances = torch.ones(40, 40, dtype=torch.long)
    encoder = Encoder(distances, 2, **OPTIONS)
    codec = Codec(encoder, distances, latent_dim=8, compressor_heads=4, decoder=OPTIONS).train()
    batch.available[:, :, 25:40] = False
    z, part = codec.encode(batch.x, batch.available, batch.valid)
    assert not z[..., 2, :].any()
    assert not part[..., 2].any()
    pred = codec.decoder(z, batch.valid, part)
    assert torch.isfinite(pred).all()
    assert not pred[~batch.valid].any()
    pred.square().mean().backward()
    assert not encoder.training
    assert all(p.grad is None for p in encoder.parameters())
    assert codec.compressor.project[0].weight.grad is not None
    assert codec.decoder.heads[0].weight.grad is not None


def test_shortest_arc_and_face_neutral_export():
    pose = torch.zeros(3, 133)
    hand_mean = torch.zeros(40, 3)
    pose[0, 0] = np.deg2rad(179)
    pose[1:, 0] = np.deg2rad(-179)
    pose[2, 10] = float("nan")
    pose[:, 120:] = 8
    rot, valid = resample_features(pose, hand_mean, 20, 40)
    assert not valid[-1, 3] and not valid[-2, 3]
    assert valid[2, 3]
    raw = export_soke(rot, hand_mean)
    assert raw.shape == (5, 133)
    np.testing.assert_allclose(abs(raw[1, 0]), np.pi, atol=1e-5)
    assert torch.isfinite(raw).all()
    assert not raw[:, 120:].any()
    standardizer = Standardizer((1, 2))
    standardizer.fit([(torch.tensor([[[3., 1.]], [[3., 5.]]]), torch.ones(2, 1, dtype=torch.bool))])
    torch.testing.assert_close(standardizer.inverse(torch.tensor([[9., 1.]])),
                               torch.tensor([[3., 5.]]))


def test_heun_and_cfg_direction():
    y, noise = torch.randn(2, 4, 3, 6), torch.randn(2, 4, 3, 6)
    valid = torch.ones(2, 4, 3, dtype=torch.bool)
    valid[0, -1] = False
    xt, velocity = linear_path(y, noise, torch.full((2,), 0.25), valid)
    torch.testing.assert_close(xt + .75 * velocity, y.masked_fill(~valid[..., None], 0))
    out = heun(lambda state, tau: velocity, noise, valid, steps=25)
    torch.testing.assert_close(out, y.masked_fill(~valid[..., None], 0))

    def stub(y, tau, tokens, mask, language, valid, drop=None):
        return torch.full_like(y, 3.0 if drop is None else 1.0)

    result = guided_velocity(stub, y, torch.zeros(2), None, None, torch.zeros(2), valid, 2.0)
    torch.testing.assert_close(result, torch.full_like(y, 5.0))
