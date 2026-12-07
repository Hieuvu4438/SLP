"""Check comparability of the PHOENIX SOKE evaluation and paired inference."""

from types import SimpleNamespace

import numpy as np
import torch

from methods.multimask_jepa_rae.method import sample_latents
from methods.multimask_jepa_rae.scoring import score_pair
from methods.multimask_jepa_rae.soke_eval import prediction_at_25fps, reference_pose
from slp.evaluation.metrics import dtw_cost, pairwise_part_cost
from slp.evaluation.smplx_fk import UPPER_BODY_IDX


def test_native_reference_and_neutral_prediction():
    raw = np.zeros((45, 133), np.float32)
    raw[:, 120:] = np.arange(45)[:, None]
    ann = {"text": "test", "name": "dev/sample"}

    def loader(annotation, _root):
        return raw, annotation["text"], annotation["name"], None

    mean = np.ones(133, np.float32)
    std = np.ones(133, np.float32)
    ref = reference_pose(loader, ann, None, mean, std, {"lo": 40, "hi": 400, "unit": 4})
    assert ref.shape == (44, 133)
    np.testing.assert_array_equal(ref[:, 120:], raw[:44, 120:] - 1)
    pred = prediction_at_25fps(raw[:41], (torch.zeros(40, 3),
                                          torch.from_numpy(mean), torch.from_numpy(std)), 20)
    assert pred.shape == (51, 133)
    assert (pred[:, 120:] == -1).all()


def test_soke_scorer_preserves_regions_and_aggregation():
    rng = np.random.default_rng(8)
    pred, target = [tuple(rng.normal(size=(length, joints, 3)).astype(np.float32)
                           for joints in (144, 21, 21)) for length in (9, 12)]
    result = score_pair(pred, target, diagnostics=True)
    body = dtw_cost(pairwise_part_cost(pred[0], target[0], UPPER_BODY_IDX))[0]
    hand = [dtw_cost(pairwise_part_cost(p, r, align="procrustes"))[0]
            for p, r in zip(pred[1:], target[1:], strict=True)]
    assert result["soke_dtw_jpe_body"] == body
    assert result["soke_dtw_pa_jpe_hand"] == np.mean(hand)
    assert result["hand_jpe_per_step_mm"] > 0


def test_diagnostic_duration_and_caption_keep_noise():
    hp = dict(patch=2, codec={"latent_dim": 2}, max_frames=12, microbatch=1,
              token_budget=10000, flow={"cfg": 1, "heun_steps": 1})
    trainer = SimpleNamespace(hp=hp, seed=7, device=torch.device("cpu"))
    trainer.embed = lambda items: (torch.zeros(len(items), 1, 1),
                                   torch.ones(len(items), 1, dtype=torch.bool),
                                   torch.zeros(len(items), dtype=torch.long))
    trainer.codec = SimpleNamespace(stats=SimpleNamespace(inverse=lambda z: z))
    trainer.flow = lambda z, *_: torch.zeros_like(z)
    original = [{"name": "a", "text": "correct"}, {"name": "b", "text": "same"}]
    swapped = [original[0] | {"text": "different"}, original[1]]
    baseline = list(sample_latents(trainer, original, lengths=[5, 8]))
    z, frames = next(sample_latents(trainer, swapped, lengths=[5, 8],
                                    noise_items=original, batch_size=2))
    assert frames.sum(1).tolist() == [5, 8]
    torch.testing.assert_close(z[0, :3], baseline[0][0][0])
    torch.testing.assert_close(z[1], baseline[1][0][0])
    assert not z[0, 3:].any()


def test_stage_snapshot_preserves_default_checkpoint_selection(tmp_path):
    from methods.multimask_jepa_rae.training import Trainer

    trainer = Trainer.__new__(Trainer)
    trainer.hp = {
        "stages": {"c4": {"steps": 2, "snapshot_steps": [1], "lr": 1e-3, "warmup": 0}},
        "optim": {"betas": (0.9, 0.99), "weight_decay": 0.0, "grad_clip": 1.0, "min_lr": 0.0},
        "clips_per_update": 1, "patch": 2, "validate_every": 100,
    }
    trainer.device = torch.device("cpu")
    trainer.output, trainer.seed, trainer.bf16 = tmp_path, 17, False
    trainer.identity = {"seed": 17}
    trainer.log = lambda _message: None
    model = torch.nn.Linear(1, 1)
    trainer.objective = lambda _, model, *args: (model(torch.ones(1, 1)).square().mean(), {})
    vals = iter([0.5, 0.4])
    trainer.validate = lambda *args: {"macro_score": next(vals)}
    available = torch.ones(1, 2, 40, dtype=torch.bool)
    batch = SimpleNamespace(items=[{}], lengths=torch.tensor([2]), available=available)
    batch.to = lambda _: batch
    source = SimpleNamespace(update_batches=lambda *_: [batch])

    trainer.run_stage("c4", model, source, [])
    snapshot = torch.load(tmp_path/"c4.step000001.pt", weights_only=True)
    best = torch.load(tmp_path/"c4.best.pt", weights_only=True)
    latest = torch.load(tmp_path/"c4.latest.pt", weights_only=True)
    assert (snapshot["stage"], snapshot["step"]) == ("c4", 1)
    assert snapshot["identity"] == trainer.identity
    assert best["step"] == latest["step"] == 2
    assert "optimizer" in latest
    assert all(torch.equal(value, best["model"][key]) for key, value in model.state_dict().items())


def test_endpoint_crop_matches_path_endpoint_and_gradient():
    from methods.multimask_jepa_rae.finetune_c4 import endpoint_crop
    from methods.multimask_jepa_rae.flow import linear_path

    noise = torch.randn(3, 5, 3, 4)
    target = torch.randn_like(noise)
    lengths = torch.tensor([3, 6, 10])
    valid = torch.arange(5)[None, :, None] * 2 < lengths[:, None, None]
    tau = torch.tensor([0.25, 0.5, 0.75])
    path, velocity = linear_path(target, noise, tau, valid)
    velocity.requires_grad_()
    generator = torch.Generator().manual_seed(14)
    endpoint, patches, frames = endpoint_crop(path, velocity, tau, lengths, 2, 4, generator)
    clips = torch.arange(3)[:, None]
    torch.testing.assert_close(endpoint, (target * valid[..., None])[clips, patches])
    assert torch.equal(patches, frames[:, ::2] // 2)
    assert ((patches * 2 < lengths[:, None]).any(dim=1)).all()
    endpoint.square().mean().backward()
    assert velocity.grad is not None and velocity.grad.abs().sum() > 0
