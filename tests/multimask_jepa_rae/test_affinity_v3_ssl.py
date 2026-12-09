"""affinity_v3 SSL_SLP R1/R2 transfer (protocol 07 §10.3-§10.4).

Unit checks of the R1 frame policy (geometry, velocity leakage, padding, crops), the frame-model
affinity audit, the R2 core-teacher provider, the pinned-copy provenance, and an end-to-end run
of the real R1/R2 pipelines (JEPA -> codec -> calibration -> flow -> dev scoring) on synthetic
PHOENIX-shaped clips with tiny widths on CPU.
"""

import copy
import hashlib
import json
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from methods.multimask_jepa_rae.affinity_v3 import families as fam
from methods.multimask_jepa_rae.affinity_v3 import frame_measure, frame_policy, ssl_transfer
from methods.multimask_jepa_rae.affinity_v3.frame_policy import AffinityFramePolicy
from methods.multimask_jepa_rae.affinity_v3.ssl_slp import stages
from methods.multimask_jepa_rae.affinity_v3.ssl_slp.data import (
    N_GROUPS,
    N_MANUAL_GROUPS,
    POSE_DIM,
    Split,
    collate_microbatches,
    valid_frames,
    with_velocity,
)
from methods.multimask_jepa_rae.affinity_v3.ssl_slp.jepa import SignJEPA
from methods.multimask_jepa_rae.soke_eval import SOKE_ROOT

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "methods/multimask_jepa_rae/affinity_v3/ssl_slp"
ASSETS = SOKE_ROOT / "deps"
HAS_ASSETS = (ASSETS / "smpl_models" / "smplx").exists() and (ASSETS / "stats").exists()
CORE = {"J": 20.0, "H": 20.0, "C_h": 20.0, "W": 20.0, "T": 20.0}


def bank():
    rng = np.random.default_rng(0)
    rows = {str(b): [[.12, 8, 30, 30], [.2, 10, 50, 40], [float(rng.uniform(.1, .2)), 6, 20, 25]]
            for b in range(8)}
    return {"R": rows}


def tiny_jepa(**kw):
    torch.manual_seed(0)
    return SignJEPA(width=16, depth=2, heads=2, pred_width=16, pred_depth=1, pred_heads=2,
                    feature_layers=1, **kw)


# --------------------------------------------------------------------------- provenance
def test_pinned_copy_matches_its_recorded_source_commit():
    table = (PACKAGE / "SOURCE.md").read_text()
    commit = re.search(r"commit `([0-9a-f]{40})`", table).group(1)
    rows = re.findall(r"\| (\S+) \| `([0-9a-f]{64})` \| (verbatim|edited) \|", table)
    assert {r[0] for r in rows} >= {"jepa.py", "autoencoder.py", "stages.py", "method.py"}
    for name, digest, status in rows:
        local = hashlib.sha256((PACKAGE / name).read_bytes()).hexdigest()
        assert (local == digest) == (status == "verbatim"), name
        try:
            source = subprocess.run(["git", "show", f"{commit}:methods/multimask_signrae/{name}"],
                                    cwd=ROOT, capture_output=True, check=True).stdout
        except (OSError, subprocess.CalledProcessError):
            pytest.skip("pinned source commit not available")
        assert hashlib.sha256(source).hexdigest() == digest, name
    for name in ("stages.py", "autoencoder.py"):
        assert "affinity_v3" in (PACKAGE / name).read_text()


# --------------------------------------------------------------------------- R1 frame policy
def meta(n, offset=0, fps=25.):
    return [{"clip_key": f"phoenix/c{i}", "crop_offset": offset, "effective_fps": fps}
            for i in range(n)]


def test_frame_policy_places_core_sampler_draws_in_the_r1_group_mask():
    policy = AffinityFramePolicy("REF5", CORE, bank=bank())
    lengths = torch.tensor([40, 64, 31])
    gm, records = policy.sample_batch(lengths, seed=17, draw_index=3, meta=meta(3), max_len=70)
    assert gm.shape == (3, 70, N_GROUPS) and gm.dtype == torch.bool
    assert not gm[..., N_MANUAL_GROUPS:].any()  # face groups never hidden (neutral face)
    for i, n in enumerate(lengths.tolist()):
        assert not gm[i, n:].any() and gm[i, :n].any()  # nothing hidden in padding
        draw, _ = policy.sample_clip(n, seed=17, draw_index=3, clip_id=f"phoenix/c{i}",
                                     offset=0, fps=25.)
        assert np.array_equal(gm[i, :n, :N_MANUAL_GROUPS].numpy(), draw.hidden)
        assert records[i]["requested"] in CORE and records[i]["target_slots"] > 0
    again, _ = policy.sample_batch(lengths, seed=17, draw_index=3, meta=meta(3), max_len=70)
    assert torch.equal(gm, again)  # keyed, never stream-based
    other, _ = policy.sample_batch(lengths, seed=17, draw_index=3, meta=meta(3, offset=5),
                                   max_len=70)
    assert not torch.equal(gm, other)  # a different crop window is a different draw


def test_frame_policy_c_h_keeps_hand_context_on_both_sides_at_p1():
    policy = AffinityFramePolicy("C_h-only", {"C_h": 100.0})
    for i in range(20):
        draw, observed = policy.sample_clip(48, seed=1, draw_index=i, clip_id="phoenix/x",
                                            offset=0, fps=25.)
        hand = [j for j in range(10, 40) if draw.hidden[:, j].any()]
        assert len(hand) == 15 and draw.hidden[:, :10].sum() == 0
        assert fam.both_sides_visible(draw.hidden, observed, hand)


def test_frame_policy_refusals_and_identity():
    with pytest.raises(ValueError, match="R severity bank"):
        AffinityFramePolicy("R-only", {"R": 100.0})
    with pytest.raises(ValueError, match="cannot sample"):
        AffinityFramePolicy("x", {"J": 50.0, "G0": 50.0})
    a = AffinityFramePolicy("J-only", {"J": 100.0}, bank=bank())
    assert a.sha256 != AffinityFramePolicy("J-only", {"J": 100.0}).sha256
    assert a.sha256 != AffinityFramePolicy("J-only", {"H": 100.0}, bank=bank()).sha256


def test_r_draws_use_the_frame_bank_severity():
    b = bank()
    policy = AffinityFramePolicy("R-only", {"R": 100.0}, bank=b)
    # k = 40 frames -> v2 length bin "2"; R-only is part matched: exact per-part counts of a row.
    allowed = {tuple(r[1:]) for r in b["R"]["2"]}
    for i in range(6):
        draw, _ = policy.sample_clip(40, seed=2, draw_index=i, clip_id="phoenix/y", offset=0,
                                     fps=25.)
        assert draw.effective == "R" and not draw.fallback
        counts = tuple(int(draw.hidden[:, p].sum()) for p in (slice(0, 10), slice(10, 25),
                                                               slice(25, 40)))
        assert counts in allowed


def test_hidden_pose_intervention_does_not_leak_into_masked_inputs():
    """Changing any hidden pose (or padding) leaves the online encoder input bit-identical."""
    model = tiny_jepa()
    policy = AffinityFramePolicy("REF5", CORE)
    lengths = torch.tensor([36, 28])
    poses = torch.randn(2, 40, POSE_DIM)
    gm, _ = policy.sample_batch(lengths, seed=5, draw_index=0, meta=meta(2), max_len=40)
    cm = model.channel_mask(gm, valid_frames(lengths, 40))[..., :POSE_DIM]
    changed = poses + torch.where(cm, torch.randn_like(poses), torch.zeros_like(poses))
    changed[0, 36:] += 5.0
    changed[1, 28:] -= 3.0  # padding edits
    a = model.masked_inputs(with_velocity(poses, lengths), gm, lengths)
    b = model.masked_inputs(with_velocity(changed, lengths), gm, lengths)
    assert torch.equal(a, b)
    # Closure: v_t hidden when x_t or x_{t-1} is hidden (v_0 follows x_0).
    full = model.channel_mask(gm, valid_frames(lengths, 40))
    pm, vm = full[..., :POSE_DIM], full[..., POSE_DIM:]
    assert torch.equal(vm[:, 1:], pm[:, 1:] | pm[:, :-1]) and torch.equal(vm[:, 0], pm[:, 0])


def test_mask_policy_hook_selects_the_affinity_policy_for_r1_only():
    cfg = ssl_transfer.load_config()
    hp = ssl_transfer.arm_hp(cfg["method"], "r1", "H-C_h", {"H": 50.0, "C_h": 50.0},
                             device="cpu")
    policy = stages.build_mask_policy(hp, bank=bank())
    assert isinstance(policy, AffinityFramePolicy) and policy.weights == {"H": 50.0, "C_h": 50.0}
    legacy = ssl_transfer.arm_hp(cfg["method"], "r1", "R0N_TRAJ", None, device="cpu")
    assert stages.build_mask_policy(legacy).policy_name == "R0N_TRAJ"
    hp["encoder"]["kind"] = "joint_time"
    with pytest.raises(ValueError, match="frame encoder only"):
        stages.build_mask_policy(hp, encoder_kind="joint_time")


class RawSplit(Split):
    def raw_pose(self, i):
        return np.asarray(self.targets[i]), {"corpus": "phoenix", "sample_id": f"s{i}",
                                             "effective_fps": 25., "source_indices":
                                             np.arange(len(self.targets[i]))}


def synthetic_split(n, seed, *, lengths=(44, 52, 60)):
    g = np.random.default_rng(seed)
    inputs = [{"name": f"2009-0{i % 3}-tagesschau-{i}", "text": f"satz {i} heute regen",
               "src": "phoenix"} for i in range(n)]
    targets = [(.3 * g.standard_normal((lengths[i % len(lengths)], POSE_DIM))).astype(np.float32)
               for i in range(n)]
    return RawSplit(inputs, targets, name="phoenix")


def test_frame_random_bank_uses_the_core_law_on_frame_crops():
    split = synthetic_split(6, 0)
    b = frame_policy.frame_random_bank(split, list(range(6)), crop=(16, 40), draws=4, seed=3)
    rows = [r for v in b["R"].values() for r in v]
    assert len(rows) == 24 and all(0 < r[0] < 1 and sum(r[1:]) > 0 for r in rows)
    assert set(b["R"]) <= {str(k) for k in range(4)}  # v2 bins of 16 frames for k <= 40
    assert b == frame_policy.frame_random_bank(split, list(range(6)), crop=(16, 40), draws=4,
                                               seed=3)


# --------------------------------------------------------------------------- frame audit
def test_frame_audit_matches_tag_definitions_and_restores_weights():
    model = tiny_jepa()
    split = synthetic_split(8, 1)
    batches = frame_measure.measurement_batches(split, list(range(8)), batches=2, batch_size=4,
                                                crop=(20, 40), seed=4)
    before = copy.deepcopy(model.state_dict())
    families = ["J", "H", "T"]
    row = frame_measure.observe(model, batches[0], families, bank=None, seed=4, draw=0, eta=1e-3)
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())
    K, L = row["K"], row["loss"]
    np.testing.assert_allclose(K, K.T, rtol=1e-10)
    assert np.all(np.diag(K) > 0) and np.all(L > 0)
    np.testing.assert_allclose(row["A_lin"], 1e-3 * K / L[None, :], rtol=1e-10)
    # With a small step the exact lookahead agrees with the first-order expansion.
    np.testing.assert_allclose(row["Z"], row["A_lin"], rtol=.05, atol=1e-7)
    out = frame_measure.audit({0: model, 1: model}, batches, families,
                              {"H-T": {"H": 50.0, "T": 50.0}}, bank=None, seed=4, eta=1e-3,
                              direction_only=True)
    assert out["checkpoints"] == [0, 1] and np.isfinite(out["groups"]["H-T"]["Z"]["mean_incoming"])
    assert json.dumps(out, default=float)


# --------------------------------------------------------------------------- R2 provider
def tiny_core_teacher():
    from methods.multimask_jepa_rae.encoder import Encoder
    from methods.multimask_jepa_rae.pose import Standardizer

    torch.manual_seed(3)
    d = torch.randint(0, 6, (40, 40))
    enc = Encoder((d + d.T) // 2, 2, 16, heads=2, local_blocks=1, global_blocks=1, dropout=0.)
    stats = Standardizer((40, 6))
    stats.std.fill_(.5)
    return enc, {"encoder": enc.state_dict(), "pose_stats": stats.state_dict(),
                 "config": {"patch": 2, "width": 16, "heads": 2, "local_blocks": 1,
                            "global_blocks": 1, "dropout": 0.}, "path": "core.pt", "sha256": "x"}


def test_physical_rot6d_follows_the_core_rotation_route():
    from slp import geometry as so3

    from methods.multimask_jepa_rae.affinity_v3.ssl_slp.v2_teacher import physical_rot6d

    g = torch.Generator().manual_seed(0)
    mean, std = torch.randn(POSE_DIM, generator=g) * .1, torch.rand(POSE_DIM, generator=g) + .5
    hand = torch.randn(40, 3, generator=g) * .2
    poses = torch.randn(2, 9, POSE_DIM, generator=g)
    aa = (poses * std + mean)[..., :120].unflatten(-1, (40, 3)) + hand
    np.testing.assert_allclose(physical_rot6d(poses, mean, std, hand),
                               so3.matrix_to_6d(so3.aa_to_matrix(aa)), atol=1e-5)


def test_v2_teacher_latent_space_is_frozen_strict_and_round_trips(tmp_path):
    from methods.multimask_jepa_rae.affinity_v3.ssl_slp.autoencoder import LatentSpace

    enc, teacher = tiny_core_teacher()
    cfg = ssl_transfer.load_config()
    hp = ssl_transfer.arm_hp(cfg["method"], "r2", "J-only", {"J": 100.0}, device="cpu",
                             core_encoder=teacher["config"])
    hp["encoder"]["adapter"] = {"mode": "part_attn", "out_dim": 24}
    hp["ae"]["compressor"] = {"attn_width": 16, "heads": 2, "rope": True}
    hp["ae"]["decoder"] = {"width": 16, "depth": 1, "heads": 2}
    hp["latent"]["dim"] = 4
    spec = stages.space_spec(hp)
    assert spec["kind"] == "v2_teacher" and spec["encoder"]["patch"] == 2
    space = LatentSpace(**spec)
    with pytest.raises(TypeError):
        space.load_teacher(tiny_jepa())
    space.provider.set_soke_assets(torch.zeros(POSE_DIM), torch.ones(POSE_DIM), torch.zeros(40, 3))
    space.provider.load_v2_teacher(teacher["encoder"], teacher["pose_stats"])
    poses, lengths = torch.randn(2, 13, POSE_DIM), torch.tensor([13, 9])
    h = space.provider.extract_teacher_h(poses, lengths)
    assert h.shape == (2, 7, 40, 16)  # odd length padded to the core patch
    feats = space.features(poses, lengths)
    assert feats.shape == (2, 13, 24) and torch.all(feats[1, 9:] == 0)
    mu, _ = space.posterior(poses, lengths)
    mu.square().mean().backward()
    assert all(p.grad is None for p in space.provider.encoder.parameters())
    assert any(p.grad is not None for p in space.provider.adapter.parameters())
    stages.save_space(space, spec, tmp_path / "ae.pt")
    loaded, spec2, _ = stages.load_space(tmp_path / "ae.pt", torch.device("cpu"))
    assert spec2 == spec
    assert torch.equal(loaded.provider.encoder.stack.distances, enc.stack.distances)
    torch.testing.assert_close(loaded.features(poses, lengths), feats.detach())


# --------------------------------------------------------------------------- end to end
def tiny_config():
    cfg = ssl_transfer.load_config()
    m = cfg["method"]
    m |= {"precision": "fp32", "workers": 0, "val_limit": 4}
    m["latent"]["dim"] = 4
    m["jepa"] |= {"width": 16, "depth": 2, "heads": 2, "pred_width": 16, "pred_depth": 1,
                  "pred_heads": 2, "feature_layers": 1, "crop_min": 16, "crop_max": 40,
                  "batch_size": 4, "microbatch": 2, "updates": 2, "warmup_updates": 1,
                  "eval_every": 1}
    m["encoder"]["adapter"] = {"mode": "part_attn", "out_dim": 16}
    m["ae"] |= {"compressor": {"attn_width": 16, "heads": 2, "rope": True},
                "decoder": {"width": 16, "depth": 1, "heads": 2}, "batch_size": 4,
                "microbatch": 2, "updates": 2, "warmup_updates": 1, "eval_every": 1,
                "crop_min": 16, "crop_max": 40}
    m["text"] |= {"backend": "byte", "max_tokens": 16, "byte_dim": 8}
    m["flow"] |= {"width": 16, "depth": 1, "heads": 2, "ff": 32, "dropout": 0.,
                  "batch_size": 4, "microbatch": 2, "warmup_updates": 1, "eval_every": 1}
    m["sampler"] |= {"steps": 2, "batch_size": 4, "min_frames": 16, "max_frames": 64}
    cfg["runs"]["phoenix"] |= {"updates": 2}
    return cfg


@pytest.mark.skipif(not HAS_ASSETS, reason="pinned SOKE SMPL-X assets not available")
def test_r1_and_r2_pipelines_run_end_to_end_and_report_paired_contrasts(tmp_path):
    cfg, stats = tiny_config(), ASSETS / "stats"
    train, dev = synthetic_split(8, 10), synthetic_split(6, 11)
    reference = copy.deepcopy(dev)
    splits = (train, dev, reference)
    seed = 17
    b = ssl_transfer.r1_bank(tmp_path, cfg, stats, seed=seed, clips=8, draws=2, train=train)
    assert (tmp_path / "r1" / "frame_r_bank.json").exists() and b["R"]
    reports = {}
    for name, weights in (("J-only", {"J": 100.0}), ("R-only", {"R": 100.0}),
                          ("H-C_h", {"H": 50.0, "C_h": 50.0})):
        reports[name] = ssl_transfer.run_arm(
            "r1", name, weights, root=tmp_path, cfg=cfg, seed=seed, device="cpu", stats=stats,
            bank=b, splits=splits, snapshot_steps=(1,) if name == "J-only" else ())
        assert len(reports[name]["per_clip"]) == 6
    ae = torch.load(tmp_path / "r1" / "H-C_h" / "ae.pt", weights_only=True)
    assert ae["affinity_weights"] == {"H": 50.0, "C_h": 50.0} and "calibration" in ae
    jepa = torch.load(tmp_path / "r1" / "H-C_h" / "pretrain" / "jepa.pt", weights_only=True)
    assert jepa["meta"]["mask_policy"] == "H-C_h"
    cached = ssl_transfer.run_arm("r1", "J-only", {"J": 100.0}, root=tmp_path, cfg=cfg,
                                  seed=seed, device="cpu", stats=stats, bank=b, splits=splits)
    assert cached == json.loads((tmp_path / "r1" / "J-only" / "dev.json").read_text())
    result = ssl_transfer.compare(reports, seed=seed, draws=50)
    assert set(result["rows"]) == {"R-only", "H-C_h"}
    assert all(np.isfinite(r["e_geo"]) and len(r["ci95"]) == 2 for r in result["rows"].values())
    audit = ssl_transfer.frame_audit(tmp_path, cfg, stats, {"H-C_h": {"H": 50.0, "C_h": 50.0}},
                                     seed=seed, families=["J", "H", "C_h", "R"], eta=2e-4,
                                     direction_only=True, batches=1, batch_size=4, device="cpu",
                                     bank=b, train=train)
    assert audit["checkpoints"] == [1] and (tmp_path / "r1" / "frame_affinity.json").exists()

    _, teacher = tiny_core_teacher()
    frozen = copy.deepcopy(teacher["encoder"])
    r2 = ssl_transfer.run_arm("r2", "J-only", {"J": 100.0}, root=tmp_path, cfg=cfg, seed=seed,
                              device="cpu", stats=stats, teacher=teacher, splits=splits)
    assert r2["teacher_sha256"] == "x" and len(r2["per_clip"]) == 6
    space = torch.load(tmp_path / "r2" / "J-only" / "ae.pt", weights_only=True)
    assert space["spec"]["kind"] == "v2_teacher"
    for k, v in frozen.items():  # the core teacher was never updated by R2 training
        assert torch.equal(space["model"][f"provider.encoder.{k}"], v)


def test_ssl_cli_passes_every_argument_the_core_study_reads(tmp_path, monkeypatch):
    from methods.multimask_jepa_rae.affinity_v3 import __main__ as cli

    seen = {}
    monkeypatch.setattr(cli.ssl_transfer, "execute",
                        lambda args, cfg, factory: seen.update(args=args, cfg=cfg) or {})
    cli.main(["ssl", "--stage", "r2-compat", "--output", str(tmp_path), "--device", "cpu"])
    args = seen["args"]
    for name in ("output", "config", "csl_fps", "soke_root", "packed", "raw_root", "stats",
                 "ssl_config", "device", "cpu_threads"):
        assert hasattr(args, name), name  # AffinityStudy(args) and ssl_transfer.execute
    assert seen["cfg"]["seed"] == 17
