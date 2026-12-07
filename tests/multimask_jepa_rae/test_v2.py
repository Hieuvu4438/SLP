"""Tests for the v2 policy contract, native data, and promotion/restart invariants."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from methods.multimask_jepa_rae.v2 import select
from methods.multimask_jepa_rae.v2.data import Clip, Source
from methods.multimask_jepa_rae.v2.masks import (
    FAMILIES, POLICIES, legal, policy, sample,
)
from methods.multimask_jepa_rae.v2.optimize import StudyTrainer, initialize
from methods.multimask_jepa_rae.v2.study import config


@pytest.mark.parametrize("name", FAMILIES)
def test_policy_geometries_availability_and_repeatability(name):
    observed = np.ones((48, 40), dtype=bool)
    observed[:, [7, 38]] = False
    bank = {"R": {"2": [[.12, 10, 75, 120]]}}
    kwargs = dict(fps=25, patch=2, events=(7, 14, 23, 42),
                  energy=np.linspace(.01, .99, 48), bank=bank)
    for draw in range(12):
        a, b = [sample(observed, {name: 100}, key=(17, draw, "dev/test"), **kwargs)
                for _ in range(2)]
        assert np.array_equal(a.hidden, b.hidden)
        assert legal(a.hidden, observed, a.effective)
        hidden, visible = a.hidden & observed, ~a.hidden & observed
        np.testing.assert_equal(hidden | visible, observed)
        assert not (hidden & visible).any()
        assert a.record(observed, 25, 2, 0)["mask_sha256"] == b.record(
            observed, 25, 2, 0)["mask_sha256"]


def test_control_pairs_share_severity_and_temporal_geometry():
    observed = np.ones((48, 40), dtype=bool)
    for family in ("S", "B", "T"):
        other = {"T": "E(T)"}.get(family, family + "0")
        for seed in range(40):
            a, b = [sample(observed, {f: 100}, key=(seed, "clip"), fps=25, patch=2,
                           events=(9, 16, 26, 36), energy=np.linspace(0, 1, 48))
                    for f in (family, other)]
            assert a.hidden.sum() == b.hidden.sum()
            ax, bx = [np.flatnonzero(m.hidden.any(-1)) for m in (a, b)]
            np.testing.assert_array_equal(ax - ax[0], bx - bx[0])
            if family != "T":
                assert not np.array_equal(ax, bx)


def test_named_probabilities_and_custom_combinations():
    assert sum(policy("C8").values()) == 100
    assert policy("my_policy", {"J": 40, "S0": 60}) == {"J": 40, "S0": 60}
    assert all(abs(sum(policy(key).values()) - 100) < 1e-12 for key in POLICIES)
    with pytest.raises(ValueError):
        policy("bad", {"J": 50, "root": 50})
    observed = np.ones((1, 40), dtype=bool)
    m = sample(observed, {"B": 100}, fps=25, patch=2, key=(1,))
    assert m.effective == "R" and m.fallback
    with pytest.raises(ValueError):
        sample(np.zeros_like(observed), {"J": 100}, fps=25, patch=2, key=(1,))


def test_native_frame_indices_and_exact_benchmark_duplicate_grid():
    item = dict(src="phoenix", name="train/x")
    clip = Clip(item, Path("/none"), 7, 25., np.arange(7), "sha", "train")
    indices = clip.paired_indices
    assert len(indices) == 40 and indices[0] == 0 and indices[-1] == 6
    assert (indices[1:] == indices[:-1]).any()
    x = torch.arange(7).view(7, 1, 1).expand(-1, 40, 6)
    for paired in (True, False):
        source = Source([clip], torch.zeros(40, 3), {"corpus_power": .5}, paired=paired)
        source.raw = lambda c: (x, torch.ones(7, 40, dtype=torch.bool), None)
        features, _, data = source.sample(clip, (1, 0))
        np.testing.assert_equal(features[:, 0, 0].numpy(), data["indices"])
        assert data["nominal_fps"] == 25.
    h2s = Clip(dict(src="how2sign", name="x"), Path("/none"), 100, 29.97,
               np.array([0, 1, 2, 3, 5, 6]), "sha", "train")
    assert h2s.nominal_fps == 24.


def test_paired_macro_bootstrap_counts_and_control_guard():
    base = {"phoenix/dev/broadcast-1": {"hand": 4.}, "phoenix/dev/broadcast-2": {"hand": 2.},
            "how2sign/id_1": {"hand": 6.}}
    candidate = {k: {"hand": .5 * v["hand"]} for k, v in base.items()}
    result = select.paired_delta(candidate, base, {"hand": 1.0}, seed=17, draws=100)
    assert result["clusters"] == 2
    assert result["ci95"] == pytest.approx([np.log(.5), np.log(.5)])
    with pytest.raises(ValueError):
        select.paired_delta(candidate, {}, {"hand": 1.}, seed=17)
    rows = {"J-only": {"score": 0., "issues": []}, "C0": {"score": -1., "issues": ["collapse"]},
            "C4": {"score": -.25, "issues": []}}
    assert select.promotion(rows, 2, ("J-only", "C0")) == ["J-only", "C4"]


def test_exact_restart_schedule_and_generator(tmp_path):
    t = StudyTrainer.__new__(StudyTrainer)
    t.hp = dict(clips_per_update=2, optim=dict(betas=[.9, .99], min_lr=1e-5,
                                                weight_decay=.01, grad_clip=1.))
    t.seed, t.device, t.log = 17, torch.device("cpu"), lambda msg: None
    def make_model():
        return torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.Dropout(.2), torch.nn.Linear(8, 1))
    def objective(stage, model, cpu, source, generator, totals, **kwargs):
        x = torch.randn((2, 4), generator=generator) + cpu.step
        return model(x).square().mean(), {}
    t.objective_v2 = objective
    t.bf16 = False
    source = SimpleNamespace(update=lambda seed, step, n, **_: [
        SimpleNamespace(items=[{}, {}], lengths=torch.tensor([7, 7]), step=step)])
    opts = dict(steps=5, lr=2e-4, warmup=2)
    def run(path, end):
        model = initialize(17, make_model)
        target = t.optimize("FLOW", model, source, end, opts, path, {"recipe": "test"},
                            seed_offset=4, snapshots=[2, 4, 5])
        return torch.load(target, map_location="cpu", weights_only=True)["model"]
    uninterrupted = run(tmp_path/"full", 5)
    run(tmp_path/"resumed", 2)
    resumed = run(tmp_path/"resumed", 5)
    assert all(torch.equal(v, resumed[k]) for k, v in uninterrupted.items())
    assert all(torch.equal(v, run(tmp_path/"resumed", 5)[k]) for k, v in uninterrupted.items())


def test_default_study_budgets():
    cfg = config(None)
    assert [cfg["rungs"][x]["ssl"] for x in "ABCD"] == [8000, 20000, 40000, 80000]
    assert cfg["candidates"] == ["J-only", "R-only", "C0", "C4", "C7", "C5"]
    assert cfg["confirm_seeds"] == [29, 43]


def test_final_lock_keeps_geometry_only_and_pins_every_seed(tmp_path):
    from methods.multimask_jepa_rae.v2.study import Study

    study = Study.__new__(Study)
    study.cfg = {}
    study.identity = {"recipe": "recipe", "manifest": "manifest"}
    study.output = tmp_path
    records = []
    for seed in (17, 29, 43):
        base = tmp_path / f"J{seed}.pt"
        alt = tmp_path / f"C4-{seed}.pt"
        base.write_bytes(b"baseline" + str(seed).encode())
        alt.write_bytes(b"structured" + str(seed).encode())
        records.append({"seed": seed, "candidates": {
            "J-only": {"score": 0., "issues": [], "checkpoint": str(base), "paired_ci95": [0., 0.]},
            "C4": {"score": -.11, "issues": [], "checkpoint": str(alt), "paired_ci95": [-.2, -.04]},
        }})
    result = study.lock(records, ["J-only", "C4"])
    assert result["winner"] == "C4"
    assert result["soke_bt_bleu4"] is None
    assert set(result["permitted_test_checkpoints"]) == {"17", "29", "43"}
    assert all(len(r["sha256"]) == 64 for arms in result["permitted_test_checkpoints"].values()
               for r in arms.values())
    records[-1]["candidates"]["C4"]["paired_ci95"][1] = .01
    with pytest.raises(ValueError, match="provenance"):
        study.lock(records, ["J-only", "C4"])


def test_duration_guard_and_consistent_geometry_score():
    metrics = dict.fromkeys(select.GEO, 2.)
    ref = {"metrics": metrics, "corpus_metrics": {"phoenix": metrics},
           "per_clip": {"phoenix/dev/a": {"predicted_frames": 100}},
           "speed_ratio": 1., "accel_ratio": 1.}
    candidate = ref | {"per_clip": {"phoenix/dev/a": {"predicted_frames": 98}}}
    with pytest.raises(ValueError, match="duration"):
        select.generation_guards(candidate, ref, None)
    assert select.macro_geo(ref, ref) == 0.
    assert select.generation_guards(ref, ref, {"changed_caption_fraction": 1., "ci95": [.2, 1.]}) == []


def test_explicit_rung_progression_repeats_only_finalists():
    from methods.multimask_jepa_rae.v2.study import Study

    study = Study.__new__(Study)
    study.cfg = config(None)
    calls = []
    study.prepare = lambda seed: calls.append(("prepare", seed))

    def rung(n, active, *, seed):
        calls.append((n, seed, tuple(active)))
        return {"promoted": (["J-only", "C0", "C4", "C7"] if n == "A" else
                             ["J-only", "C4"]), "seed": seed}

    study.rung = rung
    study.lock = lambda rows, active: (rows, active)
    records, finalists = study.execute("D")
    assert finalists == ["J-only", "C4"]
    assert [r["seed"] for r in records] == [17, 29, 43]
    assert [c[:2] for c in calls] == [("prepare",17), ("A",17), ("B",17), ("C",17),
                                      ("D",17), ("prepare",29), ("D",29),
                                      ("prepare",43), ("D",43)]
    assert calls[-1][2] == ("J-only", "C4")


def test_flow_reselection_uses_actual_full_sampler(tmp_path):
    from methods.multimask_jepa_rae.soke_eval import write_json
    from methods.multimask_jepa_rae.v2.study import Study

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.mark = torch.nn.Parameter(torch.tensor(0.))

    study = Study.__new__(Study)
    study.cfg = config(None)
    study.cfg["flow_eval_every"] = 1
    study.hp = {"stages": {"c4": {}}}
    study.check_dev = [SimpleNamespace(item={"src": "phoenix"})]
    study.trainer = SimpleNamespace(seed=17, make_flow=Model)
    def checkpoints(*args, **kwargs):
        parent = args[2]
        parent.mkdir()
        for i in range(1, 4):
            path = parent/f"step{i:06d}.pt"
            torch.save({"model": {"mark": torch.tensor(float(i))}}, path)
            write_json(parent/f"dev{i:06d}.json", {"step": i, "score": float(i)})
        return parent/"step000001.pt"

    def generated(clips, steps, **kwargs):
        assert steps == 25
        value = float(4 - study.trainer.flow.mark.detach())
        return {"corpus_metrics": {"phoenix": dict.fromkeys(select.GEO, value)},
                "metrics": dict.fromkeys(select.GEO, value),
                "sampler": {"steps": steps}}

    study.optimized_checkpoints = checkpoints
    study.evaluator = lambda: SimpleNamespace(generated=generated)
    output = study.flow(tmp_path, 3, {}, {}, rung="C")
    assert output.name == "step000003.pt"
    assert float(study.trainer.flow.mark.detach()) == 3.


def test_internal_scorer_manifest_must_exclude_development(tmp_path):
    import json

    from methods.multimask_jepa_rae.soke_eval import sha256
    from methods.multimask_jepa_rae.v2.back_translation import verify_specs

    ckpt, path = tmp_path/"scorer.pt", tmp_path/"train.json"
    ckpt.write_bytes(b"fake-verified-scorer")
    train = [SimpleNamespace(item={"src": "phoenix", "name": "train/a"})]
    for ids in (["train/a"], ["dev/b"]):
        path.write_text(json.dumps({"training_split": "train", "train_ids": ids}))
        spec = {"phoenix": {"checkpoint": str(ckpt), "checkpoint_sha256": sha256(ckpt),
                            "train_manifest": str(path), "train_manifest_sha256": sha256(path),
                            "pose_format": "normalized_soke_133_benchmark", "beams": 1}}
        if ids[0].startswith("dev"):
            with pytest.raises(ValueError, match="training IDs"):
                verify_specs(spec, train)
        else:
            verify_specs(spec, train)
