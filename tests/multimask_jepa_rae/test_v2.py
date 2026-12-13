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


def test_how2sign_cluster_preserves_underscores_in_video_id():
    assert select.cluster("how2sign/0vNfEYst_tQ_11-8-rgb_front") == ("how2sign", "0vNfEYst_tQ")
    assert select.cluster("how2sign/g3Cc_1-V31U_12-3-rgb_front") == ("how2sign", "g3Cc_1-V31U")
    assert select.cluster("how2sign/id_1") == ("how2sign", "id")


def test_position_stats_handles_unobserved_tail_and_long_clips():
    from methods.multimask_jepa_rae.v2.probe import PositionStats

    stats = PositionStats(width=4, n_times=64, device=torch.device("cpu"))
    rng = torch.Generator().manual_seed(7)
    h = torch.randn((6, 40, 40, 4), generator=rng)
    keep = torch.ones((6, 40, 40), dtype=torch.bool)
    stats.add(h, keep)
    rep_long = stats.report()

    # Exact same data in a container sized to 40 patches must match identical variance & rank.
    stats_exact = PositionStats(width=4, n_times=40, device=torch.device("cpu"))
    stats_exact.add(h, keep)
    rep_exact = stats_exact.report()
    for part in ("body", "left", "right"):
        assert rep_long[part]["variance"] == pytest.approx(rep_exact[part]["variance"], rel=1e-6)
        assert rep_long[part]["effective_rank"] == pytest.approx(rep_exact[part]["effective_rank"], rel=1e-6)


def test_codec_and_flow_forward_checkpoint_every(tmp_path):
    from methods.multimask_jepa_rae.v2.study import Study

    study = Study.__new__(Study)
    study.cfg = config(None)
    study.cfg["codec_eval_every"] = 2000
    study.cfg["flow_eval_every"] = 4000
    study.hp = {"stages": {"c2": {}, "c4": {}}}
    study.check_dev = [SimpleNamespace(item={"src": "phoenix"})]
    study.identity = {}
    seen = {}

    def fake_opt(stage, model, parent, opts, points, ident, patience, **kwargs):
        seen[stage] = kwargs.get("checkpoint_every")
        return parent / "step000001.pt"

    study.optimized_checkpoints = fake_opt
    study.teacher = lambda p: None
    study.trainer = SimpleNamespace(seed=17, make_codec=lambda t: None, make_flow=lambda: None)
    dummy_teacher = tmp_path / "teacher.pt"
    dummy_teacher.write_bytes(b"teacher")
    study.codec("J-only", tmp_path, dummy_teacher, 4000)
    study.flow(tmp_path, 8000, {}, {}, rung="B")
    assert seen["CODEC"] == 2000
    assert seen["FLOW"] == 4000


def test_score_pair_diagnostics_includes_seel_all_and_soke_avg():
    from methods.multimask_jepa_rae.scoring import score_pair

    rng = np.random.default_rng(17)
    p = (rng.normal(size=(5, 144, 3)), rng.normal(size=(5, 21, 3)), rng.normal(size=(5, 21, 3)))
    q = (rng.normal(size=(6, 144, 3)), rng.normal(size=(6, 21, 3)), rng.normal(size=(6, 21, 3)))
    s = score_pair(p, q, diagnostics=True)
    for k in ("soke_dtw_jpe_all", "soke_dtw_pa_jpe_all",
              "soke_dtw_pa_jpe_avg_full", "soke_dtw_pa_jpe_avg_ua"):
        assert k in s and np.isfinite(s[k]) and s[k] >= 0
    assert s["soke_dtw_pa_jpe_avg_full"] == pytest.approx(
        (12 * s["soke_dtw_pa_jpe_body"] + 42 * s["soke_dtw_pa_jpe_hand"]) / 54
    )
    assert s["soke_dtw_pa_jpe_avg_ua"] == pytest.approx(
        (12 * s["soke_dtw_pa_jpe_body_ua"] + 42 * s["soke_dtw_pa_jpe_hand"]) / 54
    )


def test_lock_prefers_simpler_policy_within_two_percent(tmp_path):
    from methods.multimask_jepa_rae.v2.study import Study

    study = Study.__new__(Study)
    study.cfg = {"corpora": ["phoenix"]}
    study.identity = {"recipe": "r", "manifest": "m"}
    study.output = tmp_path
    j = tmp_path / "j.pt"
    c0 = tmp_path / "c0.pt"
    c4 = tmp_path / "c4.pt"
    for f in (j, c0, c4):
        f.write_bytes(f.name.encode())
    records = [{
        "seed": 17,
        "candidates": {
            "J-only": {"score": 0.0, "issues": [], "checkpoint": str(j), "paired_ci95": [0.0, 0.0]},
            "C0": {"score": -0.105, "issues": [], "checkpoint": str(c0), "paired_ci95": [-0.2, -0.02]},
            "C4": {"score": -0.100, "issues": [], "checkpoint": str(c4), "paired_ci95": [-0.2, -0.02]},
        },
    }]
    locked = study.lock(records, ["J-only", "C0", "C4"])
    # C4 is within log(1.02) of C0 and avoids S/B event boundaries.
    assert locked["winner"] == "C4"


def test_train_ssl_probes_all_snapshots_between_anchor_and_stop(tmp_path):
    from methods.multimask_jepa_rae.v2.study import Study

    class FakeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.teacher = torch.nn.Linear(2, 2)

    study = Study.__new__(Study)
    study.cfg = config(None)
    study.cfg["ssl_snapshots"] = [2000, 4000, 8000, 12000, 20000, 40000]
    study.cfg["teacher_anchor"] = 4000
    study.hp = {"stages": {"c1": {"steps": 40000}}}
    study.output = tmp_path
    study.identity = {"recipe": "r", "manifest": "m"}
    study.ssl_source = None
    study.dev_ssl = None
    study.check_dev = []
    probed = []

    def fake_optimize(stage, model, source, stop, schedule, stage_dir, identity, **kwargs):
        stage_dir.mkdir(parents=True, exist_ok=True)
        for s in kwargs["snapshots"]:
            torch.save({"model": model.state_dict(), "step": s, "identity": identity},
                       stage_dir / f"step{s:06d}.pt")
        return stage_dir / f"step{stop:06d}.pt"

    study.trainer = SimpleNamespace(
        seed=17, learner=FakeModel, optimize=fake_optimize,
        fixed_bank=lambda m, s, c: {"loss": 0.1, "shuffled": 0.2, "shuffle_gain_relative": 0.5},
    )

    def fake_probe(teacher, path):
        step = int(path.stem.replace("probe", ""))
        probed.append(step)
        return {"step": step}

    study.probe = fake_probe
    _, result = study.train_ssl("J-only", 20000)
    assert probed == [4000, 8000, 12000, 20000]
    assert sorted(result) == [4000, 8000, 12000, 20000]


def test_paper_bundle_and_siclip_v2_alignment(tmp_path, monkeypatch):
    from methods.multimask_jepa_rae.v2 import paper_eval, siclip

    ann_file = tmp_path / "ann.txt"
    ann_file.write_text("dummy")
    rows = [{"name": "dev/clip_a", "text": "hello"}, {"name": "dev/clip_b", "text": "world"}]
    monkeypatch.setattr(paper_eval, "released_annotations", lambda root, corpus, split: (rows, ann_file))
    monkeypatch.setattr(siclip, "released_annotations", lambda root, corpus, split: (rows, ann_file))

    archive = tmp_path / "predictions_native.npz"
    np.savez_compressed(
        archive,
        phoenix__dev__clip_a=np.zeros((44, 133), dtype=np.float32),
        phoenix__dev__clip_b=np.zeros((48, 133), dtype=np.float32),
    )
    clips = [
        SimpleNamespace(split="val", item={"src": "phoenix", "name": "dev/clip_a"}),
        SimpleNamespace(split="val", item={"src": "phoenix", "name": "dev/clip_b"}),
    ]
    metrics = {
        "soke_dtw_jpe_body": 4.5, "soke_dtw_jpe_hand": 5.5,
        "soke_dtw_pa_jpe_body": 4.2, "soke_dtw_pa_jpe_body_ua": 3.9,
        "soke_dtw_pa_jpe_hand": 1.2, "soke_dtw_pa_jpe_avg_full": 1.86,
        "soke_dtw_pa_jpe_avg_ua": 1.80, "soke_dtw_jpe_all": 8.1, "soke_dtw_pa_jpe_all": 3.7,
    }
    report = {"corpus_metrics": {"phoenix": metrics},
              "neutral_reference_corpus_metrics": {"phoenix": metrics}}
    bundle = paper_eval.write_paper_bundle(tmp_path, archive, report, clips, tmp_path)
    b = bundle["corpora"]["phoenix"]["benchmarks"]
    assert set(b) == {"SOKE", "SignNMFlow", "MaDiS", "SEEL"}
    assert b["SEEL"]["dtw_jpe_all"] == pytest.approx(8.1)
    assert bundle["corpora"]["phoenix"]["neutral_reference_geometry"]["dtw_jpe_hand"] == pytest.approx(5.5)

    _, aligned = siclip.align_v2_bundle(tmp_path, tmp_path)
    assert [k for k, _, _ in aligned["phoenix"]["rows"]] == ["phoenix__dev__clip_a", "phoenix__dev__clip_b"]


def test_text_for_embeds_each_caption_independently_in_fp32(monkeypatch):
    from methods.multimask_jepa_rae.training import Trainer
    from methods.multimask_jepa_rae.v2.optimize import StudyTrainer

    seen = []

    def fake_embed(self, items):
        seen.append((len(items), torch.is_autocast_enabled()))
        # Deliberately depend on batch size so batched calls would diverge from single-item calls.
        bias = float(len(items))
        tokens = torch.full((len(items), 3, 4), bias)
        mask = torch.ones((len(items), 3), dtype=torch.bool)
        langs = torch.zeros(len(items), dtype=torch.long)
        return tokens, mask, langs

    monkeypatch.setattr(Trainer, "embed", fake_embed)
    a, b = {"v2_key": "k/a", "text": "a", "lang": "de_DGS"}, {"v2_key": "k/b", "text": "b", "lang": "de_DGS"}
    outputs = []
    for order in (([a, b],), ([b], [a])):
        trainer = StudyTrainer.__new__(StudyTrainer)
        trainer.device = torch.device("cpu")
        trainer.text_cache = {}
        trainer.make_text = lambda: 4
        for batch in order:
            trainer.text_for(batch)
        outputs.append(trainer.text_for([a, b])[0])
    assert torch.equal(outputs[0], outputs[1])
    assert seen and all(batch_len == 1 and not amp for batch_len, amp in seen)
