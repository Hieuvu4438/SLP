"""Coverage and reproducibility regressions for the protocol 08 entry point."""

from collections import Counter

import numpy as np
import torch

from methods.multimask_jepa_rae.affinity_v3 import exhaustive_schedule as schedule
from methods.multimask_jepa_rae.affinity_v3 import exhaustive_signals as signals
from methods.multimask_jepa_rae.affinity_v3.exhaustive import exhaustive_config, signal_counts
from methods.multimask_jepa_rae.affinity_v3.exhaustive_registry import ExhaustiveTrainer, registry
from methods.multimask_jepa_rae.affinity_v3.families import families_of
from methods.multimask_jepa_rae.v2.evaluate import GEO
from methods.multimask_jepa_rae.v2.optimize import initialize

from .test_affinity_v3_integration import Source, _clips, _hp


def test_registry_coverage():
    reg = registry(True)
    core = [n for n, r in reg.items() if r["scope"] == "core"]
    assert Counter(len(families_of(n)) for n in core) == {1: 6, 2: 10, 3: 10, 4: 5, 5: 1}
    assert sum(len(schedule.parents(n)) for n in core) == 75
    assert sum(r["scope"] == "extended8" for r in reg.values()) == 132
    assert len({reg[n]["policy_sha256"] for n in core}) == 32
    assert reg["C4"]["sampling_law"] == {"v2:H": 30, "v2:C": 25, "v2:T": 40, "v2:R": 5}
    assert reg["H-C_hand-W-T"]["sampling_law"]["v2:C_hand"] == 20
    assert "v2:R" in reg["X01-M"]["sampling_law"]
    assert reg["X06-F"]["eligibility"] == "BLOCKED"
    cfg = exhaustive_config(None)
    assert cfg["reference"]["checkpoints"] == [2000, 4000, 6000]
    assert cfg["full_heun_steps"] == cfg["checkpoint_heun_steps"] == 25


def test_promotion_and_measured_edges():
    core = [n for n, r in registry(False).items() if r["scope"] == "core"]
    rows = {n: {"score": i / 100, "issues": []} for i, n in enumerate(core)}
    scored = {n: row | {"per_clip": {f"phoenix/broadcast{i}-x": dict.fromkeys(GEO, 1 + row["score"])
                                    for i in range(4)}} for n, row in rows.items()}
    edges, interactions, _ = schedule.compare(scored, core, seed=17, draws=10, margin=.02)
    assert sum(r["type"] == "parent" and r["same_rung"] for r in edges) == 75
    assert len(interactions) == 70
    del scored["J-only"]
    edges, _, _ = schedule.compare(scored, core, seed=17, draws=10, margin=.02)
    assert any(r["label"] == "unavailable" for r in edges)
    first = {"candidates": rows}
    options = exhaustive_config(None)["exhaustive"]
    promotion = schedule.promote(first, first, "L2", 16, {"rows": []}, options)
    assert len(promotion["active"]) == 16
    assert set(n for n in core if n.endswith("-only")) <= set(promotion["active"])
    assert "REF5" in promotion["active"]
    assert any(r["reason"] == "random audit: low" for r in promotion["reasons"].values())
    assert {2, 3, 4} <= {len(families_of(n)) for n in promotion["active"]}


def test_direct_virtual_coverage_includes_outside_targets():
    policies = {"J-only": {"J": 100}, "J-T": {"J": 50, "T": 50}}
    obs = {"families": ["J", "T", "R"], "population": "fallback_included", "eta": .02,
           "K": np.eye(3).tolist(), "Kval": np.eye(3).tolist(), "L_B": [1.] * 3,
           "L_V": [1.] * 3, "step": 1, "batch": 0, "draw": 0, "corpus": "phoenix",
           "trajectory": "REF5", "checkpoint_sha256": "fixture", "rows_B": 4, "rows_V": 4}
    rows = list(signals.group_rows(obs, policies))
    assert signal_counts(rows)["J-T"]["first_order"] == 3
    outside = next(r for r in rows if r["group"] == "J-T" and r["target"] == "R")
    assert outside["A_first_order"] == 0
    assert outside["norm"] == np.sqrt(.5)


def test_ssl_prefix_and_original_legacy_mask(tmp_path):
    torch.set_num_threads(2)
    trainer = ExhaustiveTrainer(_hp(), tmp_path, 17)
    trainer.r_bank = trainer.legacy_audit = {"banks": {}, "thresholds": {}}
    source = Source(_clips(), trainer.hp["patch"])
    kwargs = {"weights": registry(False)["J-T"]["sampling_law"], "seed_offset": 0,
              "checkpoint_every": 1, "snapshots": [1, 2]}
    schedule_opts = trainer.hp["stages"]["c1"]
    for folder, stops in (("one_shot", [2]), ("resumed", [1, 2])):
        for stop in stops:
            trainer.optimize("SSL", initialize(17, trainer.learner), source, stop, schedule_opts,
                             tmp_path / folder, {"fixture": True}, **kwargs)
    one, resumed = [torch.load(tmp_path / folder / "latest.pt", weights_only=True)
                    for folder in ("one_shot", "resumed")]
    for name, value in one["model"].items():
        assert torch.equal(value, resumed["model"][name])
    assert torch.equal(one["generator"], resumed["generator"])
    mask_law = registry(False)["C4"]["sampling_law"]
    batch = next(source.update(17, 1, 4))
    visibility, drawn = trainer.masks(batch, source, mask_law)
    assert visibility.shape == batch.available.shape
    assert all(f in mask_law for _, f in drawn)
    assert (batch.available & ~visibility).any()


def test_priority_equal_checkpoint_weights_nan_and_trajectory_isolation():
    core = {"J-T": {"J": 50.0, "T": 50.0}, "H-W": {"H": 50.0, "W": 50.0}}
    rows = [
        # Step 2000 has 1 observation (value 1.0); step 4000 has 3 observations (value 3.0) + 1 NaN.
        {"population": "fallback_included", "trajectory": "REF5", "step": 2000,
         "kind": "group_first_order", "group": "J-T", "target": "J",
         "mean_incoming": 1.0, "worst_incoming": 1.0, "GCS_mean": .5, "GCR_mean": 0., "norm": 1.},
        *[
            {"population": "fallback_included", "trajectory": "REF5", "step": 4000,
             "kind": "group_first_order", "group": "J-T", "target": "J",
             "mean_incoming": 3.0, "worst_incoming": 3.0, "GCS_mean": .5, "GCR_mean": 0., "norm": 1.}
            for _ in range(3)
        ],
        {"population": "fallback_included", "trajectory": "REF5", "step": 4000,
         "kind": "group_first_order", "group": "J-T", "target": "J",
         "mean_incoming": float("nan"), "worst_incoming": float("nan"),
         "GCS_mean": float("nan"), "GCR_mean": float("nan"), "norm": float("nan")},
        # REF8 trajectory row must not leak into REF5 priority.
        {"population": "fallback_included", "trajectory": "REF8", "step": 6000,
         "kind": "group_first_order", "group": "J-T", "target": "J",
         "mean_incoming": -99.0, "worst_incoming": -99.0, "GCS_mean": -1., "GCR_mean": 1., "norm": 1.},
        {"population": "fallback_included", "trajectory": "REF5", "step": 2000,
         "kind": "group_first_order", "group": "H-W", "target": "H",
         "mean_incoming": .2, "worst_incoming": .2, "GCS_mean": .1, "GCR_mean": 0., "norm": 1.},
    ]
    table = {r["group"]: r for r in signals.priority(rows, core)}
    # Equal weight across steps 2000 (mean 1.0) and 4000 (mean 3.0) -> 2.0 (not 2.5).
    assert np.isclose(table["J-T"]["mean_incoming"], 2.0)
    assert table["J-T"]["rank_within_size"] == 1
    assert table["H-W"]["rank_within_size"] == 2


def test_widening_skips_added_parent_and_reference_probe_resumes(tmp_path):
    import json
    from types import SimpleNamespace

    from methods.multimask_jepa_rae.affinity_v3.exhaustive import ExhaustiveStudy

    core = [n for n, r in registry(False).items() if r["scope"] == "core"]
    # L1 had all 32; at L2 suppose J-H-T is best and its parent J-H was dropped at L2,
    # while J-T (also dropped at L2) is the next-best L1 arm.
    l1_rows = {n: {"score": .50 + i / 1000, "issues": []} for i, n in enumerate(core)}
    l1_rows["J-only"]["score"] = .0
    l1_rows["J-H-T"]["score"] = -.05
    l1_rows["J-H"]["score"] = -.04   # best dropped arm from L1, also immediate parent of J-H-T
    l1_rows["H-W"]["score"] = -.03   # next dropped arm from L1 (not a parent of J-H-T)
    l2_names = ["J-only", "J-H-T", "H-T", "H-only", "T-only", "W-only", "C_h-only", "R-only"]
    l2_rows = {n: dict(l1_rows[n]) for n in l2_names}
    options = exhaustive_config(None)["exhaustive"]
    unstable = {"n": 4, "spearman": .1, "rescued_near_best": []}
    promo = schedule.promote({"candidates": l2_rows}, {"candidates": l1_rows}, "L3", 8,
                             {"rows": []}, options, unstable)
    assert promo["reasons"]["J-H"]["reason"] == "immediate parent control for J-H-T"
    # Widening must not silently pick J-H (already added) and must actually widen with H-W.
    assert promo["reasons"]["H-W"]["reason"] == "widened after unstable rung ranking"

    # Reference probe must lazily reload J-only's probe from disk after a resume.
    s = object.__new__(ExhaustiveStudy)
    s.output = tmp_path
    s.trainer = SimpleNamespace(seed=17)
    s.reference_probes = {}
    probe_path = tmp_path / "seed17" / "J-only" / "ssl" / "probe006000.json"
    probe_path.parent.mkdir(parents=True)
    saved = {"positions": {"body": {"variance": 1.0, "effective_rank": 10.0}}, "metrics": {}}
    probe_path.write_text(json.dumps(saved))
    assert s.reference_probe(6000, {"positions": {}}) == saved
    assert s.reference_probes[6000] == saved
