"""Tests for SOKE upstream parity, shuffled captions, scoring, guardrails, bootstrap & promotion."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from methods.multimask_signrae.data import load_split
from methods.multimask_signrae.evaluate import (
    dtw_cost_with_path,
    pairwise_part_cost,
    shuffled_captions,
    verify_soke_parity,
)
from methods.multimask_signrae.select import (
    GEO_WEIGHTS,
    clip_cluster_id,
    e_final_semantic,
    e_geo,
    e_probe,
    generation_guards,
    improvement_pct,
    paired_cluster_bootstrap,
    promote_candidates,
    rank_transfer,
    representation_guards,
)
from methods.multimask_signrae.study import estimate_study_budget

REPO_ROOT = Path("/home/haipd/SLP")
SOKE_ROOT = REPO_ROOT / "third_party" / "SOKE"
STATS_DIR = SOKE_ROOT / "deps" / "stats"
SMPLX_DIR = SOKE_ROOT / "deps" / "smpl_models"
PHX_ROOT = REPO_ROOT / "data" / "processed" / "madis" / "Phoenix_2014T"


def test_procrustes_rigid_scale_invariance_and_dtw_identity():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(8, 21, 3))
    cost_id = pairwise_part_cost(x, x, align="procrustes")
    d, path_len = dtw_cost_with_path(cost_id)
    assert d < 1e-12 and path_len == 8

    # Apply rotation + scale + translation: Procrustes diagonal cost must remain ~0!
    R = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    y = (x @ R) * 2.5 + np.array([1.0, -3.0, 4.0])
    cost_pa = pairwise_part_cost(x, y, align="procrustes")
    d_pa, _ = dtw_cost_with_path(cost_pa)
    assert d_pa < 1e-12


def test_real_upstream_soke_parity():
    if not (SOKE_ROOT.is_dir() and PHX_ROOT.is_dir()):
        pytest.skip("SOKE or PHOENIX assets unavailable")
    ds = {"source": "phoenix", "root": str(PHX_ROOT)}
    tr = load_split(ds, "train", STATS_DIR, face_policy="neutral")
    dv = load_split(ds, "val", STATS_DIR, face_policy="neutral")
    report = verify_soke_parity(
        SOKE_ROOT, STATS_DIR, SMPLX_DIR, device="cpu",
        real_clips=[tr.targets[0], dv.targets[0]], tol=1e-5,
    )
    assert report["passed"] is True
    assert report["max_dtw_abs_err"] <= 1e-5
    assert report["max_fk_roundtrip_m"] <= 1e-5


def test_shuffled_captions_derangement_coverage():
    items = [
        {"name": f"c_{i}", "text": f"unique sentence number {i}", "lang": "de_DGS"}
        for i in range(40)
    ]
    lengths = [40 + (i % 5) * 20 for i in range(40)]
    shuf, frac = shuffled_captions(items, lengths, seed=17)
    assert frac >= 0.90
    assert [it["name"] for it in shuf] == [it["name"] for it in items]


def test_scoring_guardrails_bootstrap_promotion_and_budget():
    ref = {
        "soke_dtw_jpe_hand": 6.0, "soke_dtw_jpe_body": 4.8,
        "soke_dtw_pa_jpe_hand": 1.3, "soke_dtw_pa_jpe_body_ua": 4.2,
    }
    better = {k: v * 0.95 for k, v in ref.items()}
    sc = e_geo(better, ref)
    assert math.isclose(sc, math.log(0.95), rel_tol=1e-9)
    assert math.isclose(improvement_pct(sc), 5.0, rel_tol=1e-6)
    assert e_final_semantic(sc, 16.0, 15.0) < 0.8 * sc

    with pytest.raises(ValueError):
        e_geo(better, {**ref, "soke_dtw_jpe_hand": 0.0})

    # Cluster ID parsing
    assert clip_cluster_id("phoenix/01April_2010_Thursday_heute-6694") == (
        "phoenix", "01April_2010_Thursday_heute"
    )
    assert clip_cluster_id("how2sign/abc123_0-8-rgb_front") == ("how2sign", "abc123")

    # Paired cluster bootstrap determinism & sign
    cand_clips = {f"phoenix/day{i//2}-{i}": better for i in range(20)}
    ref_clips = {f"phoenix/day{i//2}-{i}": ref for i in range(20)}
    b1 = paired_cluster_bootstrap(cand_clips, ref_clips, GEO_WEIGHTS, seed=17, draws=500)
    b2 = paired_cluster_bootstrap(cand_clips, ref_clips, GEO_WEIGHTS, seed=17, draws=500)
    assert b1 == b2 and b1["clusters"] == 10 and b1["delta"] < 0 and b1["ci95"][1] < 0

    # Representation guard: low rank alone does NOT reject if probe beats random.
    p_ref = {"metrics": {"fingertip_mm": 10, "wrist_mm": 20, "finger_rad": 0.2, "velocity_ms": 0.1, "bimanual_mm": 15},
             "positions": {"variance": 1.0, "effective_rank": 100.0}}
    p_rand = {"metrics": {"fingertip_mm": 50, "wrist_mm": 80, "finger_rad": 1.0, "velocity_ms": 0.5, "bimanual_mm": 60},
              "positions": {"variance": 1.0, "effective_rank": 100.0}}
    p_low_ok = {"metrics": p_ref["metrics"], "positions": {"variance": 0.05, "effective_rank": 10.0}}
    p_low_bad = {"metrics": {k: v * 2 for k, v in p_rand["metrics"].items()},
                 "positions": {"variance": 0.05, "effective_rank": 10.0}}
    assert representation_guards(p_low_ok, p_ref, p_rand) == []
    assert len(representation_guards(p_low_bad, p_ref, p_rand)) > 0

    # Generation guards & promotion with protected J-only/C0 + rescue
    ref_res = {"metrics": {**ref, "speed_ratio": 1.0, "accel_ratio": 1.0}, "per_clip": ref_clips}
    bad_res = {"metrics": {**ref, "soke_dtw_jpe_hand": 6.5, "speed_ratio": 1.5, "accel_ratio": 1.0}, "per_clip": cand_clips}
    issues = generation_guards(bad_res, ref_res, {"changed_caption_fraction": 0.95, "ci95": [-0.01, 0.05]})
    assert len(issues) >= 3

    rows = {
        "J-only": {"score": 0.0, "issues": []},
        "C0": {"score": 0.01, "issues": []},
        "C4": {"score": -0.05, "issues": []},
        "C7": {"score": -0.04, "paired_ci95": [-0.06, -0.02], "issues": []},
        "R-only": {"score": 0.03, "issues": []},
        "C5": {"score": -0.10, "issues": ["speed_ratio outside"]},
    }
    promoted = promote_candidates(rows, keep=3, protected=["J-only", "C0"], rescue=True)
    assert "J-only" in promoted and "C0" in promoted and "C4" in promoted and "C5" not in promoted

    rt = rank_transfer({"a": 1.0, "b": 2.0, "c": 3.0, "d": 4.0}, {"a": 1.1, "b": 2.2, "c": 3.0, "d": 4.5})
    assert math.isclose(rt["spearman"], 1.0) and math.isclose(rt["kendall"], 1.0)

    # Budget estimator sanity
    est = estimate_study_budget({
        "candidates": ["J-only", "R-only", "C0", "C4", "C7", "C5"],
        "confirm_seeds": [29, 43],
        "rungs": {
            "A": {"ssl": 8000, "full": 1000, "keep": 4},
            "B": {"ssl": 20000, "codec": 4000, "flow": 8000, "keep": 2},
            "C": {"ssl": 40000, "codec": 20000, "flow": 20000, "keep": 2},
            "D": {"ssl": 80000, "codec": 50000, "flow": 40000, "keep": 2},
        },
    })
    assert est["ssl_updates"]["search_subtotal_A_to_C"] == 136000
    assert est["ssl_updates"]["search_ssl_savings_pct"] > 70.0


def test_how2sign_cluster_soke_bt_and_multi_paper_benchmarks(tmp_path):
    from methods.multimask_signrae.data import fps24_indices
    from methods.multimask_signrae.evaluate import (
        benchmark_protocol_summary,
        is_uniform_native_clip,
        score_back_translation_soke,
        score_joint_pair,
    )
    from methods.multimask_signrae.jepa import JointTimeJEPA, SignJEPA, default_manual_graph_distances
    from methods.multimask_signrae.select import clip_cluster_id
    from methods.multimask_signrae.study import MultiFidelityStudy

    # 1. How2Sign video ID with underscores must stay intact.
    assert clip_cluster_id("how2sign/0vNfEYst_tQ_11-8-rgb_front") == ("how2sign", "0vNfEYst_tQ")
    assert clip_cluster_id("how2sign/g3Cc_1-V31U_12-3-rgb_front") == ("how2sign", "g3Cc_1-V31U")

    # 2. SEEL DTW-JPE All + SOKE Table 2/S8 Avg + multi-paper benchmark summary.
    rng = np.random.default_rng(17)
    p = (rng.normal(size=(5, 144, 3)), rng.normal(size=(5, 21, 3)), rng.normal(size=(5, 21, 3)))
    q = (rng.normal(size=(6, 144, 3)), rng.normal(size=(6, 21, 3)), rng.normal(size=(6, 21, 3)))
    s = score_joint_pair(p, q, fps=25.0)
    assert "soke_dtw_jpe_all" in s and s["soke_dtw_jpe_all"] > 0
    assert math.isclose(
        s["soke_dtw_pa_jpe_avg_full"],
        (12 * s["soke_dtw_pa_jpe_body_full"] + 42 * s["soke_dtw_pa_jpe_hand"]) / 54,
    )
    bm = benchmark_protocol_summary(s, corpus="phoenix")
    assert set(bm) == {"SOKE", "SignNMFlow", "MaDiS", "SEEL"}
    assert math.isclose(bm["SEEL"]["dtw_jpe_all"], s["soke_dtw_jpe_all"])

    # 3. Uniform native clip filter & SOKE vs MaDiS fps24 rules.
    assert is_uniform_native_clip({
        "is_resampled_by_crop": False, "source_indices": np.arange(40),
        "source_fps": 25.0, "effective_fps": 25.0,
    })
    assert not is_uniform_native_clip({
        "is_resampled_by_crop": True, "source_indices": np.linspace(0, 19, 40, dtype=int),
        "source_fps": 25.0, "effective_fps": 25.0,
    })
    soke_i = fps24_indices(100, 30.0, rule="soke")
    madis_i = fps24_indices(100, 30.0, rule="madis")
    assert len(soke_i) == len(madis_i) == 80 and not np.array_equal(soke_i, madis_i)

    # 4. SOKE raw_corpus_bleu word & char branches.
    soke_root = Path("third_party/SOKE")
    if (soke_root / "mGPT/metrics/sacrebleu.py").is_file():
        bt_w = score_back_translation_soke(["hello world today here"], ["hello world today here"], soke_root, corpus="phoenix")
        bt_c = score_back_translation_soke(["今天天气很好啊"], ["今天天气很好啊"], soke_root, corpus="csl")
        assert bt_w["bleu_level"] == "word" and bt_w["bleu4"] > 99.0
        assert bt_c["bleu_level"] == "char" and bt_c["bleu4"] > 99.0

    # 5. Teachers stay permanently in eval mode even after .train().
    m1 = SignJEPA(width=32, depth=1, heads=2, pred_width=16, pred_depth=1, pred_heads=2, feature_layers=1)
    m1.train()
    assert not m1.teacher.training
    m2 = JointTimeJEPA(default_manual_graph_distances(), patch=2, width=24, heads=2,
                       local_blocks=1, global_blocks=1, pred_width=24, pred_depth=2, pred_heads=2)
    m2.train()
    assert not m2.teacher.training

    # 6. run_rung reuses completed rung JSON instead of retraining on resume.
    study = MultiFidelityStudy.__new__(MultiFidelityStudy)
    study.out_dir = tmp_path
    study.logger = __import__("logging").getLogger("test")
    seed_dir = tmp_path / "seed17"
    seed_dir.mkdir(parents=True, exist_ok=True)
    cached = {"rung": "A", "seed": 17, "active": ["J-only", "C4"], "promoted": ["J-only", "C4"]}
    (seed_dir / "rung_A.json").write_text(__import__("json").dumps(cached), encoding="utf-8")
    out = study.run_rung("A", ["J-only", "C4"], 17, {}, {})
    assert out == cached
