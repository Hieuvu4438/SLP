from __future__ import annotations

import json

import numpy as np
import pytest

from configs.experiments.morae_slp import guided_vae
from configs.experiments.morae_slp.sign_jepa_ablation import PRIMARY, SECONDARY, write_json
from methods.morae_slp.representation_probe import (paired_bootstrap, parse_codecs, pca_fit,
                                                    r2_score, r2_study)


# ----------------------------------------------------------------------------- probe helpers
def test_r2_study_recovers_a_linear_readout_and_not_noise():
    rng = np.random.default_rng(0)
    x_train, x_dev = rng.normal(size=(400, 10)), rng.normal(size=(200, 10))
    w = rng.normal(size=(10, 6))
    rows_train = {"linear": x_train @ w, "noise": rng.normal(size=(400, 6)), "raw": x_train}
    rows_dev = {"linear": x_dev @ w, "noise": rng.normal(size=(200, 6)), "raw": x_dev}
    out = r2_study(x_train, x_dev, rows_train, rows_dev)
    assert "raw" not in out["features"]
    assert out["features"]["linear"]["dev_r2"] > 0.99
    assert out["features"]["noise"]["dev_r2"] < 0.1
    assert r2_score(np.ones((3, 2)) * [1, 2] + [[0, 0], [1, 1], [2, 2]],
                    np.ones((3, 2)) * [1, 2] + [[0, 0], [1, 1], [2, 2]]) == 1.0


def test_paired_bootstrap_sign_and_interval():
    rng = np.random.default_rng(1)
    labels = rng.random((80, 5)) < 0.3
    labels[0] = True
    perfect = labels.astype(float) + rng.normal(scale=0.01, size=labels.shape)
    random = rng.normal(size=labels.shape)
    out = paired_bootstrap(perfect, random, labels, np.random.default_rng(2), resamples=100)
    assert out["delta"] > 0.3 and out["ci95"][0] > 0
    same = paired_bootstrap(random, random, labels, np.random.default_rng(2), resamples=50)
    assert same["delta"] == 0 and same["ci95"] == [0.0, 0.0]


def test_pca_fit_keeps_the_leading_directions():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(500, 2)) @ np.diag([10.0, 0.1])
    mu, basis = pca_fit(np.c_[x, np.zeros(500)], 1)
    assert basis.shape == (3, 1) and abs(abs(basis[0, 0]) - 1) < 1e-3


def test_parse_codecs_rejects_reserved_and_duplicate_names():
    assert parse_codecs(["a=x.pt", "b=y.pt"]) == {"a": "x.pt", "b": "y.pt"}
    for bad in (["raw=x"], ["random0=x"], ["a=x", "a=y"], ["a"]):
        with pytest.raises(ValueError):
            parse_codecs(bad)


# ----------------------------------------------------------------------------- study plan
def test_guided_overrides_and_recipe_checks():
    teacher = guided_vae.TEACHER
    jepa = guided_vae.guided_overrides("vae_jepa", teacher)
    rand = guided_vae.guided_overrides("vae_random", teacher)
    assert "method.latent.kind=vae" in jepa and f"method.align.teacher={teacher}" in jepa
    assert "method.align.target=random" in rand and "method.align.random_seed=0" in rand
    assert "method.align.adaptive=true" in jepa and "method.align.weight=0.1" in jepa
    assert guided_vae.differences({"a": {"b": 1, "c": 2}}, {"a": {"b": 1, "c": 3}, "d": 4},
                                  ("d",)) == ["a.c: archived=2 current=3"]


def test_plan_matches_the_archived_table3_recipes(capsys):
    if not (guided_vae.REFERENCE / "plan.json").is_file():
        pytest.skip("archived Table-3 run not available")
    guided_vae.main(["--name", "plan_check", "--plan"])
    plan = json.loads(capsys.readouterr().out)
    assert all(not diff for diff in plan["flow_recipe_differences_vs_reference"].values())
    assert all(not diff for diff in plan["codec_recipe_differences_vs_reference_vae"].values())
    assert plan["codec"]["vae_jepa"]["align"]["target"] == "jepa"
    assert plan["codec"]["vae_random"]["align"]["target"] == "random"
    assert plan["flow"]["phoenix_smplx"]["latent"]["kind"] == "vae"


# ----------------------------------------------------------------------------- summary
def _arm(root, data, arm, scores, matched):
    keys, clusters = ["c1", "c2", "c3", "c4"], ["s", "s", "t", "u"]
    flow = root / "flows" / data / "seed0" / arm
    diag = root / "diagnostics" / data / "seed0" / arm
    flow.mkdir(parents=True)
    diag.mkdir(parents=True)
    np.savez(flow / "scores.npz", keys=keys, clusters=clusters,
             **{PRIMARY: scores, SECONDARY: scores})
    if matched is not None:
        np.savez(flow / "matched.npz", keys=keys, clusters=clusters,
                 **{PRIMARY: matched, SECONDARY: matched})
    write_json(flow / "complete.json", {
        "metrics": {PRIMARY: float(scores.mean())},
        "matched": None if matched is None else {PRIMARY: float(matched.mean())}})
    write_json(diag / "codec.json", {"reconstruction": {"clips": 4, PRIMARY: 1.0}})


def test_summary_pairs_guided_arms_with_the_archived_ones(tmp_path):
    reference, root = tmp_path / "reference", tmp_path / "study"
    base = np.array([6.0, 7.0, 8.0, 9.0])
    _arm(reference, "d", "jepa", base, None)
    _arm(reference, "d", "ae", base - 0.5, base - 0.4)
    _arm(reference, "d", "vae", base, base)
    _arm(root, "d", "vae_jepa", base - 1.0, base - 0.9)
    _arm(root, "d", "vae_random", base - 0.25, base - 0.2)
    report = guided_vae.summarise(root, reference, "d")
    effects = {(e["arm"], e["reference"], e["lengths"]): e for e in report["arm_minus_reference"]
               if e["metric"] == PRIMARY}
    assert effects[("vae_jepa", "vae", "predicted")]["delta"] == pytest.approx(-1.0)
    assert effects[("vae_jepa", "vae_random", "predicted")]["delta"] == pytest.approx(-0.75)
    assert effects[("vae_jepa", "jepa", "jepa_predicted")]["delta"] == pytest.approx(-0.9)
    assert effects[("ae", "jepa", "predicted")]["delta"] == pytest.approx(-0.5)
    assert effects[("vae_jepa", "vae", "predicted")]["relative"] == pytest.approx(-1.0 / 7.5)
    assert not any(e["arm"] == "jepa" for e in report["arm_minus_reference"])
    assert {row["arm"] for row in report["rows"]} == {"jepa", "ae", "vae", "vae_jepa",
                                                      "vae_random"}
    # A misaligned clip order is refused.
    path = root / "flows" / "d" / "seed0" / "vae_random" / "scores.npz"
    np.savez(path, keys=["c4", "c3", "c2", "c1"], clusters=["u", "t", "s", "s"],
             **{PRIMARY: base, SECONDARY: base})
    with pytest.raises(ValueError, match="Clip alignment failed"):
        guided_vae.summarise(root, reference, "d")
