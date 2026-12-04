from __future__ import annotations

import json
import math

import numpy as np
import pytest

from configs.experiments.morae_slp.sign_jepa_ablation import (
    PRIMARY, SECONDARY, UNION, main, summarise, write_json,
)


def test_table3_plan_matches_v3_codec_and_flow_recipes(capsys):
    main(["--name", "table3_plan", "--table3", "--data", UNION, "--seeds", "0", "--plan"])
    plan = json.loads(capsys.readouterr().out)
    assert plan["arms"] == ["jepa", "ae", "vae"]
    assert plan["seeds"] == [0]
    assert plan["archived_jepa"] is None
    for arm, beta in {"jepa": 1e-4, "ae": 0.0, "vae": 1e-4}.items():
        codec = plan["codec"][arm]
        assert codec["latent"]["kind"] == arm
        assert codec["latent"]["dim"] == 64
        assert codec["jepa"] == plan["codec"]["jepa"]["jepa"]
        assert codec["ae"] == {**plan["codec"]["jepa"]["ae"], "kl_weight": beta}
        assert codec["ae"]["updates"] == 30_000
    for data, (updates, temperature) in {
        "phoenix_smplx": (30_000, 1.0),
        "csl_smplx": (60_000, 0.7),
        "how2sign_smplx_soke": (40_000, 1.0),
    }.items():
        method = plan["flow"][data]
        assert method["flow"]["updates"] == updates
        assert method["flow"]["prediction"] == "velocity"
        assert method["flow"]["select"] == "flow"
        assert method["text"]["finetune"]
        assert {key: method["sampler"][key] for key in ("solver", "steps", "cfg_scale",
                                                        "temperature", "ensemble")} == {
            "solver": "euler", "steps": 5, "cfg_scale": 1.0, "temperature": temperature,
            "ensemble": 1,
        }
    csl = plan["csl_continuation"]
    assert (csl["flow"]["updates"], csl["flow"]["lr"], csl["flow"]["warmup_updates"]) == (
        40_000, 1.5e-4, 500,
    )
    assert csl["init_flow"]
    assert not csl["latent"]["recalibrate"]


def test_ablation_summary_pairs_clips_and_seeds(tmp_path):
    keys = ["clip1", "clip2", "clip3"]
    clusters = ["repeated", "repeated", "other"]
    for seed in (0, 1):
        for arm in ("jepa", "vae"):
            flow = tmp_path / "flows" / "dataset" / f"seed{seed}" / arm
            diag = tmp_path / "diagnostics" / "dataset" / f"seed{seed}" / arm
            flow.mkdir(parents=True)
            diag.mkdir(parents=True)
            base = np.array([5, 6, 7])
            scores = base if arm == "jepa" else base + 1 + 2 * seed
            matched = None if arm == "jepa" else base - 1
            np.savez(flow / "scores.npz", keys=keys, clusters=clusters,
                     **{PRIMARY: scores, SECONDARY: scores})
            if matched is not None:
                np.savez(flow / "matched.npz", keys=keys, clusters=clusters,
                         **{PRIMARY: matched, SECONDARY: matched})
            write_json(flow / "complete.json", {
                "metrics": {PRIMARY: scores.mean()},
                "matched": {PRIMARY: matched.mean()} if matched is not None else None,
                "seconds": 1, "first_phase_seconds": 0,
            })
            write_json(diag / "codec.json", {"reconstruction": {"clips": 3, PRIMARY: 1}})
            write_json(diag / "complete.json", {"seconds": 2})

    report = summarise(tmp_path, "dataset", ["jepa", "vae"], [0, 1])
    effects = {row["lengths"]: row for row in report["control_minus_jepa"]
               if row["metric"] == PRIMARY}
    head = effects["predicted"]
    assert head["seed_deltas"] == [1, 3]
    assert head["delta"] == 2
    assert head["paired_seed_std"] == pytest.approx(math.sqrt(2))
    assert head["clip_cluster_ci95"] == [2, 2]
    assert head["n_clusters"] == 2
    assert effects["jepa_predicted"]["delta"] == -1

    path = tmp_path / "flows" / "dataset" / "seed1" / "vae" / "matched.npz"
    np.savez(path, keys=keys[::-1], clusters=clusters[::-1],
             **{PRIMARY: matched, SECONDARY: matched})
    with pytest.raises(ValueError, match="Clip alignment failed"):
        summarise(tmp_path, "dataset", ["jepa", "vae"], [0, 1])
