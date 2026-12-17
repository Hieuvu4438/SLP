"""One frozen pass over PHOENIX checkpoints or a supplied A4 / planner-5 pair.

Run from a clean checkout with --split test --workspace /path/to/SLP.
The workspace provides data, releases, checkpoints and the canonical test access log.
"""

import argparse
import hashlib
import json
import os
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml


def siclip(workspace, out):
    from configs.experiments.morae_slp import score_ssl_siclip as scorer
    from slp.data.sign_smplx import load_stats

    scorer.RELEASE = workspace / "third_party/MaDiS"
    scorer.ROOT = workspace
    torch.set_num_threads(2)
    data = json.loads((out / "manifest.json").read_text())
    model, batch, stats, crop = scorer.load_scorer(data.get("corpus", "phoenix"))
    source = load_stats(workspace / "third_party/SOKE/deps/stats")
    results = {"batch_size": batch, "scores": {}}
    for arm, folder in data["runs"].items():
        with np.load(Path(folder) / "predictions.npz") as f:
            assert f.files == data["ids"]
            poses = [f[key] for key in data["ids"]]
        scores = scorer.evaluate(model, batch, data["texts"], poses, source, stats, crop)
        print(arm, scores["recall"], flush=True)
        results["scores"][arm] = scores
    (out / "siclip.json").write_text(json.dumps(results, allow_nan=False))


DATASETS = {
    "phoenix": ("phoenix_smplx", 519, 642),
    "csl": ("csl_smplx", 1077, 1176),
    "how2sign": ("how2sign_smplx_soke", 1722, 2316),
}


def main(workspace, out, split="test", corpus="phoenix", pair=None):
    from slp.data.sign_smplx import load_sign_smplx_split
    from slp.evaluation import evaluate
    from slp.evaluation.metrics import soke_protocol_scores, cluster_bootstrap_ci
    from slp.registry import get_method
    from slp.tracking import create_run
    from slp.utils.git import git_info
    from slp.utils.seed import set_seed

    git = git_info()
    if git["dirty"] or not git["commit"]:
        raise RuntimeError("Run the frozen test from a clean committed tree")
    os.environ["SLP_SMPLX_DIR"] = str(workspace / "third_party/SOKE/deps/smpl_models")
    os.environ["SLP_SOKE_STATS"] = str(workspace / "third_party/SOKE/deps/stats")
    torch.set_num_threads(3)
    roots = workspace / "outputs"
    original = roots / "runs/phoenix_a4_full_seed0/motion_alignment/seed0_20261216-211100-879512"
    bundles = roots / "motion_alignment/phase_v2"
    plans = {"a4": original, "planner5": bundles / "combined", "planner6": bundles / "combined6"}
    dataset, val_count, test_count = DATASETS[corpus]
    if pair is not None:
        plans = {"a4": pair / "a4", "planner5": pair / "combined"}
    elif corpus != "phoenix":
        raise ValueError("Specify --pair for CSL-Daily or How2Sign")
    out.mkdir(parents=True, exist_ok=False)
    runs = {}
    access = workspace / "results/test_access_log.jsonl"
    for arm, folder in plans.items():
        cfg = yaml.safe_load((folder / "config.yaml").read_text())
        cfg["data"]["root"] = str(workspace / cfg["data"]["root"])
        cfg["data"]["stats"] = os.environ["SLP_SOKE_STATS"]
        ckpt = folder / "checkpoints/model.pt"
        cfg["method"]["init_model"] = str(ckpt)
        assert cfg["seed"] == 0 and cfg["data"]["name"] == dataset
        assert cfg["method"]["sample"]["steps"] == (6 if arm == "planner6" else 5)
        with ckpt.open("rb") as f:
            cfg["checkpoint_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
        name = f"{corpus}_frozen_{arm}_{split}"
        ctx = create_run(cfg, 0, name, split)
        runs[arm] = (ctx, cfg, ckpt)

    def log(event, **more):
        if split != "test":
            return
        with access.open("a") as file:
            file.write(
                json.dumps(
                    dict(
                        time=datetime.now().isoformat(timespec="seconds"),
                        event=event,
                        method="motion_alignment",
                        data=dataset,
                        seed=0,
                        commit=git["commit"],
                        **more,
                    )
                )
                + "\n"
            )

    log("start", experiment=f"{corpus}_frozen_{split}", run_dir=str(out), arms=list(plans))
    ds = load_sign_smplx_split(runs["a4"][1], split)
    ids = [item["name"] for item in ds.inputs]
    assert len(ids) == len(set(ids)) == (test_count if split == "test" else val_count)
    targets = list(ds.targets)
    lengths = None
    print(corpus, split, "clips", len(ids), flush=True)
    for arm, (ctx, cfg, ckpt) in runs.items():
        set_seed(0, True)
        method = get_method("motion_alignment")(cfg, ctx)
        method.load(ckpt)
        assert method.hparams["sample"] == cfg["method"]["sample"]
        assert (method.planner is not None) == (arm != "a4")
        preds = method.predict(ds.inputs)
        assert all(p.ndim == 2 and p.shape[1] == 133 and np.isfinite(p).all() for p in preds)
        if lengths is None:
            lengths = [len(p) for p in preds]
        assert len(preds) == len(ids) and lengths == [len(p) for p in preds]
        np.savez(ctx.run_dir / "predictions.npz", **dict(zip(ids, preds, strict=True)))
        ctx.logger.info("Generated %s predictions for %s", len(preds), arm)
        del method
    manifest = dict(
        corpus=corpus,
        split=split,
        ids=ids,
        texts=[item["text"] for item in ds.inputs],
        runs={k: str(v[0].run_dir) for k, v in runs.items()},
        commit=git["commit"],
    )
    (out / "manifest.json").write_text(json.dumps(manifest))
    torch.cuda.empty_cache()
    subprocess.run(
        [
            str(workspace / "third_party/MaDiS/.venv/bin/python"),
            str(Path(__file__).resolve()),
            "--score-archives",
            "--workspace",
            str(workspace),
            "--out",
            str(out),
        ],
        check=True,
        stdout=(out / "siclip.log").open("w"),
        stderr=subprocess.STDOUT,
    )
    summary = {}
    arrays = {}
    for arm, (ctx, cfg, _) in runs.items():
        with np.load(ctx.run_dir / "predictions.npz") as f:
            preds = [f[name] for name in ids]
        scores = evaluate(preds, targets, cfg["eval"]["metrics"])
        per = soke_protocol_scores(preds, targets)
        arrays[arm] = {
            "body": per["jpe_body"],
            "hand": (per["jpe_lhand"] + per["jpe_rhand"]) / 2,
            "all": per["jpe_all"],
        }
        np.savez(ctx.run_dir / "per_clip.npz", **arrays[arm], lengths=list(map(len, preds)))
        ctx.save_final_metrics(scores)
        ctx.logger.info("[%s] %s %s", split, arm, scores)
        summary[arm] = scores
        log(
            "evaluated",
            experiment=f"{corpus}_frozen_{arm}_{split}",
            run_dir=str(ctx.run_dir),
            checkpoint_sha256=cfg["checkpoint_sha256"],
            n=len(ids),
            metrics=scores,
        )
    clip = json.loads((out / "siclip.json").read_text())
    for arm, (ctx, _, _) in runs.items():
        result = clip["scores"][arm]
        summary[arm].update(result["recall"])
        arrays[arm]["R@1"] = 100.0 * (np.asarray(result["ranks_zero_based"]) == 0)
        (ctx.run_dir / "siclip.json").write_text(json.dumps(result))
    diffs = {}
    if corpus == "csl":
        clusters = [text.strip() for text in manifest["texts"]]
    elif corpus == "how2sign":
        clusters = [s.rsplit("_", 1)[0] for s in ids]
    else:
        clusters = [s.rsplit("-", 1)[0] for s in ids]
    for arm in list(plans)[1:]:
        diffs[arm] = {}
        for key, v in arrays[arm].items():
            groups = np.arange(len(ids)) // clip["batch_size"] if key == "R@1" else clusters
            diffs[arm][key] = cluster_bootstrap_ci(v - arrays["a4"][key], groups, n_boot=10000)[:3]
    (out / "summary.json").write_text(
        json.dumps(
            dict(
                n=len(ids),
                corpus=corpus,
                split=split,
                seed=0,
                commit=git["commit"],
                metrics=summary,
                hashes={arm: cfg["checkpoint_sha256"] for arm, (_, cfg, _) in runs.items()},
                delta_ci95=diffs,
                batch_size=clip["batch_size"],
                runs=manifest["runs"],
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    print("Done", out / "summary.json", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--split", choices=["val", "test"])
    parser.add_argument("--pair", type=Path)
    parser.add_argument("--corpus", choices=list(DATASETS), default="phoenix")
    group.add_argument("--score-archives", action="store_true")
    args = parser.parse_args()
    if args.score_archives:
        siclip(args.workspace.resolve(), args.out.resolve())
    else:
        main(args.workspace.resolve(), args.out.resolve(), args.split, args.corpus, args.pair)
